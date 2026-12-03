"""Six self-supervised HAR methods: published adaptations + project methods."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class HAREncoder(nn.Module):
    """Shared 1-D CNN encoder; input [B,T,C], output [B,D]."""
    def __init__(self, channels:int, hidden:int=128, embed:int=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=8, padding=4), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, hidden, kernel_size=3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(hidden, embed)
    def forward(self, x):
        return self.proj(self.features(x.transpose(1,2)).squeeze(-1))

class ProjectionHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,dim),nn.ReLU(),nn.Linear(dim,dim))
    def forward(self,x): return self.net(x)

class ReconstructionHead(nn.Module):
    def __init__(self, steps, channels, dim):
        super().__init__()
        self.steps,self.channels=steps,channels
        self.net=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,steps*channels))
    def forward(self,z): return self.net(z).view(-1,self.steps,self.channels)

class FutureHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,dim),nn.ReLU(),nn.Linear(dim,dim))
    def forward(self,z): return self.net(z)

def augment(x, strength=1.0):
    """Sensor time-series augmentation: jitter + channel scaling + mild time masking."""
    b,t,c=x.shape
    scale=torch.randn(b,1,c,device=x.device)*(.10*strength)+1
    noise=torch.randn_like(x)*(.03*strength)
    out=x*scale+noise
    if t>=8:
        width=max(1,int(t*.08*strength))
        starts=torch.randint(0,max(1,t-width+1),(b,),device=x.device)
        for i,s in enumerate(starts):
            out[i,s:s+width,:]=0
    return out

def nt_xent(z1,z2,temperature=.2):
    z1=F.normalize(z1,dim=1); z2=F.normalize(z2,dim=1)
    z=torch.cat([z1,z2],dim=0)
    logits=z@z.T/temperature
    n=z1.size(0)
    logits.fill_diagonal_(-1e9)
    targets=torch.cat([torch.arange(n,2*n,device=z.device),torch.arange(n,device=z.device)])
    return F.cross_entropy(logits,targets)

def _temporal_pool(x):
    """Two temporal crops represented at their natural temporal scale."""
    t=x.size(1); mid=max(1,t//2)
    return x[:,:mid,:],x[:,mid:,:] if mid<t else x[:,:mid,:]

def make_span_mask(batch_size, steps, mask_ratio, span_length, device):
    """Create contiguous temporal masks [B,T,1], targeting the requested masked ratio."""
    span_length = max(1, min(int(span_length), steps))
    target = max(span_length, int(round(steps * float(mask_ratio))))
    target = min(target, steps)
    mask = torch.zeros(batch_size, steps, 1, dtype=torch.bool, device=device)
    # Add contiguous spans until each sample reaches (or slightly exceeds) target coverage.
    for b in range(batch_size):
        covered = 0
        attempts = 0
        while covered < target and attempts < steps * 4:
            start = int(torch.randint(0, max(1, steps - span_length + 1), (1,), device=device).item())
            before = int(mask[b, :, 0].sum().item())
            mask[b, start:start + span_length, 0] = True
            covered = int(mask[b, :, 0].sum().item())
            attempts += 1
            if covered == before and covered < target:
                # Avoid getting stuck repeatedly sampling an already masked span.
                remaining = torch.nonzero(~mask[b, :, 0], as_tuple=False).flatten()
                if remaining.numel():
                    idx = int(remaining[torch.randint(0, remaining.numel(), (1,), device=device)].item())
                    mask[b, idx:min(steps, idx + span_length), 0] = True
                    covered = int(mask[b, :, 0].sum().item())
    return mask


def pretrain(method, X, cfg, device, seed):
    channels,steps=X.shape[-1],X.shape[1]
    dim=int(cfg.get("embed_dim",64)); hidden=int(cfg.get("hidden_dim",128))
    enc=HAREncoder(channels,hidden,dim).to(device)
    proj=ProjectionHead(dim).to(device)
    extra=None
    if method in ("masked_reconstruction", "span_masked_ssl"):
        extra=ReconstructionHead(steps,channels,dim).to(device)
    elif method=="ts_tcc":
        extra=FutureHead(dim).to(device)
    elif method=="predictive_ssl":
        extra=FutureHead(dim).to(device)
    modules=[enc,proj]+([extra] if extra is not None else [])
    params=[p for m in modules for p in m.parameters()]
    opt=torch.optim.Adam(params,lr=float(cfg.get("learning_rate",1e-3)),weight_decay=float(cfg.get("weight_decay",1e-5)))
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X),batch_size=int(cfg.get("batch_size",256)),shuffle=True,drop_last=False)
    epochs=int(cfg.get("epochs",30)); temp=float(cfg.get("temperature",.2))
    for ep in range(epochs):
        for m in modules:m.train()
        running=0.; batches=0
        for (batch,) in loader:
            batch=batch.to(device)
            if method in ("simclr","contrastive_ssl"):
                a,b=augment(batch,1.0),augment(batch,0.7 if method=="simclr" else 1.25)
                z1,z2=proj(enc(a)),proj(enc(b))
                loss=nt_xent(z1,z2,temp if method=="simclr" else temp*.75)
                if method=="contrastive_ssl":
                    # Project method: multi-scale consistency between full-window and temporal crops.
                    left,right=_temporal_pool(batch)
                    zl=proj(enc(F.interpolate(left.transpose(1,2),size=steps,mode="linear",align_corners=False).transpose(1,2)))
                    zr=proj(enc(F.interpolate(right.transpose(1,2),size=steps,mode="linear",align_corners=False).transpose(1,2)))
                    zfull=proj(enc(batch))
                    loss=loss+0.5*(1-F.cosine_similarity(zfull,zl).mean())+0.5*(1-F.cosine_similarity(zfull,zr).mean())
            elif method=="ts_tcc":
                # TS-TCC-inspired temporal/contextual objective:
                # augmented temporal views + contextual prediction of the second view.
                a,b=augment(batch,1.0),augment(batch,.8)
                za,zb=enc(a),enc(b)
                temporal=nt_xent(proj(za),proj(zb),temp)
                pred=extra(za)
                contextual=1-F.cosine_similarity(pred,zb.detach(),dim=1).mean()
                loss=temporal+contextual
            elif method=="masked_reconstruction":
                mask=torch.rand(batch.size(0),batch.size(1),1,device=device)<float(cfg.get("mask_ratio",.25))
                corrupted=batch.masked_fill(mask,0.)
                recon=extra(enc(corrupted))
                expanded=mask.expand_as(batch)
                loss=((recon-batch).pow(2)*expanded).sum()/expanded.sum().clamp_min(1)
            elif method=="span_masked_ssl":
                # Project span-masked objective: hide contiguous sensor-time segments,
                # then reconstruct only the hidden values.
                mask=make_span_mask(
                    batch.size(0), steps,
                    float(cfg.get("span_mask_ratio",.25)),
                    int(cfg.get("span_length", max(4, steps//16))),
                    device
                )
                corrupted=batch.masked_fill(mask,0.)
                recon=extra(enc(corrupted))
                expanded=mask.expand_as(batch)
                loss=((recon-batch).pow(2)*expanded).sum()/expanded.sum().clamp_min(1)
            elif method=="predictive_ssl":
                # Predict the representation of the later temporal segment from the earlier segment.
                left,right=_temporal_pool(batch)
                left=F.interpolate(left.transpose(1,2),size=steps,mode="linear",align_corners=False).transpose(1,2)
                right=F.interpolate(right.transpose(1,2),size=steps,mode="linear",align_corners=False).transpose(1,2)
                context=enc(left); target=enc(right).detach()
                pred=extra(context)
                loss=1-F.cosine_similarity(pred,target,dim=1).mean()
            else: raise ValueError(f"Unknown method: {method}")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.0); opt.step()
            running+=float(loss.detach()); batches+=1
        if ep==0 or (ep+1)%5==0:
            print(f"      epoch {ep+1:02d}/{epochs} loss={running/max(1,batches):.5f}",flush=True)
    return enc

METHODS={
 "simclr":"SimCLR-style HAR contrastive pretraining (Tang et al., 2020 adaptation)",
 "ts_tcc":"TS-TCC temporal/contextual contrasting (Eldele et al., 2021-inspired implementation)",
 "masked_reconstruction":"Masked sensor reconstruction (Haresamudram et al., 2020-inspired implementation)",
 "span_masked_ssl":"Project contiguous span-masked sensor reconstruction",
 "contrastive_ssl":"Project multi-scale temporal contrastive SSL",
 "predictive_ssl":"Project future-segment representation prediction SSL",
}
