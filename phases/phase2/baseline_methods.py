"""Four non-SSL Phase 2 baselines."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

from ssl_methods import HAREncoder

BASELINES = {
    "random_encoder_knn": "Randomly initialized CNN encoder + cosine KNN",
    "supervised_cnn_fewshot": "Supervised CNN trained on the N labelled support windows",
    "handcrafted_rf": "Hand-crafted time-series features + Random Forest trained on N labels",
    "supervised_cnn_100pct": "Supervised CNN trained on all labelled training-fold windows (upper-bound reference)",
}

class SupervisedHAR(nn.Module):
    def __init__(self, channels:int, classes:int, hidden:int=128):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv1d(channels,64,7,padding=3),nn.BatchNorm1d(64),nn.ReLU(),
            nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),
            nn.Conv1d(128,hidden,3,padding=1),nn.BatchNorm1d(hidden),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Linear(hidden,classes)
    def forward(self,x):
        return self.classifier(self.features(x.transpose(1,2)).squeeze(-1))

def handcrafted_features(X):
    """Per-channel statistics + magnitude and adjacent-axis correlation."""
    feats=[]
    for sample in X:
        f=[]
        for ch in range(sample.shape[1]):
            s=sample[:,ch]
            f.extend([np.mean(s),np.std(s),np.min(s),np.max(s),
                      np.median(s),np.percentile(s,25),np.percentile(s,75),
                      np.sqrt(np.mean(s*s)),np.mean(np.abs(np.diff(s))) if len(s)>1 else 0.])
        if sample.shape[1]>=3:
            mag=np.sqrt(np.sum(sample[:,:3]**2,axis=1))
            f.extend([mag.mean(),mag.std(),mag.min(),mag.max(),np.sqrt(np.mean(mag**2))])
        else:
            f.extend([0.]*5)
        # Correlations add cross-axis structure; constant channels safely map to zero.
        for i in range(sample.shape[1]):
            for j in range(i+1,sample.shape[1]):
                a,b=sample[:,i],sample[:,j]
                if np.std(a)<1e-8 or np.std(b)<1e-8: f.append(0.)
                else: f.append(float(np.corrcoef(a,b)[0,1]))
        feats.append(f)
    return np.asarray(feats,dtype=np.float32)

def train_cnn(X_train,y_train,X_test,cfg,device,seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=SupervisedHAR(X_train.shape[-1],int(np.max(y_train))+1,int(cfg.get("hidden_dim",128))).to(device)
    ds=TensorDataset(torch.from_numpy(X_train.astype(np.float32)),torch.from_numpy(y_train.astype(np.int64)))
    loader=DataLoader(ds,batch_size=int(cfg.get("supervised_batch_size",256)),shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=float(cfg.get("supervised_learning_rate",1e-3)),weight_decay=float(cfg.get("supervised_weight_decay",1e-4)))
    loss_fn=nn.CrossEntropyLoss()
    epochs=int(cfg.get("supervised_epochs",30))
    model.train()
    for ep in range(epochs):
        total=0.
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            logits=model(xb); loss=loss_fn(logits,yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
            total+=float(loss.detach())
        if ep==0 or (ep+1)%5==0:
            print(f"      supervised epoch {ep+1:02d}/{epochs} loss={total/max(1,len(loader)):.5f}",flush=True)
    model.eval(); preds=[]
    with torch.no_grad():
        for start in range(0,len(X_test),512):
            xb=torch.as_tensor(X_test[start:start+512],dtype=torch.float32,device=device)
            preds.extend(model(xb).argmax(1).cpu().numpy().tolist())
    return np.asarray(preds),model

def run_baseline(method, X_train, y_train, support_indices, X_test, y_test,
                 cfg, device, seed, checkpoint_path):
    t0=time.time()
    if method=="random_encoder_knn":
        torch.manual_seed(seed)
        encoder=HAREncoder(X_train.shape[-1],int(cfg.get("hidden_dim",128)),int(cfg.get("embed_dim",64))).to(device)
        fs=_encode(encoder,X_train[support_indices],device)
        ft=_encode(encoder,X_test,device)
        k=max(1,min(int(cfg.get("knn_k",5)),len(support_indices)))
        clf=KNeighborsClassifier(n_neighbors=k,metric="cosine",weights="distance")
        clf.fit(fs,y_train[support_indices]); pred=clf.predict(ft)
        torch.save({"method":method,"encoder_state_dict":encoder.cpu().state_dict(),"seed":seed},checkpoint_path)
        elapsed=time.time()-t0
        return pred,elapsed,0.,str(checkpoint_path)

    if method=="handcrafted_rf":
        fs=handcrafted_features(X_train[support_indices]); ft=handcrafted_features(X_test)
        clf=make_pipeline(StandardScaler(),RandomForestClassifier(
            n_estimators=int(cfg.get("rf_estimators",400)),
            max_features=cfg.get("rf_max_features","sqrt"),
            min_samples_leaf=int(cfg.get("rf_min_samples_leaf",1)),
            class_weight="balanced_subsample",n_jobs=int(cfg.get("rf_n_jobs",-1)),
            random_state=seed))
        clf.fit(fs,y_train[support_indices]); pred=clf.predict(ft)
        joblib.dump({"pipeline":clf,"feature_definition":"per-channel descriptive statistics, RMS, mean absolute difference, first-three-channel magnitude statistics, pairwise correlations"},checkpoint_path.with_suffix(".joblib"))
        elapsed=time.time()-t0
        return pred,elapsed,0.,str(checkpoint_path.with_suffix(".joblib"))

    if method in ("supervised_cnn_fewshot","supervised_cnn_100pct"):
        train_ids=support_indices if method=="supervised_cnn_fewshot" else np.arange(len(X_train))
        pred,model=train_cnn(X_train[train_ids],y_train[train_ids],X_test,cfg,device,seed)
        torch.save({"method":method,"model_state_dict":model.cpu().state_dict(),
                    "input_channels":int(X_train.shape[-1]),"classes":int(np.max(y_train))+1,
                    "seed":seed,"training_windows":len(train_ids)},checkpoint_path)
        elapsed=time.time()-t0
        return pred,elapsed,0.,str(checkpoint_path)
    raise ValueError(f"Unknown baseline: {method}")

def _encode(encoder,X,device):
    encoder.eval(); out=[]
    with torch.no_grad():
        for start in range(0,len(X),512):
            xb=torch.as_tensor(X[start:start+512],dtype=torch.float32,device=device)
            out.append(encoder(xb).cpu().numpy())
    return np.concatenate(out,axis=0)
