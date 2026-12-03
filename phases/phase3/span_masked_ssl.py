"""Phase 3 learnable-token span-masked SSL pretraining."""
from __future__ import annotations

import torch
import torch.nn as nn
from ssl_methods import HAREncoder, ReconstructionHead, make_span_mask
from run_phase2 import seed_all


class LearnableSpanMasker(nn.Module):
    """Trainable per-sensor-channel mask token, broadcast over masked timesteps."""
    def __init__(self, channels: int):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, channels))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        token = self.mask_token.to(dtype=x.dtype).expand_as(x)
        return torch.where(mask.expand_as(x), token, x)


def pretrain_phase3(X, cfg, device, seed, mask_ratio, span_length):
    """Train span reconstruction using a learnable token instead of zero fill."""
    seed_all(seed)
    channels, steps = X.shape[-1], X.shape[1]
    dim = int(cfg.get("embed_dim", 64))
    hidden = int(cfg.get("hidden_dim", 128))

    encoder = HAREncoder(channels, hidden, dim).to(device)
    masker = LearnableSpanMasker(channels).to(device)
    reconstruction_head = ReconstructionHead(steps, channels, dim).to(device)

    modules = [encoder, masker, reconstruction_head]
    params = [parameter for module in modules for parameter in module.parameters()]
    optimizer = torch.optim.Adam(
        params,
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-5)),
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=int(cfg.get("batch_size", 256)),
        shuffle=True,
        drop_last=False,
    )

    epochs = int(cfg.get("epochs", 30))
    for epoch in range(epochs):
        for module in modules:
            module.train()
        running_loss = 0.0
        batches = 0
        for (batch,) in loader:
            batch = batch.to(device)
            mask = make_span_mask(
                batch.size(0), steps, float(mask_ratio), int(span_length), device
            )
            corrupted = masker(batch, mask)
            reconstruction = reconstruction_head(encoder(corrupted))
            expanded_mask = mask.expand_as(batch)
            loss = (
                (reconstruction - batch).pow(2) * expanded_mask
            ).sum() / expanded_mask.sum().clamp_min(1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            running_loss += float(loss.detach())
            batches += 1

        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"      epoch {epoch + 1:02d}/{epochs} "
                f"loss={running_loss / max(1, batches):.5f}",
                flush=True,
            )

    return encoder, masker, reconstruction_head
