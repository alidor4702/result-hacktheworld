"""Train a COARSE (multi-timescale) LATENT predictor — the hierarchical-model contribution.

Unlike the shipped SubgoalPredictor (which outputs (x,y) waypoints, supervised on A*),
this high level works entirely in LATENT space and uses NO A* waypoints and NO
coordinates:

    CoarsePredictor(z_t, z_goal) -> z_{t+K}        (a future *latent*, K steps ahead)

It is goal-conditioned (takes the goal latent) to disambiguate the multimodal
"where will I be in K steps" target — the core difficulty of coarse prediction.
Supervision is self-supervised next-K-latent prediction (the encoder's own latent K
frames ahead), so there is no A* teacher in the objective. The fine world model +
encoder are FROZEN (the wall-aware WM is precious — we only train the coarse head).

At eval (eval_coarse.py) the coarse head proposes subgoal *latents* and the frozen
fine WM's K-step lookahead reacher drives toward them — a fully latent, A*-free,
coordinate-free two-level planner.

Run: python -m examples.ac_video_jepa.maze.main_coarse <fine_ckpt> <out_dir> [K=4] [epochs=12]
"""
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim import AdamW

from eb_jepa.datasets.utils import init_data
from eb_jepa.training_utils import load_checkpoint
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine


class CoarsePredictor(nn.Module):
    """Goal-conditioned coarse latent predictor: (z_t, z_goal) -> predicted z_{t+K}.

    Works purely in latent space (no coordinates). Goal-conditioning resolves the
    multimodality of an unconditioned K-step prediction. A residual formulation
    (predict the DELTA toward the goal) makes the K-jump easier to learn than an
    absolute target.
    """

    def __init__(self, dim, hidden=512):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z, z_goal):
        """z, z_goal: [B, dim] (or poolable [B,dim,1,1,1]). Returns [B, dim]."""
        z = z.reshape(z.shape[0], self.dim)
        z_goal = z_goal.reshape(z_goal.shape[0], self.dim)
        delta = self.net(torch.cat([z, z_goal], dim=-1))
        return z + delta  # residual step toward the (goal-conditioned) K-ahead latent


def main():
    fine_ckpt, out_dir = sys.argv[1], sys.argv[2]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    cfg.data.sample_length = int(cfg.data.get("n_steps", 91)) - 1  # long: far goals
    cfg.data.batch_size = 96

    loader, _, data_config, data_pipeline = init_data(
        env_name=cfg.data.env_name,
        cfg_data=OmegaConf.to_container(cfg.data, resolve=True), device=device)
    if data_pipeline is not None:
        data_pipeline.warm_up()  # prime the GPU stream buffer (else loader yields None)

    jepa, f = build_fine(cfg, data_config, device)
    load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None,
                    device=device, strict=False)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    coarse = CoarsePredictor(f).to(device)
    opt = AdamW(coarse.parameters(), lr=1e-3, weight_decay=1e-5)
    print(f"[coarse] f={f} K={K} epochs={epochs} | predicts goal-cond. z_(t+K) in LATENT space",
          flush=True)

    for epoch in range(epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(device, non_blocking=True).float()   # [B,C,T,H,W] (stream is bf16; encoder is fp32)
            with torch.no_grad():
                z = jepa.encode(x)                               # [B,f,T,1,1]
            B, _, T = z.shape[0], z.shape[1], z.shape[2]
            zt = z.permute(0, 2, 1, 3, 4).reshape(B * T, f)      # [B*T, f]  (z_t)
            idx = torch.clamp(torch.arange(T, device=device) + K, max=T - 1)
            ztk = z[:, :, idx].permute(0, 2, 1, 3, 4).reshape(B * T, f)  # [B*T, f]  (z_{t+K})
            zg = z[:, :, -1:].expand(B, f, T, 1, 1)              # goal = last-frame latent
            zg = zg.permute(0, 2, 1, 3, 4).reshape(B * T, f)     # [B*T, f]
            pred = coarse(zt, zg)
            loss = F.mse_loss(pred, ztk)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"[coarse] epoch {epoch} {time.time()-t0:.0f}s mse={tot/max(nb,1):.5f}", flush=True)
        torch.save({"coarse": coarse.state_dict(), "K": K, "f": f},
                   os.path.join(out_dir, "coarse.pth.tar"))
    if data_pipeline is not None:
        data_pipeline.shutdown()
    print(f"[coarse] DONE -> {out_dir}/coarse.pth.tar", flush=True)


if __name__ == "__main__":
    main()
