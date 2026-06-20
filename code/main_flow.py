"""FLOW-MATCHING coarse subgoal GENERATOR — the innovative hierarchical-model high level.

The blunt coarse predictor regresses z_(t+K) with MSE, so for a multimodal future
it predicts the AVERAGE of all reachable futures — a latent that decodes to an
impossible "in-between" state (a dot smeared into a wall). Flow matching is the
standard cure for multimodal prediction: instead of predicting the mean, it learns
to SAMPLE one plausible future on the data manifold.

We train a conditional velocity field v_theta(z_tau, tau, z_t, z_goal) (rectified
flow / conditional flow matching):
    z0 ~ N(0,I),  z1 = z_(t+K) (real future latent),  tau ~ U(0,1)
    z_tau = (1-tau) z0 + tau z1 ,  target velocity u = z1 - z0
    loss = || v_theta(z_tau, tau, z_t, z_goal) - u ||^2
At sampling time we integrate the ODE from noise (Euler) to GENERATE a subgoal
latent — a sampled, on-manifold future, never the blurry average.

Frozen fine world model + encoder (loaded from the maze checkpoint); only the flow
network is trained. No A*, no coordinates.

Run: python -m examples.ac_video_jepa.maze.main_flow <fine_ckpt> <out_dir> [K=4] [epochs=8]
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


class FlowVelocity(nn.Module):
    """Conditional velocity field v(z_tau, tau, z_t, z_goal) -> velocity in latent space."""

    def __init__(self, dim, hidden=1024):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(3 * dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z_tau, tau, z_t, z_goal):
        h = torch.cat([z_tau, tau, z_t, z_goal], dim=-1)
        return self.net(h)


@torch.no_grad()
def sample_subgoals(flow, z_t, z_goal, steps=20):
    """Integrate the ODE from noise -> a generated subgoal latent (Euler)."""
    z = torch.randn_like(z_t)
    dt = 1.0 / steps
    for i in range(steps):
        tau = torch.full((z.shape[0], 1), i * dt, device=z.device, dtype=z.dtype)
        z = z + flow(z, tau, z_t, z_goal) * dt
    return z


def main():
    fine_ckpt, out_dir = sys.argv[1], sys.argv[2]
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    cfg.data.sample_length = int(cfg.data.get("n_steps", 91)) - 1
    cfg.data.batch_size = 96

    loader, _, data_config, data_pipeline = init_data(
        env_name=cfg.data.env_name,
        cfg_data=OmegaConf.to_container(cfg.data, resolve=True), device=device)
    if data_pipeline is not None:
        data_pipeline.warm_up()

    jepa, f = build_fine(cfg, data_config, device)
    load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None,
                    device=device, strict=False)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    flow = FlowVelocity(f).to(device)
    opt = AdamW(flow.parameters(), lr=1e-3, weight_decay=1e-5)
    print(f"[flow] f={f} K={K} epochs={epochs} | conditional flow-matching subgoal GENERATOR",
          flush=True)

    last = None
    mu = None
    sd = None
    for epoch in range(epochs):
        t0 = time.time(); tot = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(device, non_blocking=True).float()   # [B,C,T,H,W]
            with torch.no_grad():
                z = jepa.encode(x)                               # [B,f,T,1,1]
            B, _, T = z.shape[0], z.shape[1], z.shape[2]
            zt = z.permute(0, 2, 1, 3, 4).reshape(B * T, f)
            idx = torch.clamp(torch.arange(T, device=device) + K, max=T - 1)
            ztk = z[:, :, idx].permute(0, 2, 1, 3, 4).reshape(B * T, f)   # z1 (real future)
            zg = z[:, :, -1:].expand(B, f, T, 1, 1).permute(0, 2, 1, 3, 4).reshape(B * T, f)
            if mu is None:  # standardize latents to ~unit scale (flow matching needs this, else sampling diverges)
                allz = torch.cat([zt, ztk, zg], 0)
                mu = allz.mean(0, keepdim=True).detach()
                sd = allz.std(0, keepdim=True).clamp_min(1e-3).detach()
            zt = (zt - mu) / sd; ztk = (ztk - mu) / sd; zg = (zg - mu) / sd
            # --- conditional flow-matching loss ---
            z0 = torch.randn_like(ztk)
            tau = torch.rand(ztk.shape[0], 1, device=device)
            z_tau = (1 - tau) * z0 + tau * ztk
            u = ztk - z0
            v = flow(z_tau, tau, zt, zg)
            loss = F.mse_loss(v, u)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
            last = (zt.detach(), zg.detach(), ztk.detach())
        print(f"[flow] epoch {epoch} {time.time()-t0:.0f}s flow_loss={tot/max(nb,1):.5f}", flush=True)
        torch.save({"flow": flow.state_dict(), "K": K, "f": f,
                    "mu": mu.cpu(), "sd": sd.cpu()},
                   os.path.join(out_dir, "flow.pth.tar"))

    # --- presentable diagnostic: flow SAMPLES are diverse (multimodal), not a single averaged point ---
    try:
        zt, zg, ztk = (t[:64] for t in last)
        samples = torch.stack([sample_subgoals(flow, zt, zg, steps=20) for _ in range(4)], dim=0)  # [4,64,f]
        diversity = samples.std(dim=0).mean().item()           # >0 => captures multiple futures
        mean_sample_mse = (samples.mean(0) - ztk).pow(2).mean().item()
        manifold_gap = (samples[0] - ztk).pow(2).mean().item()  # one sample vs a real future
        print(f"[flow] DIAG sample_diversity(std)={diversity:.4f} "
              f"mean-sample_MSE_to_true={mean_sample_mse:.4f} single-sample_MSE={manifold_gap:.4f}",
              flush=True)
        torch.save({"diversity": diversity, "mean_sample_mse": mean_sample_mse},
                   os.path.join(out_dir, "flow_diag.pth.tar"))
    except Exception as e:
        print(f"[flow] diag skipped: {e}", flush=True)

    if data_pipeline is not None:
        data_pipeline.shutdown()
    print(f"[flow] DONE -> {out_dir}/flow.pth.tar", flush=True)


if __name__ == "__main__":
    main()
