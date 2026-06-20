"""Compare the two coarse high levels: MSE predictor (averaging) vs flow-matching
generator (sampling). Produces the slide figures.

Loads the frozen WM + both trained heads, takes a held-out batch, and for each
(z_t, z_goal) computes the MSE subgoal and flow subgoal(s). Figures:
  1) PCA scatter of real future latents (manifold) + MSE subgoals + flow subgoals
     -> flow points overlay the real cloud (sampled); MSE points cluster (averaged).
  2) histogram of distance-to-nearest-real-state (off-manifold-ness).
  3) diversity bar: flow std across samples (>0) vs MSE (deterministic, 0).

Run: python -m examples.ac_video_jepa.maze.eval_compare <fine_ckpt> <coarse_ckpt> <flow_ckpt> <out_dir> [K=4]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from eb_jepa.datasets.utils import init_data
from eb_jepa.training_utils import load_checkpoint
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals


def main():
    fine_ckpt, coarse_ckpt, flow_ckpt, out_dir = sys.argv[1:5]
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    cfg.data.sample_length = int(cfg.data.get("n_steps", 91)) - 1
    cfg.data.batch_size = 96

    loader, _, data_config, pipe = init_data(
        env_name=cfg.data.env_name,
        cfg_data=OmegaConf.to_container(cfg.data, resolve=True), device=device)
    if pipe is not None:
        pipe.warm_up()

    jepa, f = build_fine(cfg, data_config, device)
    load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None, device=device, strict=False)
    jepa.eval()
    coarse = CoarsePredictor(f).to(device)
    coarse.load_state_dict(torch.load(coarse_ckpt, map_location=device)["coarse"]); coarse.eval()
    flow = FlowVelocity(f).to(device)
    fck = torch.load(flow_ckpt, map_location=device)
    flow.load_state_dict(fck["flow"]); flow.eval()
    mu = fck["mu"].to(device); sd = fck["sd"].to(device)

    x = next(iter(loader))[0].to(device).float()
    with torch.no_grad():
        z = jepa.encode(x)
    B, _, T = z.shape[0], z.shape[1], z.shape[2]
    zt = z.permute(0, 2, 1, 3, 4).reshape(B * T, f)
    idx = torch.clamp(torch.arange(T, device=device) + K, max=T - 1)
    ztk = z[:, :, idx].permute(0, 2, 1, 3, 4).reshape(B * T, f)
    zg = z[:, :, -1:].expand(B, f, T, 1, 1).permute(0, 2, 1, 3, 4).reshape(B * T, f)

    N = min(1500, zt.shape[0])
    sel = torch.randperm(zt.shape[0], device=device)[:N]
    zt_s, zg_s, real = zt[sel], zg[sel], ztk[sel]

    znorm = lambda a: (a - mu) / sd
    zt_n, zg_n, real = znorm(zt_s), znorm(zg_s), znorm(real)   # compare everything in normalized space
    with torch.no_grad():
        mse_sub = znorm(coarse(zt_s, zg_s))                   # coarse predicts raw -> normalize its output
        samples = torch.stack([sample_subgoals(flow, zt_n, zg_n, steps=30) for _ in range(4)], 0)
        flow_sub = samples[0]
        flow_div = samples.std(0).mean().item()

    def min_dist(pts, refs):
        return torch.cdist(pts, refs).min(dim=1).values.cpu().numpy()

    mse_md = min_dist(mse_sub, real)
    flow_md = min_dist(flow_sub, real)
    mse_acc = (mse_sub - real).pow(2).mean().item()
    flow_acc = (flow_sub - real).pow(2).mean().item()

    # PCA(2) on the real future latents
    R = real.cpu().numpy(); mu = R.mean(0); Rc = R - mu
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    P = Vt[:2].T
    proj = lambda M: (M.cpu().numpy() - mu) @ P

    try:
        Rp, Mp, Fp = proj(real), proj(mse_sub), proj(flow_sub)
        plt.figure(figsize=(6.2, 5))
        plt.scatter(Rp[:, 0], Rp[:, 1], s=7, c="#cccccc", label="real future latents (the manifold)")
        plt.scatter(Mp[:, 0], Mp[:, 1], s=10, c="#d62728", alpha=.6, label="MSE subgoals (averaged)")
        plt.scatter(Fp[:, 0], Fp[:, 1], s=10, c="#2a6fdb", alpha=.6, label="flow subgoals (sampled)")
        plt.legend(fontsize=8); plt.title("Subgoals in latent space (PCA)\nflow samples overlay real states; MSE collapses inward")
        plt.tight_layout(); plt.savefig(f"{out_dir}/compare_pca.png", dpi=130); plt.close()

        plt.figure(figsize=(6, 4))
        plt.hist(mse_md, bins=40, alpha=.6, color="#d62728", label=f"MSE  (mean {mse_md.mean():.2f})")
        plt.hist(flow_md, bins=40, alpha=.6, color="#2a6fdb", label=f"flow (mean {flow_md.mean():.2f})")
        plt.xlabel("distance to nearest REAL state  (lower = more valid)"); plt.ylabel("count")
        plt.legend(); plt.title("Off-manifold-ness of generated subgoals")
        plt.tight_layout(); plt.savefig(f"{out_dir}/compare_manifold.png", dpi=130); plt.close()

        plt.figure(figsize=(4.5, 4))
        plt.bar(["MSE\n(averages)", "flow\n(samples)"], [0.0, flow_div], color=["#d62728", "#2a6fdb"])
        plt.ylabel("subgoal diversity (std across samples)")
        plt.title("Flow captures MULTIPLE futures;\nMSE gives one averaged point")
        plt.tight_layout(); plt.savefig(f"{out_dir}/compare_diversity.png", dpi=130); plt.close()
    except Exception as e:
        print(f"[compare] figure error: {e}", flush=True)

    metrics = {"flow_diversity": flow_div, "mse_diversity": 0.0,
               "mse_onmanifold_mean": float(mse_md.mean()), "flow_onmanifold_mean": float(flow_md.mean()),
               "mse_acc_to_true": mse_acc, "flow_acc_to_true": flow_acc, "n_points": int(N)}
    json.dump(metrics, open(f"{out_dir}/compare_metrics.json", "w"), indent=2)
    print("[compare] DONE", json.dumps(metrics), flush=True)
    if pipe is not None:
        pipe.shutdown()


if __name__ == "__main__":
    main()
