#!/usr/bin/env python3
"""Didactic visualization: flow matching vs diffusion (DDPM-style) transporting a
cloud of points from NOISE into a target 'image' (a point-cloud of text).

Outputs (into figures/):
  flow_vs_diffusion.gif        -- side-by-side animation, noise -> 'GOAL'
  flow_vs_diffusion_trails.png -- static 'trails' still for slides
  mse_collapse_2d.png          -- why MSE averages two valid futures into a wall

Self-contained 2D toy. Flow = straight-line rectified-flow transport (the optimum a
trained flow learns). Diffusion = real annealed Langevin on a Gaussian-mixture target
(the analytic score), giving the characteristic jittery, many-step denoising path.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

rng = np.random.default_rng(7)
os.makedirs("figures", exist_ok=True)

FLOW_C = "#6A51A3"   # purple (our flow)
DDPM_C = "#D95F0E"   # orange (diffusion)
TGT_C  = "#41AB5D"   # green target


def text_points(text="GOAL", n=520, size=(460, 180)):
    img = Image.new("L", size, 0)
    d = ImageDraw.Draw(img)
    font = None
    for cand in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/Library/Fonts/Arial.ttf"]:
        try:
            font = ImageFont.truetype(cand, 130); break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    bbox = d.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((size[0] - w) / 2 - bbox[0], (size[1] - h) / 2 - bbox[1]),
           text, fill=255, font=font)
    arr = np.array(img)
    ys, xs = np.where(arr > 128)
    idx = rng.choice(len(xs), size=n, replace=len(xs) < n)
    px = (xs[idx] / size[0]) * 2 - 1
    py = -((ys[idx] / size[1]) * 2 - 1)
    return np.stack([px * 2.2, py * 0.85], axis=1)  # (n,2), nice aspect


def gmm_score(x, centers, sigma):
    """grad log p for an isotropic Gaussian mixture centred on `centers`."""
    diff = x[:, None, :] - centers[None, :, :]      # (N,M,2)
    d2 = (diff ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma ** 2))
    w = w / (w.sum(1, keepdims=True) + 1e-9)
    return -(w[:, :, None] * diff).sum(1) / sigma ** 2


def main():
    target = text_points("GOAL")
    N = target.shape[0]
    noise = rng.normal(0, 0.6, size=(N, 2))
    col = (target[:, 0] - target[:, 0].min())
    col = col / (col.max() + 1e-9)                  # colour gradient along the word

    # ----- FLOW MATCHING: straight-line transport (rectified-flow optimum) -----
    Tf = 34
    perm = rng.permutation(N)
    z0, z1 = noise, target[perm]
    flow = np.stack([(1 - t) * z0 + t * z1 for t in np.linspace(0, 1, Tf)], 0)

    # ----- DIFFUSION (DDPM-style): annealed Langevin on the GMM target -----
    Td = 90
    x = noise.copy()
    ddpm = [x.copy()]
    for s in np.linspace(0.85, 0.035, Td):
        step = 0.6 * s ** 2
        x = x + step * gmm_score(x, target, s) + np.sqrt(2 * step) * rng.normal(size=x.shape)
        ddpm.append(x.copy())
    ddpm = np.array(ddpm)

    lim = 2.7
    # ---------- animated GIF (synchronised progress 0..1) ----------
    frames, F = [], 46
    for k in range(F):
        p = k / (F - 1)
        fi = min(Tf - 1, int(p * (Tf - 1)))
        di = min(len(ddpm) - 1, int(p * (len(ddpm) - 1)))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), dpi=110)
        for a in ax:
            a.set_xlim(-lim, lim); a.set_ylim(-1.6, 1.6)
            a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
        ax[0].scatter(flow[fi, :, 0], flow[fi, :, 1], s=7, c=col, cmap="viridis")
        ax[0].set_title(f"Flow matching  ·  straight & fast  (step {fi+1}/{Tf})",
                        color=FLOW_C, fontsize=11, fontweight="bold")
        ax[1].scatter(ddpm[di, :, 0], ddpm[di, :, 1], s=7, c=col, cmap="viridis")
        ax[1].set_title(f"Diffusion (DDPM)  ·  jittery & many-step  (step {di+1}/{len(ddpm)})",
                        color=DDPM_C, fontsize=11, fontweight="bold")
        fig.suptitle("Same noise  →  same target 'image'.  Flow takes a few straight steps; diffusion wanders.",
                     fontsize=10.5)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    frames += [frames[-1]] * 8
    imageio.mimsave("figures/flow_vs_diffusion.gif", frames, duration=0.09, loop=0)
    print("wrote figures/flow_vs_diffusion.gif")

    # ---------- static 'trails' still ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for a in ax:
        a.set_xlim(-lim, lim); a.set_ylim(-1.6, 1.6)
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    sub = rng.choice(N, 70, replace=False)
    for i in sub:
        ax[0].plot(flow[:, i, 0], flow[:, i, 1], color=FLOW_C, lw=0.5, alpha=0.35)
        ax[1].plot(ddpm[:, i, 0], ddpm[:, i, 1], color=DDPM_C, lw=0.4, alpha=0.30)
    ax[0].scatter(noise[:, 0], noise[:, 1], s=5, c="gray", alpha=0.5, label="noise (start)")
    ax[0].scatter(target[:, 0], target[:, 1], s=6, c=TGT_C, label="target (end)")
    ax[1].scatter(noise[:, 0], noise[:, 1], s=5, c="gray", alpha=0.5)
    ax[1].scatter(ddpm[-1, :, 0], ddpm[-1, :, 1], s=6, c=TGT_C)
    ax[0].set_title("Flow matching: ~straight paths, few steps", color=FLOW_C, fontweight="bold")
    ax[1].set_title("Diffusion (DDPM): wiggly paths, many steps", color=DDPM_C, fontweight="bold")
    ax[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("Transporting a noise cloud into a target 'image' — why flow needs far fewer steps",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("figures/flow_vs_diffusion_trails.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/flow_vs_diffusion_trails.png")

    # ---------- MSE-collapse toy ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=130)
    A = rng.normal([-1.2, 0.7], 0.16, size=(120, 2))
    B = rng.normal([1.2, 0.7], 0.16, size=(120, 2))
    ax.add_patch(plt.Rectangle((-0.35, -1.4), 0.7, 1.9, color="black", alpha=0.78, zorder=1))
    ax.text(0, -1.05, "WALL", color="white", ha="center", fontsize=11, fontweight="bold", zorder=3)
    ax.scatter(A[:, 0], A[:, 1], s=12, c=TGT_C, alpha=0.8, label="valid future A (go left)")
    ax.scatter(B[:, 0], B[:, 1], s=12, c="#1f78b4", alpha=0.8, label="valid future B (go right)")
    mean = np.concatenate([A, B]).mean(0)
    ax.scatter(*mean, s=300, marker="X", c=DDPM_C, edgecolor="black", lw=1.5, zorder=4,
               label="MSE prediction = average (A+B)/2")
    ax.annotate("MSE lands in the WALL", mean, (mean[0] + 0.15, mean[1] - 0.7),
                color=DDPM_C, fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=DDPM_C))
    fs = np.concatenate([A[rng.choice(120, 9)], B[rng.choice(120, 9)]])
    ax.scatter(fs[:, 0], fs[:, 1], s=70, facecolor="none", edgecolor=FLOW_C, lw=1.8, zorder=5,
               label="flow samples = real A or B")
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.6, 1.4)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.legend(loc="upper center", fontsize=8.2, framealpha=0.95, ncol=1)
    ax.set_title("Why averaging fails: MSE = the midpoint (a wall); flow samples a real branch",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig("figures/mse_collapse_2d.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/mse_collapse_2d.png")


if __name__ == "__main__":
    main()
