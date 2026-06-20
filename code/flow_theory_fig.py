#!/usr/bin/env python3
"""The canonical 'what flow matching does' figure, made cleanly by us:
  (A) the probability path: a base Gaussian (tau=0) morphs into the data (tau=1)
  (B) the learned velocity field (arrows) + sample trajectories noise->data (straight)
Target = two-moons (the textbook flow-matching demo distribution).

Outputs: figures/flow_theory.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
os.makedirs("figures", exist_ok=True)
BASE_C = "0.55"; DATA_C = "#41AB5D"; TRAJ_C = "#6A51A3"; FIELD_C = "#D95F0E"


def two_moons(n, noise=0.06):
    t = rng.uniform(0, np.pi, n // 2)
    a = np.stack([np.cos(t), np.sin(t)], 1) + rng.normal(0, noise, (n // 2, 2))
    b = np.stack([1 - np.cos(t), -np.sin(t) + 0.5], 1) + rng.normal(0, noise, (n // 2, 2))
    pts = np.concatenate([a, b], 0)
    pts = (pts - pts.mean(0)) / 1.2
    return pts


def main():
    N = 1400
    data = two_moons(N)
    base = rng.normal(0, 0.45, (N, 2))
    perm = rng.permutation(N)
    z0, z1 = base, data[perm]            # OT pairing (random is fine in 2D demo)

    fig = plt.figure(figsize=(11, 4.3), dpi=140)

    # ---- (A) probability path: snapshots at tau = 0, .5, 1 ----
    axA = fig.add_subplot(1, 2, 1)
    for tau, a, lab in [(0.0, 0.25, r"$\tau=0$ (noise)"),
                        (0.5, 0.45, r"$\tau=0.5$"),
                        (1.0, 0.9, r"$\tau=1$ (data)")]:
        zt = (1 - tau) * z0 + tau * z1
        c = BASE_C if tau == 0 else (DATA_C if tau == 1 else TRAJ_C)
        axA.scatter(zt[:, 0], zt[:, 1] + tau * 0.0, s=4, c=c, alpha=a, label=lab)
    axA.set_title(r"Probability path  $z_\tau=(1-\tau)z_0+\tau z_1$", fontsize=11)
    axA.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axA.set_xticks([]); axA.set_yticks([]); axA.set_aspect("equal")

    # ---- (B) velocity field (quiver) + trajectories ----
    axB = fig.add_subplot(1, 2, 2)
    # marginal field estimate on a grid: average (z1-z0) of pairs whose z_tau lands near the cell
    gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 17), np.linspace(-1.4, 1.4, 15))
    U = np.zeros_like(gx); V = np.zeros_like(gy)
    taus = np.linspace(0, 1, 6)
    allz = np.concatenate([(1 - t) * z0 + t * z1 for t in taus], 0)
    allv = np.concatenate([z1 - z0 for _ in taus], 0)
    for i in range(gx.shape[0]):
        for j in range(gx.shape[1]):
            d2 = (allz[:, 0] - gx[i, j]) ** 2 + (allz[:, 1] - gy[i, j]) ** 2
            w = np.exp(-d2 / (2 * 0.12 ** 2))
            if w.sum() > 1e-6:
                U[i, j] = (w * allv[:, 0]).sum() / w.sum()
                V[i, j] = (w * allv[:, 1]).sum() / w.sum()
    axB.quiver(gx, gy, U, V, color=FIELD_C, alpha=0.55, scale=22, width=0.004)
    # a few trajectories
    for i in rng.choice(N, 26, replace=False):
        seg = np.stack([(1 - t) * z0[i] + t * z1[i] for t in np.linspace(0, 1, 20)])
        axB.plot(seg[:, 0], seg[:, 1], color=TRAJ_C, lw=0.7, alpha=0.5)
    axB.scatter(base[:, 0], base[:, 1], s=4, c=BASE_C, alpha=0.25)
    axB.scatter(data[:, 0], data[:, 1], s=4, c=DATA_C, alpha=0.5)
    axB.set_title(r"Velocity field $v_\theta$ carries noise $\to$ data", fontsize=11)
    axB.set_xticks([]); axB.set_yticks([]); axB.set_aspect("equal")
    axB.set_xlim(-1.7, 1.7); axB.set_ylim(-1.5, 1.5)

    fig.suptitle("Flow matching: learn a velocity field whose ODE transports a simple "
                 "noise distribution onto the data", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/flow_theory.png", bbox_inches="tight")
    print("wrote figures/flow_theory.png")


if __name__ == "__main__":
    main()
