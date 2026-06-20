"""Faithful flow-vs-MSE maze visualization using a NEAREST-NEIGHBOR decoder
(the trained xy_head probe collapses everything to the maze centre, so we don't use it).

Per maze we build a bank: render the agent at EVERY free cell, encode -> real latent.
Then any subgoal latent is decoded to the cell whose real latent is closest. This is faithful
(real encoded states at known cells). Diagnostic: NN-decode(z_t) must land on the agent and
NN-decode(z_goal) on the goal -- if so, the decoder is trustworthy and flow's spread is real.

Run: python -m examples.ac_video_jepa.maze.viz_maze_nn <fine> <coarse> <flow> <out> [n_mazes=6] [M=40]
"""
import os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from eb_jepa.datasets.utils import create_env, init_data
from eb_jepa.datasets.maze.maze_solver import solve_a_star
from eb_jepa.datasets.maze.maze_dataset import cell_to_pixel
from eb_jepa.training_utils import load_checkpoint
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals

FLOW_C, MSE_C, AG_C, GOAL_C, BEST_C = "#6A51A3", "#D95F0E", "#1f78b4", "#33a02c", "#6A51A3"


@torch.no_grad()
def main():
    fine_ckpt, coarse_ckpt, flow_ckpt, rdir = sys.argv[1:5]
    n_mazes = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    M = int(sys.argv[6]) if len(sys.argv) > 6 else 40
    os.makedirs(rdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    _, _, env_config, _ = init_data(env_name=cfg.data.env_name,
                                    cfg_data=OmegaConf.to_container(cfg.data, resolve=True), device=device)
    cell_size = float(env_config.cell_size)
    jepa, f = build_fine(cfg, env_config, device)
    load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None, device=device, strict=False)
    jepa.eval()
    cck = torch.load(coarse_ckpt, map_location=device, weights_only=False)
    coarse = CoarsePredictor(f).to(device); coarse.load_state_dict(cck["coarse"]); coarse.eval()
    fck = torch.load(flow_ckpt, map_location=device, weights_only=False)
    flow = FlowVelocity(f).to(device); flow.load_state_dict(fck["flow"]); flow.eval()
    mu, sd = fck["mu"].to(device), fck["sd"].to(device)

    env = create_env(cfg.data.env_name, config=env_config, rng=np.random.default_rng(20240620),
                     n_allowed_steps=800, n_steps=800, max_step_norm=1.5)
    norm = env.normalizer

    def enc_batch(imgs5):                       # imgs5: [N,2,1,H,W] -> [N,f] raw latent
        out = []
        for i in range(0, imgs5.shape[0], 64):
            z = jepa.encode(norm.normalize_state(imgs5[i:i+64].float())).reshape(imgs5[i:i+64].shape[0], f)
            out.append(z)
        return torch.cat(out, 0)

    for ep in range(n_mazes):
        obs, info_e = env.reset()
        obs, _, _, _, info_e = env.step(np.zeros(env.action_space.shape[0]))
        # encode current obs + goal
        zt = enc_batch(_to5(obs, device))
        zg = enc_batch(_to5(info_e["target_obs"], device))
        grid = env.maze_grid.detach().cpu().numpy().astype(np.uint8)
        agent = tuple(int(c) for c in env.agent_cell); goal = tuple(int(c) for c in env.goal_cell)
        solved = solve_a_star(grid, agent, goal); astar = solved[0] if solved else []

        # ---- build the per-maze bank: every free cell -> real latent ----
        free = np.argwhere(grid == 1)                       # [Nf,2] (r,c)
        pix = cell_to_pixel(free, int(cell_size))           # [Nf,2]
        loc_np = pix[:, None, :].astype(np.float32)         # [Nf,1,2] numpy -> env puts on its device
        imgs = env.coord_to_pixel(loc_np)                   # [Nf,1,2,H,W] (on env device)
        imgs = imgs.permute(0, 2, 1, 3, 4).contiguous().to(device)   # [Nf,2,1,H,W] -> GPU
        bankZ = enc_batch(imgs)                             # [Nf,f] raw
        cells = free                                        # [Nf,2]

        def nn_cell(zraw):                                  # [1,f] raw -> (r,c)
            i = int(torch.norm(bankZ - zraw.reshape(1, f), dim=1).argmin().item())
            return cells[i]

        # ---- proposals ----
        mse = nn_cell(coarse(zt, zg))
        # flow cloud (M samples) + best-of-N
        ztn, zgn = (zt - mu) / sd, (zg - mu) / sd
        cand = sample_subgoals(flow, ztn.repeat(M, 1), zgn.repeat(M, 1), steps=20)  # [M,f] norm
        cloud = np.array([nn_cell(c.reshape(1, f) * sd + mu) for c in cand])         # [M,2]
        best = nn_cell(cand[torch.norm(cand - zgn, dim=1).argmin()].reshape(1, f) * sd + mu)
        dzt, dzg = nn_cell(zt), nn_cell(zg)                # diagnostics (should = agent / goal)

        def base(ax, title):
            ax.imshow(grid, cmap="binary_r", origin="upper", interpolation="nearest")
            if len(astar):
                ap = np.array(astar); ax.plot(ap[:, 1], ap[:, 0], color="0.6", lw=1, ls="--", alpha=.8)
            ax.scatter([agent[1]], [agent[0]], s=150, marker="o", c=AG_C, edgecolor="white", lw=1.4, zorder=6, label="agent")
            ax.scatter([goal[1]], [goal[0]], s=300, marker="*", c=GOAL_C, edgecolor="black", lw=1, zorder=6, label="goal")
            ax.scatter([dzt[1]], [dzt[0]], s=120, marker="s", facecolor="none", edgecolor=AG_C, lw=1.6, zorder=5, label="NN(z_t) [should=agent]")
            ax.scatter([dzg[1]], [dzg[0]], s=150, marker="D", facecolor="none", edgecolor=GOAL_C, lw=1.6, zorder=5, label="NN(z_goal) [should=goal]")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

        fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.8), dpi=130)
        base(ax[0], "FLOW: sampled subgoals (NN-decoded)")
        # jitter overlapping cloud points slightly for visibility
        jit = cloud + np.random.uniform(-0.18, 0.18, cloud.shape)
        ax[0].scatter(jit[:, 1], jit[:, 0], s=44, c=FLOW_C, alpha=.30, edgecolor="none", zorder=3, label="flow subgoals (sampled)")
        ax[0].scatter([best[1]], [best[0]], s=170, marker="P", c=BEST_C, edgecolor="black", lw=1.2, zorder=5, label="flow best-of-N")
        base(ax[1], "MSE: one averaged subgoal (NN-decoded)")
        ax[1].scatter([mse[1]], [mse[0]], s=230, marker="X", c=MSE_C, edgecolor="black", lw=1.4, zorder=5, label="MSE subgoal")
        ax[0].legend(loc="upper left", fontsize=5.6, framealpha=.92)
        ax[1].legend(loc="upper left", fontsize=5.6, framealpha=.92)
        n_uniq = len({tuple(c) for c in cloud})
        fig.suptitle(f"Maze {ep}: faithful NN-decode  |  flow hits {n_uniq} distinct cells, MSE 1  "
                     f"(bank = {len(cells)} real states)", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(rdir, f"nn_compare_ep{ep}.png"), bbox_inches="tight")
        plt.close(fig)
        print(f"[nn-viz] maze {ep}: flow distinct cells={n_uniq}, NN(z_t)->{tuple(dzt)} (agent {agent}), "
              f"NN(z_goal)->{tuple(dzg)} (goal {goal})", flush=True)
    print("[nn-viz] done ->", rdir, flush=True)


def _to5(obs, device):                          # single obs [2,H,W] -> [1,2,1,H,W]
    return obs.to(device).float().unsqueeze(0).unsqueeze(2)


if __name__ == "__main__":
    main()
