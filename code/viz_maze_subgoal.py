"""Visualize, ON THE MAZE, how the high level proposes subgoals as the agent navigates:
  - FLOW samples a CLOUD of subgoal latents (diverse, should hug valid corridors)
  - MSE (coarse) predicts ONE subgoal latent (often averaged -> into a wall)

Both decoded to maze cells via the trained xy_head probe. The agent is driven by the
FLOW policy (real A*-free rollout). Outputs per maze:
  viz_flow_ep{e}.gif      -- agent moving, flow cloud + MSE point updating each step
  viz_compare_ep{e}.png   -- one state, flow cloud (left) vs MSE point (right), side by side

Run: python -m examples.ac_video_jepa.maze.viz_maze_subgoal \
       results/maze_value/latest.pth.tar results/coarse_smoke/coarse.pth.tar \
       results/flow/flow.pth.tar results/viz_maze [num_mazes=4] [M=60] [lookahead=4]
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from omegaconf import OmegaConf

from eb_jepa.datasets.utils import create_env, init_data
from eb_jepa.datasets.maze.maze_solver import solve_a_star
from eb_jepa.hierarchical import CARDINALS, fine_kstep_target
from eb_jepa.state_decoder import MLPXYHead
from eb_jepa.training_utils import load_checkpoint
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals

FLOW_C = "#6A51A3"   # purple
MSE_C  = "#D95F0E"   # orange
AG_C   = "#1f78b4"   # blue agent
GOAL_C = "#33a02c"   # green goal


@torch.no_grad()
def main():
    fine_ckpt, coarse_ckpt, flow_ckpt, rdir = sys.argv[1:5]
    num_mazes = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    M = int(sys.argv[6]) if len(sys.argv) > 6 else 60
    lookahead = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    os.makedirs(rdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    _, _, env_config, _ = init_data(env_name=cfg.data.env_name,
                                    cfg_data=OmegaConf.to_container(cfg.data, resolve=True),
                                    device=device)
    cell_size = float(env_config.cell_size)
    jepa, f = build_fine(cfg, env_config, device)
    info = load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None,
                           device=device, strict=False)
    jepa.eval()

    # heads
    cck = torch.load(coarse_ckpt, map_location=device, weights_only=False)
    coarse = CoarsePredictor(f).to(device); coarse.load_state_dict(cck["coarse"]); coarse.eval()
    fck = torch.load(flow_ckpt, map_location=device, weights_only=False)
    flow = FlowVelocity(f).to(device); flow.load_state_dict(fck["flow"]); flow.eval()
    mu = fck["mu"].to(device); sd = fck["sd"].to(device)

    env = create_env(cfg.data.env_name, config=env_config,
                     rng=np.random.default_rng(20240620),
                     n_allowed_steps=800, n_steps=800, max_step_norm=1.5)
    norm = env.normalizer
    xy_head = MLPXYHead(input_shape=f, normalizer=norm).to(device)
    if "xy_head_state_dict" in info:
        xy_head.load_state_dict(info["xy_head_state_dict"])
    xy_head.eval()
    off = (cell_size - 1) / 2.0

    def obs_tensor(o):
        return norm.normalize_state(o.to(dtype=torch.float32, device=device)).unsqueeze(0).unsqueeze(2)

    def latent_to_xy(z):                       # z: [B,f] raw -> [B,2] continuous (col=x,row=y)
        z5 = z.float().reshape(z.shape[0], f, 1, 1, 1)   # xy_head wants [bs,c,t,h,w]
        xy = norm.unnormalize_location(xy_head(z5).permute(0, 2, 1)[:, 0])
        return ((xy - off) / cell_size).cpu().numpy()

    def flow_cloud(zt, zg, m):                 # -> [m,2] cells (continuous)
        ztn = ((zt - mu) / sd).repeat(m, 1)
        zgn = ((zg - mu) / sd).repeat(m, 1)
        sg = sample_subgoals(flow, ztn, zgn, steps=20)     # [m,f] normalized
        return latent_to_xy(sg * sd + mu)

    def mse_point(zt, zg):                      # -> [2]
        return latent_to_xy(coarse(zt, zg))[0]

    def flow_bestN(zt, zg, m):                  # -> [2] the goal-closest sampled subgoal
        ztn = ((zt - mu) / sd).repeat(m, 1); zgn = ((zg - mu) / sd).repeat(m, 1)
        cand = sample_subgoals(flow, ztn, zgn, steps=20)
        sg = cand[torch.norm(cand - ((zg - mu) / sd), dim=1).argmin()]
        return latent_to_xy((sg.reshape(1, f) * sd + mu))[0]

    def draw(ax, grid, agent, goal, flow_xy, mse_xy, apath=None, title="",
             best_xy=None, zt_xy=None, zg_xy=None):
        ax.imshow(grid, cmap="binary_r", origin="upper", interpolation="nearest")
        if apath is not None and len(apath):
            ap = np.array(apath)
            ax.plot(ap[:, 1], ap[:, 0], color="0.6", lw=1.0, ls="--", alpha=0.8, zorder=2)
        # DIAGNOSTIC: where the probe decodes z_t and z_goal (should sit on agent / goal)
        if zt_xy is not None:
            ax.scatter([zt_xy[0]], [zt_xy[1]], s=120, marker="s", facecolor="none",
                       edgecolor=AG_C, lw=1.6, zorder=4, label="probe(z_t)  [should = agent]")
        if zg_xy is not None:
            ax.scatter([zg_xy[0]], [zg_xy[1]], s=160, marker="D", facecolor="none",
                       edgecolor=GOAL_C, lw=1.6, zorder=4, label="probe(z_goal) [should = goal]")
        if flow_xy is not None:
            ax.scatter(flow_xy[:, 0], flow_xy[:, 1], s=42, c=FLOW_C, alpha=0.30,
                       edgecolor="none", zorder=3, label="flow subgoals (sampled)")
        if best_xy is not None:
            ax.scatter([best_xy[0]], [best_xy[1]], s=180, marker="P", c=FLOW_C,
                       edgecolor="black", lw=1.3, zorder=5, label="flow best-of-N (goal-closest)")
        if mse_xy is not None:
            ax.scatter([mse_xy[0]], [mse_xy[1]], s=240, marker="X", c=MSE_C,
                       edgecolor="black", lw=1.4, zorder=5, label="MSE subgoal (averaged)")
        ax.scatter([agent[1]], [agent[0]], s=150, marker="o", c=AG_C,
                   edgecolor="white", lw=1.4, zorder=6, label="agent (the moving dot)")
        ax.scatter([goal[1]], [goal[0]], s=320, marker="*", c=GOAL_C,
                   edgecolor="black", lw=1.0, zorder=6, label="goal")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

    OPP = {0: 1, 1: 0, 2: 3, 3: 2}
    for ep in range(num_mazes):
        obs, info_e = env.reset()
        obs, _, _, _, info_e = env.step(np.zeros(env.action_space.shape[0]))
        goal_img = info_e["target_obs"]
        zg = jepa.encode(obs_tensor(goal_img)).reshape(1, f)
        grid = env.maze_grid.detach().cpu().numpy().astype(np.uint8)
        goal_cell = tuple(int(c) for c in env.goal_cell)
        solved = solve_a_star(grid, tuple(int(c) for c in env.agent_cell), goal_cell)
        astar = solved[0] if solved else []
        max_steps = min(int(4.0 * (len(astar) - 1 if astar else 60) + 10), 400)

        frames = []; blocked = {}; visit = {}; last_rev = -1; success = False
        saved_compare = False
        for step in range(max_steps):
            ot = obs_tensor(obs)
            zt = jepa.encode(ot).reshape(1, f)
            ag = tuple(int(c) for c in env.agent_cell)
            fcloud = flow_cloud(zt, zg, M)
            mpt = mse_point(zt, zg)
            bpt = flow_bestN(zt, zg, M)
            zt_xy = latent_to_xy(zt)[0]      # probe diagnostic
            zg_xy = latent_to_xy(zg)[0]

            # one-time side-by-side compare still (at the start state)
            if not saved_compare:
                fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.6), dpi=130)
                draw(ax[0], grid, ag, goal_cell, fcloud, None, astar,
                     "FLOW: sampled cloud + best-of-N pick", best_xy=bpt,
                     zt_xy=zt_xy, zg_xy=zg_xy)
                draw(ax[1], grid, ag, goal_cell, None, mpt, astar,
                     "MSE: one averaged subgoal", zt_xy=zt_xy, zg_xy=zg_xy)
                ax[0].legend(loc="upper left", fontsize=5.6, framealpha=0.9)
                fig.suptitle(f"Maze {ep}: subgoals + probe diagnostic "
                             f"(hollow = probe(z_t)/probe(z_goal); if they miss agent/goal the probe is the issue)",
                             fontsize=9.5)
                fig.tight_layout(rect=[0, 0, 1, 0.95])
                fig.savefig(os.path.join(rdir, f"viz_compare_ep{ep}.png"), bbox_inches="tight")
                plt.close(fig)
                saved_compare = True

            # rollout frame (flow policy navigating)
            fig, axx = plt.subplots(figsize=(4.6, 4.6), dpi=110)
            draw(axx, grid, ag, goal_cell, fcloud, mpt, astar,
                 f"maze {ep} · step {step} · flow navigating (A*-free)")
            axx.legend(loc="upper left", fontsize=6.5, framealpha=0.9)
            fig.tight_layout(); fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)

            # FLOW reacher decision (latent distance to a single sampled subgoal)
            sg = sample_subgoals(flow, (zt - mu) / sd, (zg - mu) / sd, steps=20)[0]
            visit[ag] = visit.get(ag, 0) + 1
            dist = []
            for dd in range(4):
                zf = fine_kstep_target(jepa, ot, torch.tensor([dd], device=device), lookahead, cell_size)
                d = float(torch.norm(((zf.reshape(1, f) - mu) / sd)[0] - sg).item())
                dist.append(d)
            order = sorted(range(4), key=lambda dd: dist[dd])
            cand = [d for d in order if d not in blocked.get(ag, set()) and d != last_rev]
            cand += [d for d in order if d not in cand]
            moved = False; done = False
            for d in cand:
                prev = env.agent_cell.copy()
                obs, _, done, trunc, info_e = env.step((CARDINALS[d] * cell_size).cpu().numpy())
                if not np.array_equal(env.agent_cell, prev):
                    moved = True; last_rev = OPP[d]; break
                blocked.setdefault(ag, set()).add(d)
                if done or trunc:
                    break
            if done:
                success = True; break
            if not moved:
                break

        if frames:
            frames += [frames[-1]] * 6
            imageio.mimsave(os.path.join(rdir, f"viz_flow_ep{ep}_{'succ' if success else 'fail'}.gif"),
                            frames, duration=0.18, loop=0)
        print(f"[viz] maze {ep}: {'SUCCESS' if success else 'fail'}  ({len(frames)} frames)", flush=True)
    print("[viz] done ->", rdir, flush=True)


if __name__ == "__main__":
    main()
