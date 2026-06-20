"""Faithful flow-subgoal ROLLOUT as a GIF + filmstrip (nearest-neighbor decoder).

For each maze: build a per-cell latent bank (all free cells), then run the FLOW policy
A*-free. Every step we NN-decode the flow subgoal CLOUD and the agent, and draw them on
the maze. Output a GIF (live) + a 5-frame filmstrip PNG (for slides, since PDFs can't
animate). Shows the agent moving while its cloud of valid subgoals updates.

Run: python -m examples.ac_video_jepa.maze.viz_maze_nn_gif <fine> <coarse> <flow> <out>
        [n_mazes=3] [M=30] [lookahead=4] [max_steps=70]
"""
import os, sys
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
from eb_jepa.datasets.maze.maze_dataset import cell_to_pixel
from eb_jepa.hierarchical import CARDINALS, fine_kstep_target
from eb_jepa.training_utils import load_checkpoint
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals

FLOW_C, MSE_C, AG_C, GOAL_C = "#6A51A3", "#D95F0E", "#1f78b4", "#33a02c"


def _to5(obs, device):
    return obs.to(device).float().unsqueeze(0).unsqueeze(2)


@torch.no_grad()
def main():
    fine_ckpt, coarse_ckpt, flow_ckpt, rdir = sys.argv[1:5]
    n_mazes = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    M = int(sys.argv[6]) if len(sys.argv) > 6 else 30
    lookahead = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    max_steps = int(sys.argv[8]) if len(sys.argv) > 8 else 70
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
    OPP = {0: 1, 1: 0, 2: 3, 3: 2}

    def enc_batch(imgs5):
        out = []
        for i in range(0, imgs5.shape[0], 64):
            z = jepa.encode(norm.normalize_state(imgs5[i:i+64].float())).reshape(imgs5[i:i+64].shape[0], f)
            out.append(z)
        return torch.cat(out, 0)

    for ep in range(n_mazes):
        obs, info_e = env.reset()
        obs, _, _, _, info_e = env.step(np.zeros(env.action_space.shape[0]))
        zg = enc_batch(_to5(info_e["target_obs"], device))
        grid = env.maze_grid.detach().cpu().numpy().astype(np.uint8)
        goal = tuple(int(c) for c in env.goal_cell)
        solved = solve_a_star(grid, tuple(int(c) for c in env.agent_cell), goal)
        astar = solved[0] if solved else []
        # per-maze bank
        free = np.argwhere(grid == 1)
        loc_np = cell_to_pixel(free, int(cell_size))[:, None, :].astype(np.float32)
        imgs = env.coord_to_pixel(loc_np).permute(0, 2, 1, 3, 4).contiguous().to(device)
        bankZ = enc_batch(imgs)

        def nn_cell(zraw):
            return free[int(torch.norm(bankZ - zraw.reshape(1, f), dim=1).argmin().item())]

        frames = []; mse_track = []; success = False; blocked = {}; visit = {}; last_rev = -1
        for step in range(max_steps):
            ot = _to5(obs, device); zt = enc_batch(ot)
            ag = tuple(int(c) for c in env.agent_cell)
            ztn, zgn = (zt - mu) / sd, (zg - mu) / sd
            cand = sample_subgoals(flow, ztn.repeat(M, 1), zgn.repeat(M, 1), steps=20)
            cloud = np.array([nn_cell(c.reshape(1, f) * sd + mu) for c in cand])
            mse_cell = nn_cell(coarse(zt, zg))

            fig, ax = plt.subplots(figsize=(4.7, 4.7), dpi=110)
            ax.imshow(grid, cmap="binary_r", origin="upper", interpolation="nearest")
            if len(astar):
                ap = np.array(astar); ax.plot(ap[:, 1], ap[:, 0], color="0.6", lw=1, ls="--", alpha=.7)
            jit = cloud + np.random.uniform(-.18, .18, cloud.shape)
            ax.scatter(jit[:, 1], jit[:, 0], s=40, c=FLOW_C, alpha=.28, edgecolor="none", zorder=3,
                       label="flow subgoals (sampled)")
            ax.scatter([mse_cell[1]], [mse_cell[0]], s=150, marker="X", c=MSE_C, edgecolor="black",
                       lw=1.1, zorder=4, label="MSE subgoal")
            ax.scatter([ag[1]], [ag[0]], s=130, marker="o", c=AG_C, edgecolor="white", lw=1.3, zorder=6,
                       label="agent")
            ax.scatter([goal[1]], [goal[0]], s=260, marker="*", c=GOAL_C, edgecolor="black", lw=1, zorder=6,
                       label="goal")
            ax.legend(loc="upper left", fontsize=6, framealpha=.9)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"maze {ep} - step {step}: flow's diverse subgoals vs MSE's one (A*-free)", fontsize=8)
            fig.tight_layout(); fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)

            # FLOW reacher step
            sg = sample_subgoals(flow, ztn, zgn, steps=20)[0]
            visit[ag] = visit.get(ag, 0) + 1
            dist = []
            for dd in range(4):
                zf = fine_kstep_target(jepa, ot, torch.tensor([dd], device=device), lookahead, cell_size)
                dist.append(float(torch.norm(((zf.reshape(1, f) - mu) / sd)[0] - sg).item()))
            order = sorted(range(4), key=lambda dd: dist[dd])
            candm = [d for d in order if d not in blocked.get(ag, set()) and d != last_rev]
            candm += [d for d in order if d not in candm]
            moved = done = False
            for d in candm:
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
            tag = "succ" if success else "fail"
            imageio.mimsave(os.path.join(rdir, f"nn_roll_ep{ep}_{tag}.gif"), frames, duration=0.22, loop=0)
            # filmstrip: 5 evenly-spaced frames
            idx = [round(i * (len(frames) - 7) / 4) for i in range(5)] if len(frames) > 7 else [0]
            strip = np.concatenate([frames[i] for i in idx], axis=1)
            imageio.imwrite(os.path.join(rdir, f"nn_roll_ep{ep}_strip.png"), strip)
        print(f"[nn-gif] maze {ep}: {'SUCCESS' if success else 'fail'} ({len(frames)} frames)", flush=True)
    print("[nn-gif] done ->", rdir, flush=True)


if __name__ == "__main__":
    main()
