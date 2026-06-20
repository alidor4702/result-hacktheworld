"""A*-FREE maze navigation with OUR latent high level (coarse MLP or flow generator).

Same closed loop as eval_subgoal.py, but the high level outputs a target *latent*
(subgoal summary), and the low-level reacher scores cardinals by LATENT distance of
the K-step fine-WM endpoint to that target latent (no x/y waypoint, no probe needed
for the decision). This gives OUR method's navigation success rate, comparable to the
shipped A*-trained subgoal (62.5%).

Run: python -m examples.ac_video_jepa.maze.eval_ours <fine_ckpt> <head_ckpt> <coarse|flow>
        <results_dir> [num_ep=8] [lookahead=4] [revisit_pen=0.05] [n_gifs=4] [budget_factor=4] [margin=10]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from eb_jepa.datasets.utils import create_env, init_data
from eb_jepa.datasets.maze.maze_solver import solve_a_star
from eb_jepa.hierarchical import CARDINALS, fine_kstep_target
from eb_jepa.state_decoder import MLPXYHead
from eb_jepa.training_utils import load_checkpoint
from eb_jepa.vis_utils import save_gif
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals


@torch.no_grad()
def main():
    fine_ckpt, head_ckpt, method, rdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    num_ep = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    lookahead = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    revisit_pen = float(sys.argv[7]) if len(sys.argv) > 7 else 0.05
    n_gifs = int(sys.argv[8]) if len(sys.argv) > 8 else 4
    budget_factor = float(sys.argv[9]) if len(sys.argv) > 9 else 4.0
    budget_margin = int(sys.argv[10]) if len(sys.argv) > 10 else 10
    os.makedirs(rdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    _, _, env_config, _ = init_data(env_name=cfg.data.env_name,
                                    cfg_data=OmegaConf.to_container(cfg.data, resolve=True),
                                    device=device)
    cell_size = float(env_config.cell_size)
    n_allowed = 800
    jepa, f = build_fine(cfg, env_config, device)
    info = load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None,
                           device=device, strict=False)
    jepa.eval()

    # --- OUR high level (latent) ---
    hck = torch.load(head_ckpt, map_location=device, weights_only=False)
    if method == "flow":
        head = FlowVelocity(f).to(device); head.load_state_dict(hck["flow"]); head.eval()
        mu = hck["mu"].to(device); sd = hck["sd"].to(device)
        def make_subgoal(zt, zg):                # zt,zg: [1,f] raw -> [f] (normalized space)
            return sample_subgoals(head, (zt - mu) / sd, (zg - mu) / sd, steps=20)[0]
        def normf(zf):                           # [1,f] raw -> [1,f] normalized
            return (zf - mu) / sd
    else:
        head = CoarsePredictor(f).to(device); head.load_state_dict(hck["coarse"]); head.eval()
        def make_subgoal(zt, zg):
            return head(zt, zg)[0]               # [f] raw
        def normf(zf):
            return zf

    env = create_env(cfg.data.env_name, config=env_config, n_allowed_steps=n_allowed,
                     n_steps=n_allowed, max_step_norm=1.5)
    norm = env.normalizer
    xy_head = MLPXYHead(input_shape=f, normalizer=norm).to(device)
    if "xy_head_state_dict" in info:
        xy_head.load_state_dict(info["xy_head_state_dict"])
    xy_head.eval()

    def obs_tensor(o):
        return norm.normalize_state(o.to(dtype=torch.float32, device=device)).unsqueeze(0).unsqueeze(2)
    off = (cell_size - 1) / 2.0
    def pred_cell(z):
        xy = norm.unnormalize_location(xy_head(z.float()).permute(0, 2, 1)[:, 0])[0]
        return (int(round((float(xy[0]) - off) / cell_size)),
                int(round((float(xy[1]) - off) / cell_size)))

    print(f"[ours-eval:{method}] A*-FREE latent reacher | {num_ep} mazes | lookahead={lookahead}", flush=True)
    successes = []; spls = []; OPP = {0: 1, 1: 0, 2: 3, 3: 2}
    for ep in range(num_ep):
        obs, info_e = env.reset()
        obs, _, _, _, info_e = env.step(np.zeros(env.action_space.shape[0]))
        goal_img = info_e["target_obs"] if "target_obs" in info_e else None
        if goal_img is None:
            raise RuntimeError("need target_obs (goal image) to encode the goal latent")
        zg = jepa.encode(obs_tensor(goal_img)).reshape(1, f)
        grid = env.maze_grid.detach().cpu().numpy().astype(np.uint8)
        solved = solve_a_star(grid, tuple(int(c) for c in env.agent_cell),
                              tuple(int(c) for c in env.goal_cell))
        astar_len = (len(solved[0]) - 1) if solved else 100
        max_steps = min(int(budget_factor * astar_len + budget_margin), n_allowed)
        frames = [obs]; n_moves = 0; success = False; blocked = {}; visit = {}; last_rev = -1
        for step in range(max_steps):
            ot = obs_tensor(obs)
            zt = jepa.encode(ot).reshape(1, f)
            sg = make_subgoal(zt, zg)                              # target latent [f]
            cell = tuple(int(c) for c in env.agent_cell)
            visit[cell] = visit.get(cell, 0) + 1
            dist = []
            for dd in range(4):
                zf = fine_kstep_target(jepa, ot, torch.tensor([dd], device=device), lookahead, cell_size)
                d = float(torch.norm(normf(zf.reshape(1, f))[0] - sg).item())   # LATENT distance
                if revisit_pen > 0:
                    d += revisit_pen * visit.get(pred_cell(zf), 0)
                dist.append(d)
            order = sorted(range(4), key=lambda dd: dist[dd])
            cand = [d for d in order if d not in blocked.get(cell, set()) and d != last_rev]
            cand += [d for d in order if d not in cand]
            moved = False; done = False
            for d in cand:
                prev = env.agent_cell.copy()
                obs, _, done, trunc, info_e = env.step((CARDINALS[d] * cell_size).cpu().numpy())
                if not np.array_equal(env.agent_cell, prev):
                    moved = True; last_rev = OPP[d]; frames.append(obs); n_moves += 1; break
                blocked.setdefault(cell, set()).add(d)
                if done or trunc:
                    break
            if done:
                success = True; break
            if not moved:
                break
        successes.append(float(success))
        spls.append((astar_len / max(n_moves, astar_len)) if success else 0.0)
        if ep < n_gifs and len(frames) > 1:
            try:
                save_gif(torch.stack([fr.to(torch.float32) for fr in frames]),
                         os.path.join(rdir, f"ep{ep}_{'succ' if success else 'fail'}.gif"),
                         fps=8, show_frame_numbers=True, goal_frame=goal_img)
            except Exception as e:
                print(f"   [gif ep{ep}] skipped: {e}", flush=True)
        print(f"[ours-eval:{method}] ep {ep}: {'SUCCESS' if success else 'fail'}", flush=True)
    sr = float(np.mean(successes)); spl = float(np.mean(spls))
    json.dump({"method": method, "success_rate": sr, "spl": spl, "num_episodes": num_ep,
               "astar_free": True, "budget": f"{budget_factor}xA*+{budget_margin}"},
              open(os.path.join(rdir, f"ours_eval_{method}.json"), "w"), indent=2)
    print(f"[ours-eval:{method}] A*-FREE success={sr*100:.2f}%  SPL={spl:.3f}  over {num_ep} mazes", flush=True)


if __name__ == "__main__":
    main()
