"""A*-FREE maze navigation with OUR latent high level + the cheap inference-time fixes.

Modes (arg 3):
  coarse      - MSE regressor (baseline)
  flow        - flow sample, 1 draw (baseline)
  flow_bestN  - sample M subgoals, KEEP the one closest to the goal latent (uses diversity)
  flow_guide  - goal-guided sampling: v = v_theta + w*(z_goal - z) during the ODE
  flow_snapN  - flow_bestN, then SNAP the subgoal to the nearest real latent in a per-maze bank
                (bank built A*-free from the agent's own visited states; on-manifold target)

All share the SAME frozen reacher / budget / paired maze seed, so differences are the high level only.
Run: python -m examples.ac_video_jepa.maze.eval_ours_v2 <fine> <coarse_ckpt> <flow_ckpt> <mode>
        <out_dir> [num_ep=50] [lookahead=4] [M=16] [w=0.5] [seed=1234]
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
from examples.ac_video_jepa.maze.maze_fine_wm import build_fine
from examples.ac_video_jepa.maze.main_coarse import CoarsePredictor
from examples.ac_video_jepa.maze.main_flow import FlowVelocity, sample_subgoals


def sample_guided(flow, zt_n, zg_n, steps, w):
    z = torch.randn_like(zt_n)
    dt = 1.0 / steps
    for i in range(steps):
        tau = torch.full((z.shape[0], 1), i * dt, device=z.device, dtype=z.dtype)
        v = flow(z, tau, zt_n, zg_n) + w * (zg_n - z)
        z = z + v * dt
    return z


@torch.no_grad()
def main():
    fine_ckpt, coarse_ckpt, flow_ckpt, mode, rdir = sys.argv[1:6]
    num_ep = int(sys.argv[6]) if len(sys.argv) > 6 else 50
    lookahead = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    M = int(sys.argv[8]) if len(sys.argv) > 8 else 16
    w = float(sys.argv[9]) if len(sys.argv) > 9 else 0.5
    seed = int(sys.argv[10]) if len(sys.argv) > 10 else 1234
    revisit_pen, budget_factor, budget_margin, n_allowed = 0.05, 4.0, 10, 800
    os.makedirs(rdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(Path(fine_ckpt).parent / "config.yaml")
    _, _, env_config, _ = init_data(env_name=cfg.data.env_name,
                                    cfg_data=OmegaConf.to_container(cfg.data, resolve=True), device=device)
    cell_size = float(env_config.cell_size)
    jepa, f = build_fine(cfg, env_config, device)
    info = load_checkpoint(Path(fine_ckpt), jepa, optimizer=None, scheduler=None, device=device, strict=False)
    jepa.eval()

    cck = torch.load(coarse_ckpt, map_location=device, weights_only=False)
    coarse = CoarsePredictor(f).to(device); coarse.load_state_dict(cck["coarse"]); coarse.eval()
    fck = torch.load(flow_ckpt, map_location=device, weights_only=False)
    flow = FlowVelocity(f).to(device); flow.load_state_dict(fck["flow"]); flow.eval()
    mu = fck["mu"].to(device); sd = fck["sd"].to(device)

    use_flow = mode.startswith("flow")
    def normf(zf):
        return (zf - mu) / sd if use_flow else zf

    def make_subgoal(zt, zg, bank=None):
        ztn, zgn = (zt - mu) / sd, (zg - mu) / sd
        if mode == "coarse":
            return coarse(zt, zg)[0]
        if mode == "flow":
            return sample_subgoals(flow, ztn, zgn, steps=20)[0]
        if mode == "flow_guide":
            return sample_guided(flow, ztn, zgn, steps=20, w=w)[0]
        # flow_bestN / flow_snapN: sample M, keep the one closest to the goal latent
        cand = sample_subgoals(flow, ztn.repeat(M, 1), zgn.repeat(M, 1), steps=20)   # [M,f] norm
        sg = cand[torch.norm(cand - zgn, dim=1).argmin()]
        if mode == "flow_snapN" and bank is not None and len(bank):
            B = torch.stack(bank)                       # [N,f] normalized real latents
            sg = B[torch.norm(B - sg, dim=1).argmin()]
        return sg

    env = create_env(cfg.data.env_name, config=env_config,
                     rng=np.random.default_rng(seed), n_allowed_steps=n_allowed, n_steps=n_allowed,
                     max_step_norm=1.5)
    norm = env.normalizer
    xy_head = MLPXYHead(input_shape=f, normalizer=norm).to(device)
    if "xy_head_state_dict" in info:
        xy_head.load_state_dict(info["xy_head_state_dict"])
    xy_head.eval()

    def obs_tensor(o):
        return norm.normalize_state(o.to(dtype=torch.float32, device=device)).unsqueeze(0).unsqueeze(2)
    off = (cell_size - 1) / 2.0
    def pred_cell(z):
        z5 = z.float().reshape(z.shape[0], f, 1, 1, 1) if z.dim() == 2 else z.float()
        xy = norm.unnormalize_location(xy_head(z5).permute(0, 2, 1)[:, 0])[0]
        return (int(round((float(xy[0]) - off) / cell_size)), int(round((float(xy[1]) - off) / cell_size)))

    successes, spls = [], []; OPP = {0: 1, 1: 0, 2: 3, 3: 2}
    for ep in range(num_ep):
        obs, info_e = env.reset()
        obs, _, _, _, info_e = env.step(np.zeros(env.action_space.shape[0]))
        zg = jepa.encode(obs_tensor(info_e["target_obs"])).reshape(1, f)
        grid = env.maze_grid.detach().cpu().numpy().astype(np.uint8)
        solved = solve_a_star(grid, tuple(int(c) for c in env.agent_cell), tuple(int(c) for c in env.goal_cell))
        astar_len = (len(solved[0]) - 1) if solved else 100
        max_steps = min(int(budget_factor * astar_len + budget_margin), n_allowed)
        n_moves = 0; success = False; blocked = {}; visit = {}; last_rev = -1; bank = []
        for step in range(max_steps):
            ot = obs_tensor(obs); zt = jepa.encode(ot).reshape(1, f)
            bank.append(((zt - mu) / sd)[0])                          # A*-free on-manifold bank
            sg = make_subgoal(zt, zg, bank)
            cell = tuple(int(c) for c in env.agent_cell); visit[cell] = visit.get(cell, 0) + 1
            dist = []
            for dd in range(4):
                zf = fine_kstep_target(jepa, ot, torch.tensor([dd], device=device), lookahead, cell_size)
                d = float(torch.norm(normf(zf.reshape(1, f))[0] - sg).item())
                if revisit_pen > 0:
                    d += revisit_pen * visit.get(pred_cell(zf), 0)
                dist.append(d)
            order = sorted(range(4), key=lambda dd: dist[dd])
            cand = [d for d in order if d not in blocked.get(cell, set()) and d != last_rev]
            cand += [d for d in order if d not in cand]
            moved = done = False
            for d in cand:
                prev = env.agent_cell.copy()
                obs, _, done, trunc, info_e = env.step((CARDINALS[d] * cell_size).cpu().numpy())
                if not np.array_equal(env.agent_cell, prev):
                    moved = True; last_rev = OPP[d]; n_moves += 1; break
                blocked.setdefault(cell, set()).add(d)
                if done or trunc:
                    break
            if done:
                success = True; break
            if not moved:
                break
        successes.append(float(success))
        spls.append((astar_len / max(n_moves, astar_len)) if success else 0.0)
        print(f"[{mode}] ep {ep}: {'SUCCESS' if success else 'fail'}", flush=True)
    sr, spl = float(np.mean(successes)), float(np.mean(spls))
    json.dump({"method": mode, "success_rate": sr, "spl": spl, "num_episodes": num_ep,
               "M": M, "w": w, "seed": seed, "astar_free": True},
              open(os.path.join(rdir, f"v2_{mode}.json"), "w"), indent=2)
    print(f"[{mode}] A*-FREE success={sr*100:.2f}%  SPL={spl:.3f}  over {num_ep} mazes  (seed {seed})", flush=True)


if __name__ == "__main__":
    main()
