# Hack The World(s) 2026 — Team **hacktheworld** — Track 8

**A Two-Speed (hierarchical / multi-timescale) JEPA World Model for maze navigation,
with the high level in pure latent space — no A\*, no coordinates.**

Track 8 asks for a *coarse predictor on top of the fine per-step predictor, planning with
the coarse level to cut the search horizon* — an "Ambitious" track with **no shipped example**.
We build it, and go one step further: a **flow-matching generative subgoal head**.

---

## TL;DR result (paired evaluation, N=100 held-out mazes, A\*-free decisions)

| method | success | SPL |
|---|---|---|
| random walk (floor) | 0% | 0.00 |
| our **flow** (sampled latent subgoal) | 15.0% | 0.111 |
| our **coarse** (MSE latent subgoal) | 19.0% | 0.169 |
| shipped subgoal (**A\*-supervised**) | 37.0% | 0.324 |

Both of our **self-supervised, A\*-free, coordinate-free** heads clear the 0% floor and reach
~half the A\*-*supervised* baseline. **Honest negative:** flow ≈ coarse on navigation
(15 vs 19, not significant) — flow's measurable **latent-space** advantage
(diversity 0.47 vs 0; on-manifold 9.74 vs 11.0) does *not* convert to a navigation win.
We show this with a paired eval + random floor + **five controlled ablations**.

**The idea in one line:** *predicting one latent K steps ahead averages multimodal futures into
an invalid "wall" state; flow matching **samples** a valid future instead.*

---

## Repo layout

```
presentation/        the talk
  main.tex             18-slide deck (Beamer; compiles on Overleaf)
  figures/             only the figures the deck uses (+ nn_roll.gif live demo)
  SCRIPT.md            per-slide speaking script + Q&A cheat-sheet
  main_v2_alt.tex      alternative deck variant (teammate)
  demo_assets/         curated demo figures/notes
code/                the code we wrote (drop into eb_jepa, see "How to run")
  main_coarse.py        CoarsePredictor: goal-conditioned MLP, regress z_{t+K} (baseline)
  main_flow.py          FlowVelocity: conditional flow-matching subgoal generator (ours)
  eval_ours.py          A*-free navigation eval with our latent high level
  eval_ours_v2.py       + inference fixes: best-of-N, goal-guided, on-manifold snap
  eval_compare.py       latent-space comparison (diversity / on-manifold)
  viz_maze_nn.py        faithful maze viz (nearest-neighbor decoder; the xy_head probe collapses)
  viz_maze_nn_gif.py    faithful rollout -> GIF + filmstrip
  viz_maze_subgoal.py   earlier probe-based viz (kept for reference)
  *.py (tools)          figure generators (flow_theory_fig, make_flow_viz, make_filmstrip)
results/             run outputs: per-method JSONs, comparison metrics, GIFs
figures/             figures referenced by the writeups
WHAT_WE_DID.md       full writeup (system explainer + every result, with figures)
EXPERIMENTS.md       experiment log incl. negative results + ablations
RESULTS_SUMMARY.md   concise results
TALKING_POINTS.md    jury Q&A prep
CLAUDE_ANALYSIS.md   an honest, critical self-assessment
```

## How to run (code artifact)

Built on the hackathon repo **`HackTheWorlds/eb_jepa`** (frozen `maze_value` world model as the
low level). Drop our `code/*.py` into `examples/ac_video_jepa/maze/`, then:

```bash
# 1) train the two high-level heads (frozen WM, self-supervised on z_{t+K})
python -m examples.ac_video_jepa.maze.main_coarse  results/maze_value/latest.pth.tar results/coarse 4 8
python -m examples.ac_video_jepa.maze.main_flow    results/maze_value/latest.pth.tar results/flow   4 8

# 2) paired, A*-free navigation eval (same mazes per method) + inference fixes
python -m examples.ac_video_jepa.maze.eval_ours_v2 \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar \
    flow_bestN results/fixes 100 4 16 0.5 1234

# 3) faithful flow-vs-MSE maze visualization (nearest-neighbor decoder)
python -m examples.ac_video_jepa.maze.viz_maze_nn \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar results/viz_nn 6 40
```

Run on Dalia with `sbatch --reservation=Vivatech` (single GPU; latents are standardized inside the
flow code, or the ODE sampler diverges).

## A\* honesty

A\*-free at decision time and no A\* labels for our heads — but the training *trajectories* were
A\*-generated and A\* sets the per-episode step budget. So **far less A\*, not literally zero.**

🤖 Built during Hack The World(s) 2026. Demo GIF: `presentation/figures/nn_roll.gif`.
