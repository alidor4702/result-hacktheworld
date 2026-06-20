# Experiment log — hierarchical latent world model (what we tried)

A running record of every experiment run on the maze hierarchical world model, including the
**negative results** (they're part of the story). All navigation is **A\*-free** (A\* only sets the
per-episode step budget `4×A*+10`, never a decision). The low level is the **frozen** fine world
model + a `K=4`-step lookahead reacher that scores the 4 cardinals by latent distance to a subgoal.
Two trained high-level variants: **coarse** (MSE regressor of `z_{t+K}`) and **flow** (conditional
flow-matching generator that *samples* a subgoal). Baseline **provided** = the provided, A\*-supervised
`SubgoalPredictor` outputting `(x,y)`.

## Evaluation protocol
- Metric: **success rate** + **SPL**, A\*-free, budget `4×A*+10`, lookahead `K=4`, revisit penalty `0.05`.
- **Paired**: all methods use the **same maze sequence** (env RNG seeded `1234`) so the comparison is
  like-for-like; the reacher, budget and mazes are identical across methods.
- Flow sampler: Euler ODE, `20` steps (default) / `50` steps (hold variant). Latents standardized.

## Audit (we checked the eval for hidden flaws)
- **No A\* leakage** — A\* only sets the budget, never an action.
- **Fair** — same reacher, same budget, same paired mazes for every method.
- **Contribution is active** — flow and coarse share an *identical* reacher, so any gap between them
  is the subgoal generator's doing (internal control).
- **Random floor = 0%** — validates the task is non-trivial and that the subgoal (not luck, not the
  reacher alone) drives the 15–19%.

## What we tried

| # | Experiment | Key config | Result (success / SPL) | Verdict |
|---|---|---|---|---|
| 0 | First nav pass | 8 mazes, unpaired | flow 0% · coarse 37.5% | **noise** (too few mazes) |
| 1 | Robust-ish pass | 32 mazes, unpaired | provided 46.9/0.38 · flow 31.3/0.20 · coarse 12.5/0.10 | not comparable (different mazes per method) |
| 2 | **Paired eval** | **100 mazes, seed 1234** | random **0/0** · flow **15.0/0.111** · coarse **19.0/0.169** · provided **37.0/0.324** | **the rigorous numbers** |
| 3 | **Track A — hold subgoal** | flow, hold subgoal 4 steps + 50 ODE steps, paired 100 | flow **16.0/0.114** | **no gain** vs 15% → resampling jitter was *not* the bottleneck |
| 4 | **Track B — CFG fine-tune** | flow + condition-dropout `p=0.1` + EMA `0.999`, 24 ep; guided sampling `w=2.0` + hold 4, paired 100 | flow **10.0/0.078** | **worse** than 15% (guidance over-steers off-manifold) |

### Latent-space diagnostics (1500 pts) — quality of the subgoal *independent of navigation*
| Metric | coarse (MSE) | flow | better |
|---|---|---|---|
| subgoal diversity (std across samples) | 0.00 | **0.47** | higher |
| distance to nearest real state (on-manifold) | 11.0 | **9.74** | lower |
| distance to the single recorded future | **0.33** | 0.62 | lower |

Flow's subgoals are **diverse and more on-manifold** — exactly as the theory predicts — but that
advantage **does not convert into a navigation win**.

## Methods / config detail
- **World model (frozen):** ImpalaEncoder + GRU predictor + value head, latent dim **512**, trained
  with the VC-IDM-Sim regularizer (variance/covariance/inverse-dynamics → anti-collapse). We only
  train the small high-level head; the WM is untouched.
- **Flow (`FlowVelocity`):** MLP `[3·512+1] → 1024 → 1024 → 1024 → 512`, SiLU; AdamW lr `1e-3`,
  wd `1e-5`, batch `96`, `K=4`. Conditional flow-matching: `z_τ=(1-τ)z_0+τz_1`, target `z_1-z_0`,
  `z_1=z_{t+K}`. Latents standardized (μ/σ) — without this the sampler diverges.
- **Coarse (`CoarsePredictor`):** goal-conditioned MLP, MSE to `z_{t+K}`.
- **CFG (Track B):** during training, drop the goal condition with `p=0.1` (→ zero); at sampling,
  `v = v_uncond + w·(v_cond − v_uncond)`, `w=2.0`. EMA of weights (`0.999`).
- **Seeds:** paired eval seed `1234`. Only **one** training/eval seed so far → no ±std yet (limit).

## Takeaways
1. **Positive:** random 0% → both self-supervised, A\*-free, coordinate-free heads reach **15–19%**,
   reaching about half the provided A\*-supervised baseline (15–19% vs 37%) with **zero supervision**.
2. **Honest negative:** flow ≈ coarse on navigation (15–16% vs 19%, not significant at N=100). The
   flow's latent-space edge does **not** translate into navigation success.
3. **Rigor:** the flow number swung 31%→15% across maze sets (high-variance stochastic policy +
   too-few / non-paired mazes) → motivated the paired N=100 eval + random floor.
4. **Negative we ruled out:** holding the subgoal fixed for K steps (Track A) gives no gain →
   resampling instability is not the cause.

## Subgoal placement (probe diagnostic, 6 mazes)
Decoding the proposed subgoal back to a maze cell (via the frozen xy-probe): **flow 18%** of its sampled subgoals land on a **free corridor**, **MSE 1/6** mazes — i.e. **both** methods mostly decode **into walls**, and flow is **no more "valid" than MSE**. This matches the navigation tie (flow ≈ coarse). *Caveat:* the decoded position is a **rough probe readout**, not the control signal — the reacher actually scores cardinals by **latent distance**, so a wall-decoded subgoal can still bias direction usefully. The earlier single-maze "flow corridor vs MSE wall" picture was **not representative** (cherry-picked); see `figures/subgoal_honest.png`.

## Open / honest limits
- `provided` paired-N=100 = **37.0%** (done); ours reach about half that with no A\*/coords.
- Track B (CFG, guided w=2) = **10%** — *worse* than 15%: guidance/sharpening hurts. With Track A (no gain) + the teammate's best-of-N (marginal, still ≤ coarse) and goal-guide (worse), every attempt to push flow converges on the same negative — its latent edge does not convert to navigation.
- Single seed only → no seed ±std error bands yet.

*Artifacts: per-method JSON + 8 GIFs + unroll PDFs in `results/paired_*`; latent figures in
`results/compare/`; bar chart `results/paired_summary.png` + side-by-side `results/wow_sidebyside.*`
(generated by `hackruns/finalize_paired.py`).*
