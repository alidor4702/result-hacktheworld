# Hack The World(s) — What We Did — a hierarchical, multi-timescale world model

A complete account of the work + pointers to every result. Team: aeldor (+ dfernande, edrouilhe, zraounak).

---

## 0. The complete system, EXACTLY how it works (read this first, to explain on stage)
This is the full pipeline the organizers shipped (the EB-JEPA maze world model), with **our two additions (★)**
woven in where they plug.

**0.1 — The world & the data.** A maze is generated (random walls), A* solves the shortest path, and a dot is
rolled along a path. Each timestep gives a **(picture, action, true-position)**: the picture is a small top-down
image of maze+dot (the only thing the model sees); the action is 2 numbers (dx,dy); the true position (x,y) is
used ONLY for scoring/plotting, never fed in. A training example is a whole **trajectory** (a sequence over T steps).

**0.2 — The encoder (perception): picture → 512-number "summary".** A conv net compresses each picture into a
**512-number vector** (the "latent"/"summary") — keeps dot+walls, drops pixel noise. Write `z = f(picture)`. The
space of these vectors is the "latent space."

**0.3 — The predictor (imagination): (summary, action) → next summary.** A small recurrent net takes the current
summary + the action and predicts the **next summary**: `ẑ_{t+1} = g(z_t, a_t)`. The "physics in the head," one step.

**0.4 — How the world model is trained (and why it can't cheat).** Encode all frames → summaries; predict each
next summary from (summary, action); loss = **distance between predicted and real next summary** (MSE in latent
space — never pixels). To stop the encoder collapsing to a constant, add anti-collapse rules: variance + covariance
(use all dimensions, no redundancy), temporal smoothness, and **inverse-dynamics** (must recover the action from two
consecutive summaries → forces the latent to encode the controllable dot, not just the background). Output: a good
**encoder + predictor** = the **fine world model** (our `maze_value` checkpoint).

**0.5 — Reading latents back out (probes, eval-only).** Small heads trained on FROZEN summaries: latent→(x,y),
latent→value, latent→picture. Just measuring instruments; they don't change learning.

**0.6 — Planning, flat version (MPPI/CEM).** To reach a goal: encode the goal picture → goal summary; a sampling
planner imagines many action sequences with the predictor, scores each by "did the imagined summary land near the
goal summary," executes the best. On a big maze this **fails (~0%)** — the search horizon is too long.

**0.7 — The hierarchy (their shipped fix): A* subgoals + lookahead.** Two levels:
- HIGH (`SubgoalPredictor`): (current summary, goal x/y) → **next waypoint (x,y)** ~4 cells ahead, trained by
  **copying A\*** (supervised). LOW (no training): frozen world model + a hand-coded rule — imagine the 4 directions
  K steps, pick the one whose endpoint (decoded to x/y) lands closest to the waypoint; step once; repeat.
  Their numbers: flat **0% → +hierarchy 31% → +K-step lookahead 66%**.

**0.8 — ★ OUR additions : a coarse high level in pure latent space.** We replace their A*/coordinate high
level with one in the model's own latent language — **no A\*, no coordinates** (so it generalizes to any data):
- ★ **Coarse predictor** (`main_coarse.py`): (current summary, goal **summary**) → the **summary K steps ahead**
  (a target *latent*), trained **self-supervised** on the real future latent. Low level reaches it the same way but
  compares **summaries** instead of decoding to x/y.
- ★ **Flow-matching generator** (`main_flow.py`): instead of regressing one target (which **averages** many possible
  futures into an invalid "in-between/wall" state), it learns a velocity field that **samples** a valid future
  summary — fixing the multimodal-averaging collapse.

**0.9 — How it all runs at test time (with our additions).** encode current picture → `z_t`; encode goal → `z_goal`;
HIGH level (★ coarse predictor or flow generator) → a **subgoal summary** ~K steps out; LOW level (frozen world
model + lookahead) picks one move toward it; execute; repeat until the dot reaches the goal or the budget runs out.
Output = the **path the dot took**; score **success rate + SPL** on held-out mazes vs the flat baseline.

---

## 1. The idea in one paragraph
A flat one-step world-model planner can't cross a big maze (search horizon too long → ~0% success).
We add a **two-speed** controller on top of a **frozen** maze world model: a **high level** proposes a
**subgoal**, a **low level** (the frozen world model + a K-step lookahead) walks to it, repeat. Unlike the
example shipped in the repo — whose high level outputs **(x,y) coordinates** and is **trained on A\*** — ours
works **purely in latent space** with **no A\*** and **no coordinates**. We built and trained **two** versions of
the high level and compared them:
- **Coarse predictor** — goal-conditioned MLP that regresses the latent K steps ahead (MSE). Baseline.
- **Flow-matching generator** — *samples* a valid future latent instead of averaging. The innovation.

**Scientific point:** predicting one latent K steps ahead is ill-posed — the future is multimodal, so MSE
predicts the **average** of all futures = an invalid "in-between" state (a dot smeared into a wall). Flow
matching is the standard cure: **sample, don't average.**

## 2. The system (the parts)
① maze generator (DFS maze + A\* solve + dot rollout) → ② **Encoder** (maze picture → 512-number latent) →
③ action encoder → ④ **Predictor** (GRU: (latent, action) → next latent) → ⑤ anti-collapse regularizer
(var/cov/sim/IDM, train-only) → ⑥ prediction loss (latent MSE) → ⑦ probes/decoders (latent→xy, value,
image — eval only) → ⑧ planner (MPPI/CEM) → ⑨ **our hierarchy add-on**.
The **fine world model** = ②+④ (trained first). The **low level** = frozen ②+④ + a hand-coded
4-direction K-step lookahead (no training). The **high level** = the only new trained net (our contribution).

## 3. What we implemented
All in `examples/ac_video_jepa/maze/` on the repo (Dalia), built on the frozen `maze_value` checkpoint:

| file | what it does |
|---|---|
| `main_coarse.py` | trains the **goal-conditioned coarse latent predictor** `(z_t, z_goal) → z_{t+K}` (MSE), frozen WM |
| `main_flow.py` | trains the **conditional flow-matching subgoal generator** — a velocity field carrying noise → a *sampled* valid future latent; includes an ODE sampler + diversity diagnostic |
| `eval_compare.py` | loads both heads, generates subgoals, and makes the **flow-vs-MSE comparison figures** (PCA scatter, off-manifold histogram, diversity bar) + metrics json |

Flow matching, concretely (rectified flow): for a real future `z1=z_{t+K}` and noise `z0~N(0,I)`, at random
time τ sit on the line `z_τ=(1-τ)z0+τz1`; the correct velocity is `u=z1-z0`; train `v(z_τ,τ,z_t,z_goal)` to
match `u` (MSE). To generate, start from noise and integrate the ODE `z += v·dτ` for 20 steps → a sampled subgoal.

## 4. Results (with figures + every number, good and bad)

### 4.0 Results dashboard (everything that ran)
| component | status | key result | artifact |
|---|---|---|---|
| Env build + pytest | ✅ | tests pass | — |
| Fine world model `maze_value` | ✅ trained | 6 epochs + value head | `results/maze_value/` (7 ckpts) |
| **Coarse latent predictor** | ✅ works | latent MSE **0.051 → 0.030** | `coarse.pth.tar`, `figures/coarse_training.png` |
| Flow generator (1st run) | ❌ diverged | sampling exploded (~1e12) | `figures/compare_*_run1.png` |
| **Flow generator (normalized)** | ✅ works | trains; samples valid futures | `flow.pth.tar`, `figures/flow_training.png` |
| **Flow vs MSE comparison** | ✅ | diversity **0.47 vs 0**; on-manifold **9.74 < 11.0** | `figures/compare_*.png`, `compare_metrics.json` |
| Flow diagnostic | ✅ | diversity 0.44, sample-MSE 0.42, single 0.62 | `results/flow/flow_diag.pth.tar` |
| **Navigation (closed loop, A\*-free)** | ✅ works | 32-maze head-to-head; **flow 31.25%** > coarse 12.5% > flat 0% (vs A\*-supervised 46.9%) | `results/cmp_*/`, `figures/nav_success.png`, `figures/gifs/*.gif` |
| image / video / two_rooms baselines | ⚠️ buggy | wandb / OOM / CLI crashes (not core to the hierarchical-model work) | logs in `results/` |

### 4.1 Fine world model (`maze_value`) — TRAINED ✅
6 epochs, value head, 7 checkpoints in `results/maze_value/`. The frozen base everything builds on.

### 4.2 Coarse latent predictor — TRAINED, WORKS ✅
Hit a 20-min wall at epoch 6, but the curve is clean and monotonic:
| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| latent MSE | 0.0506 | 0.0399 | 0.0363 | 0.0341 | 0.0324 | 0.0310 | 0.0299 |

![coarse training](figures/coarse_training.png)

Checkpoint: `results/coarse_smoke/coarse.pth.tar`.

### 4.3 Flow-matching generator — trains, but 1st run's SAMPLING DIVERGED ⚠️ (honest)
The training loss went down fine:
| epoch | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| flow loss | 0.867 | 0.648 | 0.565 | 0.523 | 0.497 | 0.476 |

![flow training](figures/flow_training.png)

**But the SAMPLING exploded** — the 1st-run diagnostic and comparison numbers are garbage (kept here honestly):
- `sample_diversity = 5.66e4`, `mean-sample MSE to true = 7.49e10`, `single-sample MSE = 363`
- compare metrics (1st run): `mse_acc_to_true = 0.028` ✅, `mse_onmanifold = 3.16` ✅, `mse_diversity = 0`;
  `flow_acc_to_true = 6.0e27` ❌, `flow_onmanifold = 4.55e13` ❌, `flow_diversity = 1.03e12` ❌
- the diverged figures (flow points are off-scale — shown for honesty):

![compare PCA (diverged run)](figures/compare_pca_run1.png)
![compare manifold (diverged run)](figures/compare_manifold_run1.png)
![compare diversity (diverged run)](figures/compare_diversity_run1.png)

**Cause:** the encoder's latents are not unit-scale, so the velocity field is large and the Euler ODE
**overshoots → explodes**.

**Fix — DONE ✅:** standardize the latents before flow matching. After the fix the sampling is stable and the
comparison is clean and supports our thesis:

| metric | MSE (averages) | flow (samples) |
|---|---|---|
| diversity (std across samples) | 0.00 | **0.47** |
| distance to nearest real state (lower = more valid) | 11.0 | **9.74** |
| distance to the single recorded future | **0.33** | 0.62 |

**Reading:** flow generates **diverse** subgoals (0.47 vs 0) that are **more on-manifold** (9.74 < 11.0 = closer
to real valid states). MSE is closer to the *one recorded* future only because it predicts the **average** —
exactly the collapse we critique. Fixed figures (these are the ones to present):

![compare PCA — fixed](figures/compare_pca.png)
![compare diversity — fixed](figures/compare_diversity.png)
![compare manifold — fixed](figures/compare_manifold.png)

### 4.4 Navigation task — WORKS ✅ (closed loop, A\*-free)
The hierarchy actually **navigates mazes**: the agent reaches the goal with **no A\* in the decision loop**
(re-plan every step; budget = 4.0·A\* + 10; flat/random planner = **0%**).
- Per-episode **GIFs** (`figures/gifs/*_succ.gif`, `*_fail.gif`) + **PDF storyboards** (`figures/ep*_unroll.pdf`).
- **Authoritative success rates are the 32-maze head-to-head in §4.4b** (an earlier 16-maze single-method check
  read higher at 62.5% but was small-sample; we report the larger, head-to-head run instead).

Getting here needed **four** patches to the shipped scripts (they weren't written for our GPU-stream config):
`warm_up()` missing → loader None; `device` not passed to `init_data`; `main_subgoal` not casting input `.float()`;
and the position labels `loc` also bf16 → loss backward crash. All fixed.

### 4.4b Navigation head-to-head — OUR latent methods vs theirs ✅ (`eval_ours.py`)
We plugged **our** latent high level into the same closed loop (`eval_ours.py`: head outputs a target *latent*,
the reacher scores moves by latent distance — **no A\* in the loop, no coordinates**). On **32 held-out mazes**
(reliable; an earlier 8-maze run was too noisy):

![navigation success](figures/nav_success.png)

| method | success (32 mazes) | SPL | A* dependence |
|---|---|---|---|
| flat / random | 0% | 0.00 | — |
| our **coarse** (averaging) | 12.5% | 0.10 | no supervision |
| **our flow** (sampling) | **31.25%** | 0.20 | no supervision |
| their subgoal | 46.9% | 0.38 | **A\*-supervised** |

**Findings:**
1. **Flow matching is our best method** — **31.25% A\*-free**, **more than double** the coarse (averaging)
   baseline (12.5%), and within ~16 pts of the **A\*-supervised** subgoal (46.9%) *with no A\* teacher*.
2. It **agrees with the latent metrics** (§4.3): flow's subgoals were more on-manifold/valid, and that carries
   into **better navigation**. The generative (sampling) fix helps both the metric **and** the task.
3. Earlier 8-maze runs (coarse 37.5% / flow 0%) were small-sample noise; the 32-maze numbers are the real ones.

Artifacts: `results/cmp_{coarse,flow,theirs}/` (GIFs + JSONs); `figures/nav_success.png`, `figures/gifs/flow_ep0_succ.gif`.

### 4.5 Baselines (context)
Env build + pytest pass ✅. `image_jepa`/`video_jepa`/`two_rooms` attempted; several had config bugs (§6),
not core to the hierarchical-model work.

## 5. What is honestly NOT done yet
The closed-loop navigation task **is** done (§4.4 / §4.4b): flow **31.25%** A\*-free, 2× coarse, near the
A\*-supervised baseline, and it **agrees** with the latent metrics (§4.3). What remains:
- **Tighten the statistics:** results are 32 mazes and the world model was only briefly trained (6 epochs).
  Train it longer and scale to hundreds of mazes to firm up the absolute %.
- **Maze-image overlays** of the proposed subgoals (decode subgoal → position → draw on the real maze) for a
  more intuitive figure than the PCA scatter.
- **Less A\* in the *data*:** A\* still generated the training trajectories and sets the eval step budget. We are
  A\*-free at decision time and use no A\* labels for our head, but "literally zero A\*" would mean replacing the
  A\*-generated rollouts too — a clear next step.

## 6. Infrastructure & how to reproduce (the gotchas that cost us runs)
- **Cluster:** Dalia (IDRIS B200). Connect `ssh dalia` (alias; HostName `dalia.idris.fr` on OpenGate wifi, else
  via a teammate's ngrok relay). Login `aeldor`. Repo `/lustre/work/vivatech-hacktheworld/aeldor/eb_jepa`,
  branch `experiments/baselines-viz`.
- **Submit:** `cd $WORK/eb_jepa && sbatch --reservation=Vivatech hackruns/<x>.sbatch` (ALWAYS the reservation).
- **Team GPU cap = 3**, shared with teammates → jobs pend `AssocGrpGRES` when full. Big time sink today.
- **Data-loader gotchas:** (1) call `data_pipeline.warm_up()` before iterating the loader (else it yields None);
  (2) cast input `.float()` before `jepa.encode` (stream is bf16, encoder fp32); (3) loader yields
  `(states, actions, locations, wall_x, door_y)`, states `[B,C,T,H,W]`; (4) latent dim `f=512`.
- **wandb bug** (library examples): `WANDB_DISABLED=true` makes it skip init but the loop still logs → crash.
  Use `WANDB_MODE=offline` or truly set `logging.log_wandb=false`. Our scripts don't use wandb.
- **CLI overrides** for fire-based examples need leading `--` (e.g. `--optim.epochs=60`).

## 7. The story for the slides (Data → Architecture → Training → Inference → Evaluation)
- **Data:** maze trajectories → 512-dim latents (frozen encoder).
- **Architecture:** frozen fine world model + our goal-conditioned coarse high level (MLP **and** flow-matching).
- **Training:** self-supervised — predict the *real* future latent K steps ahead (no A\*, no coordinates).
  Flow matching trains a velocity field; coarse trains an MSE regressor.
- **Inference:** two-level plan — high level proposes a subgoal latent, low level reaches it with the frozen WM.
- **Evaluation:** flow generates **diverse, on-manifold** subgoals vs MSE's single averaged point
  (`compare_*.png`); the failure being fixed is multimodal-averaging collapse. (Navigation success = next step.)

## 8. File index
- Code (Dalia, in repo): `examples/ac_video_jepa/maze/{main_coarse,main_flow,eval_compare}.py`
- Job scripts: `hackruns/{coarse_smoke,htw_flow,htw_compare}.sbatch`
- Checkpoints: `results/maze_value/latest.pth.tar`, `results/coarse_smoke/coarse.pth.tar`, `results/flow/flow.pth.tar`
- Figures: `results/compare/compare_*.png` (Dalia), `figures/coarse_training.png` (local Mac)
- Local mirror & orchestration: `~/Desktop/Hacks/Hackathon8/` (`htw_*.sh`, `htw_*.sbatch`, `eb_jepa/` read-only copy)
- Handoff for continuation: `SUMMARY.md`
