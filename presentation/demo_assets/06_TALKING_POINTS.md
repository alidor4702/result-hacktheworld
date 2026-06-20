# Talking points — for Ali and jury Q&A

Quick briefing on the hierarchical latent world model results. Read this before talking to the jury.

## What we built (one breath)

Hierarchical world model on a maze. Frozen **JEPA** = low level. A trained **high level** proposes a
**subgoal latent** — **no A\*, no coordinates**. A frozen **K-step lookahead reacher** (K=4) then picks
the cardinal direction whose endpoint latent is closest to that subgoal. Two high-level variants:
**flow** (flow-matching, *samples* a subgoal) and **coarse** (MSE, *averages* the future latent).
Baseline **provided** = the provided A\*-supervised `SubgoalPredictor` that outputs (x,y).

## What we ran and why

- Paired evaluation: the **SAME 100 mazes** (fixed seed) for **every** method, A\*-free decisions,
  budget `4×A*+10`, K=4.
- Added a **random-walk floor** to prove the task is non-trivial and that the subgoal — not the
  reacher or luck — drives the score.
- flow vs coarse share an **identical reacher**, so any difference is purely the subgoal generator.

## The honest result, in 3 lines

1. Random walk **0%** → both latent heads **15–19%** with no A\* and no coordinates — about half the provided supervised baseline (15–19% vs 37%), zero supervision.
2. **coarse 19% vs flow 15%** — basically a tie at N=100 (not significant). Flow's latent-space edge
   does **not** translate into a navigation win.
3. **provided 37%** (paired N=100, final) — the A\*-supervised upper bound; ours reach about half of it with zero supervision.

## Headline numbers (paired, N=100)

- random walk: **0.0%** success, SPL 0.0
- flow (ours): **15.0%** success, SPL 0.111
- coarse (ours): **19.0%** success, SPL 0.169
- provided (A\*-supervised): **37.0%** (paired N=100, final), SPL 0.324

Latent diagnostics (1500 pts): diversity MSE **0.00** vs flow **0.47**; on-manifold distance (lower
better) MSE **11.0** vs flow **9.74**; distance to the single recorded future MSE **0.33** vs flow
**0.62**.

## What changed vs the earlier numbers

- Earlier numbers were **noisy and non-paired**: 8 mazes gave flow **0%** / coarse **37.5%**; 32
  *unpaired* mazes gave provided **46.9%** / flow **31.3%** / coarse **12.5%**.
- The flow number swung **31% → 15%** between maze sets. Cause: the stochastic flow policy is
  **high-variance** and the early runs were **too few and non-paired**.
- Fix: we moved to the **paired N=100** eval with a **random floor**. Those are the numbers to trust;
  the earlier ones only belong in the variance story.

## Audit verdict (we tried to break our own eval)

- **No A\* leakage** — A\* only sets the per-episode **budget**, never a routing decision.
- **Fair** — same reacher, same budget, same paired mazes for all methods.
- **Contribution is active** — flow and coarse share the reacher, so differences come from the subgoal.
  (This is the internal control a neighbouring project lacked.)
- **Random floor = 0%** — confirms the subgoal drives the 15–19%, not luck.

## Anticipated tough questions + crisp answers

- **"How many mazes?"** → 100, fixed seed.
- **"The same mazes for every method?"** → Yes — paired, identical 100 mazes per method.
- **"Does it beat chance?"** → Yes. Random walk is 0%; we are 15–19%.
- **"Does flow beat MSE?"** → No, not on navigation (15 vs 19, a tie at N=100). Flow wins **only** in
  latent-space metrics (diversity, on-manifold). We are upfront about this.
- **"How big is the gap to A\*-supervision?"** → provided is **37%** on the same paired 100; ours (15–19%) reach about half of it with no A\* and no coordinates.
- **"Why trust these over the old 31% flow number?"** → Old runs were few and non-paired; the flow
  policy is high-variance. The paired N=100 + random floor is the rigorous version, and the swing
  itself is part of our rigor story.
- **"Is A\* leaking into your decisions?"** → No. A\* sets only the step budget. Every routing choice
  is made from latents via the reacher.

## What we are trying next

- Hold the subgoal **fixed for K steps** — *tried, no gain* (16% vs 15%) → resampling jitter is not the bottleneck.
- A **classifier-free-guidance** fine-tune (guided w=2): **10%** — *worse* than 15%; guidance over-steers subgoals off-manifold.
- Across 5 attempts (CFG, guided sampling, hold-K, best-of-N, goal-guide), flow never beats coarse → a robust, honest negative.
- If neither helps: a **stronger low-level planner** (CEM/MPPI vs the 4-cardinal lookahead) and **closer subgoals** (smaller K). The reacher is shared by all methods and likely caps the absolute success.
