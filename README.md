# A Two-Speed World Model for Maze Navigation
**Team hacktheworld · Hack The World(s) 2026 · built on EB-JEPA**

A world model has one job: imagine the future so you can plan toward a goal. The trouble is that the
future *forks* — from where you stand you might go left or right — and if you train a model to predict
"the" next state with an ordinary regression loss, the best it can do is predict the **average** of
those futures. In a maze, the average of *go-left* and *go-right* is the **wall in between**. That
state isn't real, and you can't plan a path through it.

Our whole project is one move: **stop averaging, start sampling.** We bolt a small "manager" onto a
frozen JEPA world model and have it *generate* the next waypoint with **flow matching** instead of
regressing it — all in the model's 512-number latent space, with **no A\*, no map, and no
coordinates**.

---

## The task

A 64×64 picture of a maze. A dot (the agent) has to reach a goal. No coordinates, no map — just pixels
and a goal image. We score success rate and SPL (path efficiency) on **held-out** mazes.

<p align="center"><img src="presentation/figures/maze_task.png" width="320"></p>

A naïve planner that searches one long action sequence fails almost completely here: the horizon is
too long and small prediction errors snowball. The standard answer is a **hierarchy** — so we built one.

## Two speeds

Think of a road trip. You plan *city → city* first, then drive *street by street*. Our **high level
(the manager)** proposes a subgoal roughly four steps ahead, toward the goal. Our **low level (the
worker)** is the frozen world model itself: it imagines the four possible moves and takes the one that
lands closest to that subgoal. Short fine-grained hops mean errors stop compounding the way one giant
search does. The manager is the *only* thing we train; the world model stays frozen.

## The idea that does the work: sample, don't average

This is the heart of it. Predicting one latent four steps ahead is **ill-posed** because many futures
are valid. Regression (MSE) is mathematically forced to answer with their *mean* — the invalid
in-between "wall" state. **Flow matching** sidesteps this: it learns a velocity field that *transports
random noise onto a real future*, so every prediction is a genuine, reachable state. Different noise
gives a different valid future, so it can represent "left **or** right" instead of mushing them
together.

<p align="center"><img src="presentation/figures/flow_theory.png" width="720"></p>

*Left: noise (τ=0) is carried into the data distribution (τ=1) along straight paths. Right: the learned
velocity field; following it transports noise samples onto the data. In our system the "data" is the
set of valid subgoal latents.*

We train two managers and compare them head-to-head, sharing the exact same low-level controller so any
difference is purely the subgoal generator:
- **coarse** — a goal-conditioned MLP that *regresses* the future latent (the averaging baseline).
- **flow** — a conditional flow-matching generator that *samples* it (our contribution).

Both train cleanly (world model frozen, label = the real latent K steps later, no A\*, no coordinates):

<p align="center">
<img src="presentation/figures/coarse_training.png" width="330">
<img src="presentation/figures/flow_training.png" width="330">
</p>

---

## What we found

Same 100 held-out mazes for every method (fixed seed), **no A\* in the decision loop**, a random
walker as a floor.

<p align="center"><img src="presentation/figures/paired_summary.png" width="560"></p>

| high level | what it is | success | SPL |
|---|---|---|---|
| random walk | floor | 0% | 0.00 |
| **flow** (ours) | samples a subgoal latent | 15.0% | 0.111 |
| **coarse** (ours) | regresses the subgoal latent (MSE) | 19.0% | 0.169 |
| shipped baseline | (x,y) waypoint, **A\*-supervised** | 37.0% | 0.324 |

Both of our heads learn with **zero supervision, no coordinates, and no A\* teacher**, and they reach
about **half** of a baseline that *is* handed A\*. That's the headline win.

### The honest part (it's the more interesting result)

On navigation, **flow does not beat the regression baseline** — 15 vs 19 is a tie at this sample size.
But flow clearly produces *better subgoals in latent space*: more diverse, and closer to real reachable
states.

| metric | coarse (MSE) | flow |
|---|---|---|
| diversity of proposals (same state) | 0.00 | **0.47** |
| distance to nearest real state ↓ | 11.0 | **9.74** |

You can **see** this once you decode the subgoals back onto the maze. The shipped position probe turned
out to be broken (it collapses everything to the maze centre — we caught that and proved it), so we
built an honest decoder: render the agent at every free cell, encode it, and snap each subgoal to its
nearest real state. Validated by construction — it places the current state exactly on the agent and
the goal latent exactly on the goal:

<p align="center"><img src="presentation/figures/maze_subgoal_nn.png" width="760"></p>

*Left (flow): ~20 distinct, on-corridor subgoals. Right (coarse): a single averaged point.* The
diversity is real — it just doesn't (yet) convert into a higher success rate.

### The demo

One A\*-free episode. Blue dot = agent, green star = goal. Each frame, the **purple cloud** is the
spread of next-waypoints flow proposes; the **orange X** is the single one the regression head proposes.
Watch flow stay diverse while the baseline commits to one point.

<p align="center"><img src="presentation/figures/nn_roll.gif" width="420"></p>

*(It's a "look how differently they think" clip, not a victory lap — the agent often doesn't reach the
goal, which is exactly the 15–19% story.)*

### We tried hard to make flow win

Five separate attempts to convert flow's latent-space edge into a navigation win: best-of-N sampling,
classifier-free guidance, goal-guided sampling, holding the subgoal fixed for K steps, and snapping to
the data manifold. Best-of-N helped a little; the rest didn't, and a couple actively hurt. The ceiling
turned out to be the **crude low-level controller**, not the subgoal generator — a clean, controlled
negative rather than a hand-wave.

---

## Run it

Built on `HackTheWorlds/eb_jepa` with its frozen `maze_value` world model as the low level. Drop
`code/*.py` into `examples/ac_video_jepa/maze/`, then:

```bash
# train the two managers (world model frozen; label = the real latent K steps later)
python -m examples.ac_video_jepa.maze.main_coarse results/maze_value/latest.pth.tar results/coarse 4 8
python -m examples.ac_video_jepa.maze.main_flow   results/maze_value/latest.pth.tar results/flow   4 8

# paired, A*-free navigation eval (same mazes per method) + inference-time fixes
python -m examples.ac_video_jepa.maze.eval_ours_v2 \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar \
    flow_bestN results/fixes 100 4 16 0.5 1234

# the honest maze visualization (nearest-neighbor decoder)
python -m examples.ac_video_jepa.maze.viz_maze_nn \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar results/viz_nn 6 40
```

Single GPU. The flow latents are standardized inside the code — without that the ODE sampler blows up,
which was the first bug we hit and fixed.

## A note on A\*, because we were strict about it

No A\* makes any decision at run time, and our managers never see an A\* label. But the training mazes
were originally solved with A\* to generate the trajectories, and A\* sets the per-episode step budget.
So it's honestly *far less* A\*, not literally zero — and we say so.

## What's in here

```
presentation/   the talk: main.tex (Beamer deck), SCRIPT.md (speaker notes + Q&A), figures/
code/           the two managers, the evals, the faithful visualizer
results/        run outputs — per-method JSONs, comparison metrics, navigation GIFs
```
