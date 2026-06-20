# A Two-Speed World Model for Maze Navigation
**Team hacktheworld · Hack The World(s) 2026 · built on EB-JEPA**

A world model is supposed to do one thing: imagine the future so you can plan toward a goal.
The catch is that the future usually *forks* — from where you stand you could go left or right —
and if you train a model to predict "the" next state with a plain regression loss, the best it can
do is predict the **average** of those futures. In a maze, the average of "go left" and "go right"
is the wall in between. That averaged state isn't real, and you can't plan through it.

Our fix is to stop averaging and start **sampling**. We give a frozen JEPA world model a small
"manager" on top that proposes the next waypoint, and we train that manager two ways: a baseline
that regresses the future (and collapses to the average), and a **flow-matching generator** that
*samples* one genuine future instead. Everything the manager does happens in the model's 512-number
latent space — **no A\*, no map, no coordinates** — so the same recipe isn't maze-specific.

## What we found

We evaluate on the same 100 held-out mazes for every method (fixed seed), with no A\* in the
decision loop, and a random walker as a floor.

| high level | what it is | success | SPL |
|---|---|---|---|
| random walk | floor | 0% | 0.00 |
| **flow** (ours) | samples a subgoal latent | 15.0% | 0.111 |
| **coarse** (ours) | regresses the subgoal latent (MSE) | 19.0% | 0.169 |
| shipped baseline | (x,y) waypoint, **A\*-supervised** | 37.0% | 0.324 |

Both of our heads learn with zero supervision, no coordinates, and no A\* teacher, and they reach
about half of a baseline that *is* handed A\*. That's the win.

And here's the honest part, because it's the more interesting result: **flow does not beat the
regression baseline at navigation** (15 vs 19 — a tie at this sample size). Flow clearly produces
*better subgoals in latent space* — more diverse, and closer to real reachable states — but that
advantage doesn't cash out into a higher success rate. We didn't hand-wave past that. We measured it
with a paired evaluation, a random floor, and **five separate attempts** to convert flow's edge into
a win (best-of-N sampling, classifier-free guidance, goal-guided sampling, fixing the subgoal for K
steps, snapping to the data manifold). Best-of-N helped a little; the rest didn't, and a couple hurt.
The ceiling turned out to be the crude low-level controller, not the subgoal generator.

## How to read the demo

`presentation/figures/nn_roll.gif` is one A\*-free episode. The blue dot is the agent, the green star
is the goal. Every frame, the purple cloud is the *spread of next-waypoints the flow head is
proposing*, and the orange X is the single waypoint the regression head proposes. You can watch flow
stay diverse while the baseline commits to one point. (To prove the picture is honest, the same
decoder places the current state exactly on the agent and the goal latent exactly on the goal.)

## Run it

Built on `HackTheWorlds/eb_jepa` with its frozen `maze_value` world model as the low level. Drop
`code/*.py` into `examples/ac_video_jepa/maze/` and:

```bash
# train the two managers (world model stays frozen; label = the real latent K steps later)
python -m examples.ac_video_jepa.maze.main_coarse results/maze_value/latest.pth.tar results/coarse 4 8
python -m examples.ac_video_jepa.maze.main_flow   results/maze_value/latest.pth.tar results/flow   4 8

# paired, A*-free navigation eval (same mazes per method) + the inference-time fixes
python -m examples.ac_video_jepa.maze.eval_ours_v2 \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar \
    flow_bestN results/fixes 100 4 16 0.5 1234

# the honest maze visualization (nearest-neighbor decoder, since the shipped probe collapses)
python -m examples.ac_video_jepa.maze.viz_maze_nn \
    results/maze_value/latest.pth.tar results/coarse/coarse.pth.tar results/flow/flow.pth.tar results/viz_nn 6 40
```

Runs on a single GPU. The flow latents are standardized inside the code — without that the ODE
sampler blows up, which is the first bug we hit and fixed.

## A note on A\*, because we were strict about it

No A\* makes any decision at run time, and our managers never see an A\* label. But the training
mazes were originally solved with A\* to generate the trajectories, and A\* sets the per-episode step
budget. So it's honestly *far less* A\*, not literally zero, and we say so.

## What's in here

```
presentation/   the talk: main.tex (Beamer deck), SCRIPT.md (speaker notes + Q&A), figures/
code/           everything we wrote: the two managers, the evals, the faithful visualizer
results/        run outputs — per-method JSONs, comparison metrics, navigation GIFs
figures/        figures used by the writeups
WHAT_WE_DID.md  the full story, system explainer to final numbers
EXPERIMENTS.md  every run, including the negative ones and the five ablations
RESULTS_SUMMARY.md / TALKING_POINTS.md / CLAUDE_ANALYSIS.md
```
