# Speaking script — Two-Speed JEPA World Model (Track 8)

One short paragraph per slide. Matches `main.tex` (17 frames). Aim ~30–45s each → ~8–10 min talk.
Tone: confident about the rigor and the idea; honest about the negative.

---

**1 — Title.**
"We're team aeldor on Track 8: the hierarchical, multi-timescale world model. Our pitch in one line: we build the two-level planner the field guide says no example ships, and we do it entirely in latent space — no A\*, no coordinates."

**2 — The task.**
"The task is maze navigation from pixels. The agent is the dot; it has to reach the goal, given only a 64-by-64 image and a goal image — no map, no coordinates. We score success rate and SPL on held-out mazes. Why it's hard: a flat planner that searches one long action sequence basically fails — zero percent — because the horizon is too long and prediction errors compound."

**3 — The pipeline.**
"Here's the whole system. The top, dashed box is the JEPA world model we're *given* and keep *frozen*: an encoder turns a picture into a 512-number latent, and a predictor takes a latent plus an action and predicts the next latent. The only thing *we* build is the purple box — a high level that looks at where we are and the goal, and proposes a *latent subgoal* a few steps ahead. The frozen predictor then walks toward it."

**4 — Two speeds.**
"It's a manager-and-worker split. The high level commits to a few big hops — subgoals about four steps apart. The low level fills in the actual single moves toward each subgoal. Plan city-to-city first, then drive street by street. Because each fine segment is short, errors don't compound the way one long search does."

**5 — What's new.**
"The shipped example also has a subgoal head, but it outputs x-y coordinates and is trained by copying A\*. Ours outputs a *latent* and is trained *self-supervised* — no coordinates, no A\* teacher. That's the point: it works on latents only, so the same recipe transfers to any JEPA modality, not just mazes."

**6 — Data and the latent space.**
"Data is procedurally generated mazes; the frozen world model encodes every frame to a 512-number latent, and *all* planning happens in that latent space — never pixels. Quick note for the plots coming up: 512 numbers can't be drawn, so we use PCA — a 2D shadow of that space. Each dot is a state, nearby dots are similar states, and it lets us *see* whether a proposed subgoal lands among real states or in empty space."

**7 — The key insight.** *(the heart of the talk)*
"Here's the core problem. Predicting one latent four steps ahead is ill-posed because the future is multimodal — you could go left or right. Plain MSE is forced to predict the *average* of those futures, and the average of 'left' and 'right' is the *wall* between them — an invalid state. So our fix is: don't average, *sample* one real future. That's exactly what flow matching gives us."

**8 — What flow matching does.**
"This is the textbook picture, which we regenerated. Flow matching learns a velocity field — the arrows on the right — that transports a simple noise blob onto the data distribution along straight paths. You start from noise and follow the field for a few steps to land on a real sample. In our system the 'data' is the set of valid subgoal latents — so a sample is always a real future, never the average."

**9 — Architecture.**
"Concretely: the frozen world model is untouched. We train one small high level, in two variants we compare head-to-head — a coarse MLP that *regresses* the future latent, and a flow generator that *samples* it. The low-level reacher has no parameters and is identical for both, so any difference we measure is purely the subgoal generator."

**10 — Head A, coarse.**
"The coarse head is the baseline: a goal-conditioned MLP that predicts the latent four steps ahead, trained with MSE to the real future. It trains cleanly — but by design its optimum is the *mean* of the futures, which is exactly the off-manifold wall state we just described."

**11 — Head B, flow.**
"The flow head is our innovation. Instead of predicting a point, it predicts a velocity field: for a real future z1 and noise z0, it learns the direction z1 minus z0 along the interpolation. To generate a subgoal, you integrate that field from noise to tau equals one — about 20 small steps. One practical gotcha: you must standardize the latents or the sampler diverges, which is exactly the bug we hit and fixed."

**12 — Training.**
"Training is fully self-supervised: the label is just the real latent four steps later from the same trajectory — no A\* labels, no coordinates. Coarse minimizes MSE; flow matches the velocity field. Only the small head trains; the world model stays frozen. Both curves drop cleanly."

**13 — Evaluation.**
"We were careful here. Paired evaluation: the same 100 held-out mazes for every method, identical reacher and budget, so any gap is the high level only. Decisions are A\*-free — A\* only sets the step *budget*, never a move. And we include a random-walk floor to prove the task is non-trivial. Honest caveat: the training trajectories were A\*-generated and A\* sets the budget, so it's *far less* A\*, not literally zero."

**14 — Results.**
"Here's the headline. Random walk is zero. Both our heads — flow at 15, coarse at 19 — clear that floor and reach about half the A\*-*supervised* baseline at 37, with no A\* and no coordinates. And being honest: on navigation, flow is roughly equal to coarse — 15 versus 19 is not significant at this sample size."

**15 — Latent-space evidence.**
"But flow *does* win where the theory predicts — in latent space. Its subgoals are far more diverse and more on-manifold, meaning they look like real reachable states; MSE collapses to a single averaged point. So the sampling-versus-averaging story is real and measurable — it just doesn't convert into a navigation win here."

**16 — Ablations.**
"And we tried hard to convert it. Five levers: holding the subgoal fixed, a classifier-free-guidance fine-tune, best-of-N sampling, goal-guided sampling, and on-manifold snapping. Best-of-N — sampling 16 and keeping the goal-closest — helped and is our best flow variant, but still didn't beat coarse. Guidance and snapping actively hurt. The honest verdict: flow's diversity is partially usable, but the ceiling here is the crude shared reacher, not the generator."

**17 — Value + Takeaways.** *(can split across the last two slides)*
"So what's the value? A modality-agnostic hierarchy with no A\* and no coordinates; a flow-matching subgoal generator that imports a generative tool to fix a real world-model failure; and a clean, controlled negative with a clear hypothesis — which the rubric explicitly rewards over hand-waving. The bigger picture is one line: 'sample a future, don't average it' is the general upgrade for generative world models — subgoals here, action plans, full rollouts, any JEPA modality. Next steps: a stronger low-level planner to actually exploit the diversity, longer training, and removing A\* from the data too. Thank you."

---

## Q&A cheat-sheet (likely jury questions)

- **"Does flow beat MSE?"** → Not on navigation (15 vs 19, a tie). It wins in latent-space metrics. We're upfront about that.
- **"Is A\* leaking?"** → No A\* in any decision and no A\* labels for our heads. A\* only made the training data and sets the step budget.
- **"Why is your flow worse than the 31% you had before?"** → That was a small, non-paired 32-maze run; the flow policy is high-variance. The paired N=100 + random floor is the number to trust.
- **"What does the PCA show?"** → A 2D shadow of the 512-d latent space; it shows flow's subgoals sit among real states (on-manifold), MSE's don't.
- **"So it didn't work?"** → The *generative fix works in latent space* exactly as predicted; what didn't convert is navigation, and we show precisely why (crude reacher) with five controlled ablations. That's a result, not a failure.
- **"Could it still win?"** → Plausibly with a stronger low-level planner or longer training — best-of-N already narrowed the gap. We're claiming "didn't help here," not "can't help."
