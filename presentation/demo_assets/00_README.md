# Presentation pack — Hierarchical world model (Track 10)

Curated artifacts + docs, **numbered by the order we show them**. Deck = `../main_v2.tex`
(compile on Overleaf, main document = `main_v2.tex`).

## Show order (priority)

| # | File | What it is | Use it for |
|---|---|---|---|
| **01** | `01_demo_rollout_flow_Astar-free.gif` | the agent reaching the goal, **no A\*, no coordinates** | **OPEN the demo** — the hook |
| **02** | `02_results_bar_paired-N100.png` | success bars: provided 37 / coarse 19 / flow 15 / random 0 | the **numbers** (paired N=100) |
| **03** | `03_what_is_flow_matching.png` | flow matching: velocity field carries noise → data | the **concept** / "sample, don't average" |
| **04** | `04_training_curves.png` | coarse + flow training losses (twin axis) | training dynamics |
| **05** | `05_latent_diagnostics_flow_vs_MSE.png` | PCA: flow's diverse/on-manifold subgoals vs MSE | latent-space evidence |
| **06** | `06_TALKING_POINTS.md` | speaker notes + jury Q&A | **read before presenting** |
| **07** | `07_EXPERIMENTS.md` | full experiment log incl. negatives | reference / deep questions |
| **08** | `08_RESULTS_SUMMARY.md` | results writeup + audit verdict | reference |
| **09** | `09_CLAUDE_ANALYSIS_opinion.md` | Claude's own take (opinion, **not** consensus) | internal |
| **10** | `10_BACKUP_subgoal_decoded_honest.png` | **backup only** — 6-maze honest subgoal placement | *only if a judge digs in* (see caveat) |

## 3-minute demo script
1. **(~45s)** **01** (rollout GIF): "A\*-free navigation — high level proposes a latent subgoal,
   low level reaches it. No A\*, no coordinates."
2. **(~40s)** **02** (bar chart): "Random 0% → our self-supervised heads 15–19%, ~half the
   A\*-supervised baseline (37%), zero supervision. flow ≈ coarse — we measured it, didn't claim it."
3. **(~30s)** **03** (flow concept): "Flow matching = sample one valid future instead of averaging."
4. **(~20s, optional)** **05** (latent PCA): "Flow's subgoals are diverse + on-manifold in latent
   space — but that edge doesn't convert to a navigation win."

## ⚠️ Note — figure we REMOVED on purpose
The earlier `maze_subgoal.png` ("flow on a corridor, MSE in a wall") was a **single cherry-picked
maze** and **contradicts our own result**. The honest 6-maze version (**10**, backup) shows the
truth: **flow 18% / MSE 1/6 of subgoals on a free cell — both mostly decode into walls**, flow no
more valid than MSE (consistent with flow ≈ coarse). *Caveat:* decoded position is a rough probe
readout; the reacher's real signal is latent distance. Use **10** only to answer a probing question,
never as a headline.

## Headline (honest)
- **Positive:** no A\*, no coordinates → ~half the supervised baseline; random floor = 0%.
- **Negative (owned):** flow's latent edge does **not** convert to a navigation win; across **8**
  enhancement attempts nothing beats coarse, and guidance/sharpening *hurts*. A clean, controlled result.

*More rollout GIFs in `../figures/gifs/`.*
