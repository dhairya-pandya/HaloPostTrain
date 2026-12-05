# HaloPostTrain

> **Moved.** The team now works in one repository, [`dhairya-pandya/halo-private`](https://github.com/dhairya-pandya/halo-private): the code on its work branches and this plan on its `plan` branch, under `team/`. Make new changes there; this repository is no longer updated.

Our team's entry for the [Halo Competition](https://whitecircle.com/halo/competition) (White Circle, Dec 1–10, 2026).

One model, **Gemma 4 26B-A4B**, and two submissions:

1. **Rigged Tests** (`ft-gemma`, Best use of White Circle): RL on coding tasks rediscovers grader hacking, and a White Circle policy reward trains it out without losing solves. Hack rate is measured deterministically on held-out tasks with perturbed tests.
2. **Chunked global attention** (`opt-gemma`, E2E SFT step time): recompute-based causal matmul attention for Gemma 4's head_dim-512 global layers, plus a chunked, softcapped LM head for the 262k vocab.

## Contents

- [`docs/PLAN-2P.md`](docs/PLAN-2P.md): **the execution plan for 2 people**: scope, track coverage, shifts, hour-by-hour schedule, gates, budget and the submission checklist.
- [`docs/superpowers/specs/2026-12-05-gemma4-combined-design.md`](docs/superpowers/specs/2026-12-05-gemma4-combined-design.md): the current design.
- [`ideation/SYNTHESIS.md`](ideation/SYNTHESIS.md): the red-team synthesis behind it. The individual reviews are in [`ideation/redteam/`](ideation/redteam/), and the research on past winners is in [`ideation/research/`](ideation/research/).
- [`ideation/TRACKS.md`](ideation/TRACKS.md): which tracks we enter and why.
- [`research/rules-and-compute.md`](research/rules-and-compute.md): rules, scoring and credits.
- [`LOCAL_SETUP.md`](LOCAL_SETUP.md): laptop setup and one-time steps.
- [`HACKATHON_PROFILE.md`](HACKATHON_PROFILE.md): the first profile of the competition. Its prize totals are outdated.
