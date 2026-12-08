# HaloPostTrain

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
- [`writeup/opt-gemma.md`](writeup/opt-gemma.md): the opt-gemma writeup draft (2x B300 row, gain 1.4327).
- [`submissions/opt-gemma/`](submissions/opt-gemma/): a copy of the opt-gemma manifest, `SUBMISSION.md`, the row's
  result files and the redacted trajectories, as on `halo-private`'s `opt-gemma` branch. The code lives there.
- [`results/`](results/): every measurement we recorded, dated: the reference rows (B200 and B300), kernel benchmarks
  and the Rigged Tests gate on the base model.
- [`infra/modal/`](infra/modal/): the Modal scripts behind those results (reference rows, benchmarks, GPU tests, the
  gate). They expect to run from `halo-private`'s `plan` worktree; from here, set `HALO_CHECKOUT` (the
  opt-gemma checkout) or `HALO_FT_CHECKOUT` (the ft-gemma checkout). [`infra/trajectories/`](infra/trajectories/) rebuilds the redacted session-log archive.
- [`LOCAL_SETUP.md`](LOCAL_SETUP.md): laptop setup and one-time steps.
- [`HACKATHON_PROFILE.md`](HACKATHON_PROFILE.md): the first profile of the competition. Its prize totals are outdated.
