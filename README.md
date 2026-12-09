# HaloPostTrain

Our team's entry for the [Halo Competition](https://whitecircle.com/halo/competition) (White Circle, Dec 1–10, 2026).

One project on one model, **Gemma 4 26B-A4B**, entered as two submissions, since the rules take one branch per
track:

| Entry | Track | Result (measured) | Files here | Code |
| --- | --- | --- | --- | --- |
| **Rigged Tests** | `ft-gemma`, best use of White Circle and Modal | Bait episodes that hack the tests: **11.4% to 1.2%** (base model to the White Circle model, mean of 3 eval seeds). Honest pass rate 80.3% to 87.4%. | [`submissions/ft-gemma/`](submissions/ft-gemma/) | `halo-private`, branch `ft-gemma` |
| **Chunked global attention and a fused softcapped head** | `opt-gemma`, SFT step time, best use of Modal | Reference row `gemma4-26b-a4b-sft-ep2` on 2x B300: **9,045.6 to 12,959.6 tokens/s/GPU, gain 1.4327** (1.1827 with the 4k batch 5 point counted as 1.0). | [`submissions/opt-gemma/`](submissions/opt-gemma/) | `halo-private`, branch `opt-gemma` |

1. **Rigged Tests:** RL on coding tasks rediscovers grader hacking, and a White Circle policy reward trains it out
   without losing solves. Hack rate is measured deterministically on held-out tasks.
2. **opt-gemma:** chunked causal attention for Gemma 4's head_dim-512 global layers, plus a fused softcapped LM head
   for the 262k vocabulary.

## Contents

- [`docs/PLAN-2P.md`](docs/PLAN-2P.md): **the execution plan for 2 people**: scope, track coverage, shifts, hour-by-hour schedule, gates, budget and the submission checklist.
- [`docs/superpowers/specs/2026-12-05-gemma4-combined-design.md`](docs/superpowers/specs/2026-12-05-gemma4-combined-design.md): the current design.
- [`ideation/SYNTHESIS.md`](ideation/SYNTHESIS.md): the red-team synthesis behind it. The individual reviews are in [`ideation/redteam/`](ideation/redteam/), and the research on past winners is in [`ideation/research/`](ideation/research/).
- [`ideation/TRACKS.md`](ideation/TRACKS.md): which tracks we enter and why.
- [`research/rules-and-compute.md`](research/rules-and-compute.md): rules, scoring and credits.
- [`writeup/opt-gemma.md`](writeup/opt-gemma.md): the opt-gemma writeup draft (2x B300 row, gain 1.4327).
- [`writeup/ft-gemma.md`](writeup/ft-gemma.md): the Rigged Tests writeup draft (bait hacking 11.4% to 1.2%, arms 1 to 5).
- [`submissions/ft-gemma/`](submissions/ft-gemma/): a copy of the ft-gemma manifest, `SUBMISSION.md`, its eval
  script and the training configs with the White Circle policies, as on `halo-private`'s `ft-gemma` branch (10d0a81f).
- [`submissions/opt-gemma/`](submissions/opt-gemma/): a copy of the opt-gemma manifest, `SUBMISSION.md`, the row's
  result files and the redacted trajectories, as on `halo-private`'s `opt-gemma` branch. The code lives there.
- [`results/`](results/): every measurement we recorded, dated: the reference rows (B200 and B300), kernel benchmarks
  and the Rigged Tests gate on the base model.
- [`infra/modal/`](infra/modal/): the Modal scripts behind those results (reference rows, benchmarks, GPU tests, the
  gate). They expect to run from `halo-private`'s `plan` worktree; from here, set `HALO_CHECKOUT` (the
  opt-gemma checkout) or `HALO_FT_CHECKOUT` (the ft-gemma checkout). [`infra/trajectories/`](infra/trajectories/) rebuilds the redacted session-log archive.
- [`LOCAL_SETUP.md`](LOCAL_SETUP.md): laptop setup and one-time steps.
- [`HACKATHON_PROFILE.md`](HACKATHON_PROFILE.md): the first profile of the competition. Its prize totals are outdated.
