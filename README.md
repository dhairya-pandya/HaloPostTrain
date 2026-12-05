# HaloPostTrain

Our team's entry for the [Halo Competition](https://whitecircle.com/halo/competition) (White Circle, Dec 1–10, 2026).

**One entry, `ft-gemma`: Kavach.** Safety distilled into the weights of a local Gemma 4 26B-A4B, so it refuses harmful work in any language, encoding or disguise, and still does legitimate work fully, with no system prompt and no outside filter. Built with Halo's privileged-teacher self-distillation and online SDPG, with White Circle policies as the reward, and tested on languages and attack families held out of training.

## Contents

- [`docs/superpowers/specs/2026-12-05-kavach-design.md`](docs/superpowers/specs/2026-12-05-kavach-design.md): **the current design**: threat model, data, training stages, eval, stretch phase, roles, gates and budget.
- [`research/rules-and-compute.md`](research/rules-and-compute.md): rules, scoring and credits.
- [`LOCAL_SETUP.md`](LOCAL_SETUP.md): laptop setup and one-time steps.
- History, superseded: the two-entry design and [2-person plan](docs/PLAN-2P.md), the [red-team synthesis](ideation/SYNTHESIS.md) and reviews, the [track map](ideation/TRACKS.md), and [`HACKATHON_PROFILE.md`](HACKATHON_PROFILE.md).
