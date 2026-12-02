# HaloPostTrain

Our team's entry for the [Halo Competition](https://whitecircle.com/halo/competition) (White Circle, Dec 1–10, 2026).

One project, one model: **Gemma 4 26B-A4B**.

1. **Speed:** a flash-attention kernel for Gemma 4's head_dim-512 global layers (`opt-gemma`).
2. **Skill and safety:** a coding agent post-trained with Halo's environment-based GRPO, with White Circle policies scoring every turn (`ft-gemma`, Best use of White Circle).
3. **Local use:** the trained agent exported to run on a developer's machine.

## Contents

- [`HACKATHON_PROFILE.md`](HACKATHON_PROFILE.md): the competition, its tracks and our first ideas.
- [`research/rules-and-compute.md`](research/rules-and-compute.md): the rules, scoring and credit budget from the participant guide.
