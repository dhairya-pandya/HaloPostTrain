# Halo Competition: rules and compute (from the Participant Guide, read 2026-12-02)

Source: whitecircle.notion.site "Halo Competition: Participant Guide" and its sub-pages (Optimization, Post-training, Compute, Credits, How to submit, White Circle, Best-use, Prizes, FAQ, Teams), plus `scripts/benchmarks/reference/` on Halo's `competition` branch.

Totals in the guide supersede the public page: **$400k in prizes ($250k cash), $5M in credits.**

## Deadline
Dec 10, 11:59 PM CET = **Dec 11, 4:29 AM IST**. No commit after it counts (GitHub and Hugging Face are both checked).

## Setup and submission
- The team lead runs `setup.sh`, which creates a public fork and a private repo, then installs the GitHub App on both. Teammates are added as collaborators. The team is defined as the repo's collaborators.
- The bot logs every pushed branch every 30 minutes. **Being first with a method is decided from these logs, so push early.**
- To submit: push to the public fork with `competition/submission.yaml` and `competition/SUBMISSION.md`, and set `final_review: true`. The public fork must match the private repo.
- Unrelated tracks go on separate branches, each with its own `submission.yaml`.
- No file over 10 MB, changed files under 100 MB in total, and no symlinks or submodules.
- Use `whitehalo==1.3.0` only.
- The writeup goes on a Hugging Face Space or Lovable, and must have "Team lead: @handle" and a "Platforms used" section. A platform you don't disclose can't count toward its partner's track.

## Optimization tracks (`opt-gemma` = Gemma 4 26B-A4B)
- You must tag one category: data processing, tokenization, **E2E SFT step time**, async RL, weights loading/syncing, or other.
- Reference rows for Gemma: `gemma4-26b-a4b-sft-ep8` (8 GPUs) and `gemma4-26b-a4b-sft-ep2` (2 GPUs).
- **SFT sweep:** sequence length 1k, 2k, 4k, 8k, 16k and 32k, each at batch 1 and at the largest batch that fits, giving 12 points. Long-context work also needs 64k and 128k. **Missing a point means the submission isn't judged.**
- **Rows:** whole UltraChat conversations joined into **one causal sequence** of exactly `seq` tokens, with an all-ones attention mask. So at 8k–32k the global layers attend over the whole row.
- **Measurement:** base and head run in the same job, at least 3 interleaved repeats per side. A point's speedup is the ratio of medians, counted as 1.0 if it falls within the noise margin (max of 1% and 4× the deviation).
- Measure with `python scripts/benchmarks/reference/compare.py run <row> --base <sha>`. Don't edit the kit.
- **Score (100 points):** 35 for e2e gain (the geometric mean of the per-point speedups, relative to the best submission in the category), 20 for uniqueness (first by the logs), 15 for single step time, 15 for lines of code and modularity, 15 for the writeup.
- **Reusing an existing kernel (e.g. FA4) earns less credit than original work.**
- Correctness: the loss over the first 200 steps must stay within tolerance of base on the same seed.
- **Ranked separately per GPU type** (H100, H200, B200, B300, RTX 6000 PRO). A single node; at most 30 minutes from job start to the measurement.

## Post-training tracks (`ft-gemma`)
- Partners recommend models under 30B parameters.
- **A submission includes:** a public checkpoint or adapter, the recipe (config, seed, command), the full dataset plus the code that generated it, agent trajectories, an eval (code, data, one command, base vs ours numbers), and the writeup plus an X post (required).
- **What judges do, in order:**
  1. Rerun our eval (3 seeds).
  2. Generate **fresh items** from our eval's generator.
  3. Check for contamination.
  4. Run a **general check** (instruction following, knowledge, math, tool use). A large drop disqualifies.
  5. Review 100 data rows.
  6. Measure any efficiency claims.
  7. Retrain the top 5 from the recipe.
- 30-minute cap on everything except retraining and eval. The submission must work on the public Halo image.
- **Score (100 points):** 35 for the objective result on our eval and the fresh items, 20 for usefulness, 20 for data and evals that drive the result, 25 for the writeup.

## White Circle track
- Works with online GRPO, environmental GRPO and offline scoring. Use `view: full` for agents.
- Only the model's own output counts: assistant text and tool-call arguments.
- Each `whitecircle` term sends one request per completion, so three terms cost three times the credits.
- `on_error: invalid` (the default) drops an episode that couldn't be scored.
- **The guide's own advice: a good White Circle writeup shows the hack happening without the policy, and the policy preventing it.**

## Credits per participant (×3 for our team)

| Partner | Per person | Team | Main use for us |
|---|---|---|---|
| White Circle | $500 | $1,500 | RL reward on trajectories |
| Modal | $200 | $600 | GPUs: H100 ≈ $3.95/h, B200 ≈ $6.25/h, up to 8 per container |
| Baseten | $200 | $600 | Rollout sandboxes, model APIs for data generation |
| Hugging Face | 150 credits | 450 | Jobs (up to H200), Spaces for the demo |
| Nebius Token Factory | $150 | $450 | Synthetic data from open models |
| (labelling partner) | $100 | $300 | Data labelling/generation |
| GPU compute (Brev) | $100 | $300 | On-demand B200/H200/H100 VMs |
| OpenAI | $100 | $300 | API + Codex |
| Mistral | $100 + 2 months Pro | $300 | API + Vibe |
| OpenRouter | $15 | **$45** | Too little for per-episode judging |
| Lovable | 100 credits | 300 | Writeup/demo |
| Firecrawl | 10,000 credits | 30,000 | Web data |

AWS GPUs are for White Circle's reruns only. Participants get no AWS credits.
