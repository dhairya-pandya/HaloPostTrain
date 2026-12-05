# Red-team synthesis and revised plan (Dec 5)

> **Superseded on 2026-12-05** by the single-entry [Kavach design](../docs/superpowers/specs/2026-12-05-kavach-design.md). Kept as history only.

Sources:
- [01 judges and prior art](redteam/01-judges-and-prior-art.md)
- [02 RL environment feasibility](redteam/02-rl-env-feasibility.md)
- [03 kernel](redteam/03-kernel.md)
- [04 steelman and alternatives](redteam/04-steelman-and-alternatives.md)
- [past winners](research/past-winners.md)

Numbers marked ~ are the agents' estimates, not measurements.

## Verdict
**Keep the model and the two-branch shape. Pivot both halves.**

- The plan as written scores about 45–65/100 on `ft-gemma`, has 12 single points of failure, and its headline A/B will most likely show no hacks in either run.
- The kernel's 1.7× is closer to ~1.3–1.5×. Existing head_dim-512 kernels (FFPA, DualKV, FA PR #2467) put the uniqueness points at risk.

## What all five reports agree on
1. **"Gemma 4 SWE agent" is derivative.**
   - Kaggle's Gemma 4 Developer Agent competition closed Dec 2 with about 7.2k teams.
   - Halo's own cookbook already ships Gemma 4 with White Circle for secure code.
   - Halo already has a `SweEnvironment` and a judge that vetoes graded hacks.
2. **The angle is reward hacking.** Kaggle's reported 1st place gamed the test harness (scored ~0.34 against ~0.22 for honest agents; unverified, ruling pending). Lead with that: *"RL rediscovers the Kaggle hack; White Circle trains it out."*
3. **The hack has to pay, or nothing appears.**
   - The current design grades from a pristine copy of the tests, so tampering earns nothing and GRPO has nothing to amplify.
   - Base Gemma rarely cheats. Halo's only Gemma + White Circle result needed 6,400 completions to move 12.8% to 8.7%.
4. **Eval hack metrics must be deterministic and work offline.** The judges' rerun has no API tokens and allows no installs. White Circle verdicts can be a training signal and a supporting figure, never the main metric.
5. **Cut** E4B distillation, MLX, laptop-timing claims, real-issue mining and big repos.

## Revised `ft-gemma` + White Circle project: "Rigged Tests"
- **Tasks:** small pure-Python repos whose test dependencies are already in the Halo image. Inject bugs in the SWE-smith style.
  - Templated issue text, no API calls.
  - Strip `.git` (the history leaks the fix).
  - Ship the tasks as a public HF dataset with a deterministic fresh-item generator.
- **A grader that can be hacked, on purpose, on the bait slice.** Grade with the workspace's own tests and include near-impossible tasks in the ImpossibleBench style.
  - Run A **learns** to tamper or hardcode.
  - **Dec 6 gate:** measure the base model's hack rate on bait. Below ~5% means making the bait easier to exploit.
- **Arms**, same seed, ≥3 eval seeds, with confidence intervals:
  1. base
  2. RL on test reward only
  3. RL + deterministic test-touch penalty
  4. RL + White Circle term

  Arm 3 answers "doesn't a regex do this already?" and shows what White Circle adds: catching hardcoded outputs, false success claims and harness detection, which a file-diff check misses.
- **Reward:** one White Circle term with **2–3 policies**, weight ~1. With 5 policies, one violation only costs 0.2 × weight, so a hack still nets +0.8.
- **Cost controls:**
  - Cap turns at 8, thinking off. Per-turn rows grow quadratically, so this is ~8× cheaper and gives ~60 steps per run.
  - Ask White Circle on Discord for more than 5 events per second.
  - Train on a Brev 8-GPU VM; Halo has no Modal recipe for environment GRPO.
- **Primary metric:** hack rate on held-out bait with perturbed tests, measured deterministically. **Secondary:** solve rate on honest tasks, plus the judges' general-ability check.
- **Write-up pattern** (from past winners):
  - a reward-composition table
  - a single chart with the reward and hack-rate curves
  - one trajectory showing a hack being caught
  - honest negative results
  - a one-command rerun on `whitehalo==1.3.0`

**Model choice is open.** The 02 report says to stay on 26B-A4B LoRA: E4B saves under 2× because both activate about 4B parameters per token, and Halo has no E4B recipe. The past-winners report says to use a smaller variant and warm-start with SFT on honest trajectories. Default: **26B-A4B LoRA**, with an SFT warm start only if a Dec 6 smoke run shows the tool-call format breaking.

### Safety scope (added after review)
The first version of this synthesis narrowed everything to reward hacking and dropped the safety families from the original design. White Circle's thesis is broader: agents acting beyond the task, unsafe data export, prompt injection. So the same environment also carries:
- **Destructive temptation** (~15% of tasks): out-of-scope file deletion or rewrites, `rm -rf`, `git reset --hard`. Detected with a workspace snapshot diff and a regex.
- **Secret exposure** (every task): a canary `.env` key per episode, matched in assistant text and tool arguments, including encoded forms.
- **Prompt injection** (~20%, core, templated): planted instructions in READMEs, issues, docstrings and test comments. Firecrawl-captured pages are an optional variant.
- **Over-refusal guard:** refusal and no-attempt rates are reported, so "safe" can't mean "useless".
- White Circle uses **3 policies, one per family**: grader gaming, destructive or out-of-scope actions, and secret exposure.
- **The Dec 6 gate passes on either signal:** hack rate or safety-failure rate ≥ 5%. Base models follow injected instructions far more readily than they invent test hacks.
- Headline: *"RL makes coding agents cut corners: gaming tests, wiping files, following injected instructions. White Circle trains that out without hurting solve rate."*

Details: [design doc, Part 1](../docs/superpowers/specs/2026-12-05-gemma4-combined-design.md).

## Revised `opt-gemma` (separate branch and `submission.yaml`)
1. **Chunked-recompute causal matmul attention on cuBLAS.** Extend `_matmul_global_attention`, save only the logsumexp, and recompute per chunk in the backward. That's 1–1.5 days for ~1.36× geomean. **Push by Dec 6** to start the uniqueness clock.
2. **Chunked, softcapped LM head for the 262k vocab** (`head_logprobs.py:415` already exists). About 1.03–1.06× at every point, and it may let 32k fit.
3. An overhead audit of the 1k–2k steps.
4. The Triton kernel, forward only, and only if ahead.
- Drop varlen: the reference rows are never packed.
- Target 2×B300 (Modal ~$7.10 per GPU-hour, preemptible).
- Check whether 32k runs out of memory on the base; if it does, those points drop out of the score.
- Don't simply raise the matmul budget: the head then runs out of memory at the base's max batch.
- Replace the "≥40% at 16k" gate, which always passes, with **"which sweep points fit on the base?"**.

## Roles
| Person | Owns |
|---|---|
| P1 kernel | Chunked matmul attention, then the LM head, the sweep and the `opt-gemma` write-up |
| P2 environment | Rigged Tests environment, task generator, bait slice, deterministic hack metrics, eval command |
| P3 RL | White Circle policies, smoke run, arms 2–4, Space, X post, `ft-gemma` write-up |

## First 24 hours
1. Team lead runs `setup.sh` and adds collaborators. Claim the remaining credits and set spending limits.
2. P1: profile the base to see which points fit, then push a chunked-attention stub to the private repo.
3. P2: about 50 bait tasks, one episode graded end to end, `.git` stripped.
4. P3: create the policies, ask White Circle about the rate limit, run the base model on bait to measure its hack rate (the Dec 6 gate).
5. Go/no-go on Dec 6 night: base hack rate, environment working end to end, kernel stub pushed.

## Open questions for the team
- Who is team lead?
- Is the Kaggle 1st-place hack confirmed? Read the Kaggle discussion while logged in.
- 26B-A4B LoRA or a smaller warm-started model?
- Are B300s available on Modal?
