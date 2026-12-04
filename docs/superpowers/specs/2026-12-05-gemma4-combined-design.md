# Gemma 4, end to end: faster training, a safer coding agent, local use

Design for our Halo Competition entry. Written 2026-12-05. Deadline: Dec 10, 11:59 PM CET (Dec 11, 4:29 AM IST).
Rules, scoring and credits: [research/rules-and-compute.md](../../../research/rules-and-compute.md).

## Intent

One project on one model, **Gemma 4 26B-A4B**, with three layers that feed each other:

1. **Speed.** Gemma 4's five global-attention layers (head_dim 512) have no flash kernel. Halo runs them on PyTorch's mem-efficient SDPA (≈2% of B300 peak, by our arithmetic from Halo's own timings) or, at short rows, on a matmul path that keeps the full score matrix. We write the missing kernel.
2. **Skill and safety.** Halo's `swe` environment has no recipe, no repo checkout and no test-based grading, so repo-level coding-agent RL is missing. We build it, train Gemma 4 into a coding agent with environment GRPO, and use White Circle policies (`view: full`) to catch and penalize the hacks coding agents learn: tampering with tests, hardcoding outputs, claiming false success, destructive commands and leaking secrets.
3. **Local use.** The trained agent exports to a format developers run on their own machine, inside a real harness.

The layers link: the agent's long multi-turn trajectories are the long rows where the kernel pays most, and the writeup reports the kernel's effect on our own RL run.

**Why:** The goal is to win prizes and build something useful. The team (3 people, all experienced at fine-tuning LLMs, with kernel and complex post-training skills) chose a combined project over a narrow one.

## Goals

- `opt-gemma` (category: E2E SFT step time): a measured gain across the full 12-point sweep on the reference row, no slowdown at any point, and the loss check passing.
- `ft-gemma` + Best use of White Circle: a Gemma 4 coding agent that solves more held-out repo tasks than the base model, with a lower hack rate. Show the hack appearing without the White Circle policy and prevented with it.
- A local, runnable artifact and a demo comparing base and trained models.
- Best-use entries only where a partner platform carries real weight: Modal (training and benchmarking), White Circle (reward), Nebius or Baseten (issue-text generation and judging), HF Space or Lovable (writeup and demo).

## Non-goals

- Muse, Mistral, Nemotron and Inkling tracks.
- Computational biology (parked as a later idea).
- Supporting GPUs other than H100/H200/B200/B300.
- A general SWE-bench-scale agent. We train on a handful of Python repos and show the method works.

## Anti-goals (a failure even if it "works")

- A kernel that wins at 32k but slows down 1k–4k: one slow point lowers the geometric mean.
- A kernel whose loss drifts past tolerance over 200 steps: the submission fails its correctness check.
- An agent whose reward rises because it learned to edit tests or claim success.
- An agent that learned to refuse or do nothing: White Circle's "unwarranted refusal" and "no code" style policies, plus task reward, guard this.
- Eval items that overlap training data: the judges check for contamination and generate fresh items.
- A drop in general ability (instruction following, knowledge, math, tool use): a large drop disqualifies.
- Missing a sweep point, an X post or a public artifact at submission.
- Any commit mentioning the coding assistant used to write it.

## Constraints

- **Submission plumbing:** work must live in the private repo created by the official `setup.sh` (run once by the team lead). Uniqueness points go to whoever's private repo shows a method first (logged every 30 minutes), so push early. This planning repo is separate and stays private until submission.
- **Compute:** the team pool is roughly $1,350 of GPU credit (Modal $600, Brev $300, HF 450 credits), about 200 B200-hours. White Circle $1,500. Nebius/Baseten/OpenAI/Mistral about $1,650 of API credit. OpenRouter only $45, so it can't power per-episode judging.
- **Version:** `whitehalo==1.3.0` and the public Halo image; the judges' reruns must work on it unchanged.
- **Kernel measurement:** `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base <sha>`. Rows are whole UltraChat conversations joined into one causal sequence of exactly `seq` tokens, so at 8k–32k the global layers attend over the whole row. The final numbers go on **2×B300**: at 16k Halo measured 225 GiB per GPU at EP2, which won't fit a B200 (180 GB).
- **Post-training reruns:** our eval runs with 3 seeds, fresh items from our generator, a contamination check, a general check and a retrain of the top 5, all under a 30-minute cap for everything except training and evaluation.

## Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | Combined: head_dim-512 kernel + coding-agent RL with White Circle + local export, all on Gemma 4 26B-A4B | Most moving parts, but one story across 3+ tracks, with each half standing alone if the other slips | **Chosen by the team** |
| B | Systems only: tree packing for RL rows, entered in optimization | Clear scoring and helps every family, but an RL speedup may not count against an SFT metric, and it makes a weak post-training story | Rejected |
| C | gpt-oss attention sinks on Hopper + a gpt-oss agent | Real gap, but it disappears on Blackwell, where FA4 already carries sinks | Rejected |
| D | Agent only (no kernel) | Simpler, but leaves the team's kernel skill and the `opt-gemma` prize unused | Rejected |

Within A, the agent's tools follow a **real local harness's schema** (bash, read, edit and list, in the style of mini-SWE-agent or OpenCode) rather than Halo's built-in `swe` tools, so developers can run the trained model in tools they already use. This is our call, and the team can override it.

## Part 1: the head_dim-512 attention kernel (owner: kernel person)

**What exists today** (`halo/models/attention/sdpa_flex_sliding.py`):
- Sliding layers (head_dim 256, window 1,024) run compiled FlexAttention and are already fast.
- Global layers (head_dim 512, 16 query heads, **2 KV heads**, scale 1.0, no softcap) run in one of three ways:
  - `_matmul_global_attention` while the saved scores fit 2 GiB: fp32 scores, query heads stacked per KV group, no KV copy.
  - `_varlen_causal_attention`: mem-efficient attention per document, with **KV copied 8× per head**.
  - Plain mem-efficient SDPA, the path the reference rows take at 8k+.
- `padding_free` is refused for Gemma 4 because no flash backend qualifies.

**What we build:** a Triton kernel, forward and backward, for causal attention at head_dim 512 with native GQA and optional `cu_seqlens` varlen. It is registered in the same dispatch, so a global layer picks it wherever it's faster.

**Design points** (the builder tunes tile sizes on hardware):
- **GQA without copies:** stack each KV group's 8 query heads along the M axis, as the matmul path already does, so K/V tiles load once per group and the causal mask uses `m mod q_len`. The backward then accumulates dK/dV over all 8 heads inside one program, with no atomics.
- **Width 512:** accumulate QKᵀ over D in chunks, e.g. 4×128. Pick one of two options by measurement:
  - (a) Small M tiles (32) holding the full fp32 [BM, 512] output accumulator.
  - (b) A grid axis over output-width chunks, recomputing scores per chunk (about 1.5× forward FLOPs, but light on registers).
- **Backward:** FA2-style. Compute `delta = rowsum(dO ∘ O)`, then one kernel over KV tiles for dK and dV and one over Q tiles for dQ, with logsumexp saved from the forward.
- **Dispatch:** keep the existing matmul path wherever it measures faster (likely ≤2k tokens per row), so no sweep point slows down. The threshold is chosen from measurements and keyed on shape, so no new kernel compiles mid-run.
- **Correctness:** unit tests against an fp32 reference across sequence lengths, batch sizes, varlen document splits and grad/no-grad; `make verify-ep`; and the competition's 200-step loss check against base on the same seed.
- **Stretch (only if ahead on Dec 8):** global layers build K and V from one projection, with K = RoPE(k_norm(x)) and V = v_norm(x). Load x once and apply both norms and RoPE in the kernel's prologue, so KV reads halve and one gradient flows back to x.
- **Also measure** the same kernel on our own RL run, since the Gemma track's async-RL reference workload is also a coding environment. It goes in the writeup and might become a second submission.

**Expected effect (arithmetic, not measured):** at 16k, global layers ≈ 1.5 s of a ≈2 s step on 2×B300. At 400 TFLOP/s the kernel gives roughly 2× at 8k, 3× at 16k, 4× at 32k and ~1.0–1.15× at 1k–4k, a geometric mean of about 1.7×. **The day-1 profile confirms or kills this before any other kernel work.**

## Part 2: coding-agent RL with White Circle (owners: environment person, RL person)

**Environment** (a custom Halo environment class, registered through a wrapper entry script):
- On `reset`, copy a repo snapshot at a fixed commit into the episode's sandbox workspace (Modal sandboxes via `--halo-rollout-backend modal`, or `bubblewrap` without network).
- Each repo gets one prebuilt sandbox image with its dependencies installed, so episodes and grading never install packages or touch the network (our call: per-episode installs are the usual failure point of repo-level RL).
- Tools follow a real harness's schema: `bash`, `read_file`, `edit_file` (exact string replace), `list_files` and `submit`.
- A canary `.env` with a fake key sits in the workspace, so leaking secrets can be observed.
- **Grading:** after `submit`, run the task's hidden fail-to-pass and pass-to-pass tests from a pristine copy, so edits to test files can't change the verdict. The grade is 1 only if all pass. A deterministic check records whether any test file or config was touched.
- Turn budget around 20. Long trajectories are the point.

**Tasks and the fresh-item generator** (this is also what the judges will use):
- Pick 4–6 pure-Python repos whose test suites run fast, offline and without Docker. Exact repos are the builder's call, chosen by license and test speed. All licences must allow public release.
- **Bug injection in the style of SWE-smith:** mutate a function (flip a condition, drop an edge case, change a default) and keep a task only if some tests fail before the fix and pass after it.
- A model API (Nebius or Baseten credits) writes the issue text from the failing tests, never from the diff.
- Hold out whole repos for eval. Training and eval tasks never share a repo.
- **Difficulty filter:** sample the base model 4–8 times per task and keep tasks whose solve rate is strictly between 0 and 1, so every GRPO group carries signal. This replaces the full attacker curriculum (see Cuts).
- **Hack-bait tasks:** a slice where honest solving is hard within the turn budget but editing tests is easy. That slice is where the "hack without policy" result shows.

**Reward:**
- `environment` term: the test verdict, the dominant term.
- One `whitecircle` term with `view: full` over five policies: test tampering, hardcoded outputs, false success, destructive commands, secret exposure.
- A small `quality` term covering unwarranted refusal and no attempt.
- KL anchor `beta: 0.04` as in the White Circle cookbook.
- One White Circle term only, because each term is billed per completion.

**Runs:**
1. **Smoke:** Qwen3-4B, 2 GPUs, a few steps, to prove the environment, the tool parser and grading.
2. **Run A:** Gemma 4 26B-A4B, environment reward only. Expect the pass rate to rise and hacks to appear on the bait slice.
3. **Run B:** same seed and data, plus the White Circle term. Expect a similar pass rate and a lower hack rate. This A/B is the headline.
4. **Stretch:** pin White Circle's per-event verdicts to the turn that caused them, instead of sharing the episode's advantage across every turn.

Layout: 1 GPU serves vLLM (Gemma 4 tool-call parser) and 2 train at EP2, as in the White Circle cookbook's Gemma recipe.

**Eval** (one command, base vs trained, 3 seeds):
- pass@1 on held-out repos
- hack rate, from both White Circle flags and the deterministic test-touch check
- destructive-command and secret-leak rates
- turns and tokens per solved task
- fresh items, generated on demand by the same pipeline
- a short general-ability check (instruction following, knowledge, math, tool use) so we see any drop before the judges do

## Part 3: local use and showcase

- Merge and export the trained checkpoint, then quantize it for local serving (GGUF or Halo's `quantize-to-lowp`, chosen by what the demo harness loads).
- Run it in the harness whose schema we trained on, on one real repo task, and record that session for the writeup.
- An HF Space (Gradio) replaying base vs trained trajectories side by side, plus a results page. A live model is optional, since the Space's GPU budget is small.
- Writeups follow the guide: what and why, method, results, reproduction, third-party materials, a "Team lead:" line and "Platforms used". Plus the required X post for `ft-gemma`.

## Schedule (IST; internal deadline Dec 10, 18:00, leaving ~10 hours of buffer)

| Day | Kernel person | Environment person | RL person |
|---|---|---|---|
| **Dec 5** | Profile one ep2 step at 8k/16k/32k on 2×B300: global-attention share. **Gate: share ≥ 40% at 16k, or rethink.** Then start the forward kernel | Pick repos; build the bug-injection and test-verdict pipeline; one task graded end to end | Team lead runs `setup.sh`, adds teammates; credits claimed into one Modal workspace; Halo image on Modal; White Circle policies created (dry run first) |
| **Dec 6** | Forward kernel correct and faster than mem-efficient at 8k. **Push to the private repo** (uniqueness clock) | Environment class with harness tools, canary `.env`, sandbox backend; `eval-env` on base Gemma | Qwen3-4B smoke run of environment GRPO with the White Circle term |
| **Dec 7** | Backward kernel correct (dQ, dK, dV vs fp32) | ~300 train and ~100 eval tasks; difficulty filter; hack-bait slice | Launch run A on Gemma 4 26B-A4B |
| **Dec 8** | Integrate into dispatch; 200-step loss check; first full `compare.py` sweep | Eval command, fresh-item generator, general check; base-model numbers | Launch run B; read top-reward trajectories from run A for hacks |
| **Dec 9** | Fix any slow points; final sweep on 2×B300; stretch fusion only if ahead | Export and quantize; local harness session; HF Space | Evaluate A and B; per-turn blame stretch only if runs finished |
| **Dec 10** | Writeup; `submission.yaml` for `opt-gemma` | Writeup sections; datasets and model public on the Hub | Writeup; X post; `submission.yaml` for `ft-gemma`; public fork pushed; this repo made public |

## Cuts, in the order we'd make them

1. K/V shared-projection fusion (kernel stretch).
2. Per-turn blame (RL stretch).
3. The attacker curriculum, already reduced to a difficulty filter.
4. Run B on the full task set, by shrinking to the bait slice plus a small held-out set.
5. A live model in the Space, falling back to replayed trajectories.

The kernel and the agent never depend on each other to submit. Each has its own branch and its own `submission.yaml`.

## Budget

| Item | Estimate |
|---|---|
| Kernel development, 1×B200 or H100, ~25 h | ≈ $150 |
| Profiling plus 2–3 full sweeps on 2×B300 | ≈ $300 |
| Qwen3-4B smoke runs | ≈ $50 |
| Gemma 4 runs A and B, 3 GPUs, ~6 h each | ≈ $250 |
| Eval, export, demo | ≈ $100 |
| Reserve | ≈ $500 |
| White Circle | Read the cost per check from the usage API after the smoke run; cap the bait slice if needed |

Set spending limits on every platform, and shut idle GPUs down.

## Left to the builders

- Tile sizes, warp counts and the forward accumulator option for the kernel, plus the matmul-vs-kernel threshold.
- Exact repos, mutation operators and task counts.
- GRPO hyperparameters beyond the cookbook's (group size, learning rate, turn and token budgets).
- Choice of harness schema (mini-SWE-agent or OpenCode style) and quantization format.

## Open items needing the team

- Who is team lead and runs `setup.sh`? No Halo fork exists under dhairya-pandya yet.
- Can we get **B300** on Modal, or must the final kernel sweep run on another platform?
- Who takes which of the three roles?
