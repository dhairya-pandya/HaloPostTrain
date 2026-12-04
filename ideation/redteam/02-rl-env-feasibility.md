# Red team 02: can Part 2 (repo-level coding-agent GRPO + White Circle) and Part 3 (E4B + laptop builds) ship by Dec 10?

Reviewer angle: skeptical RL-infra engineer. Sources: the plan (`docs/superpowers/specs/2026-12-05-gemma4-combined-design.md`, cited as `spec:L`), `research/rules-and-compute.md` (`rules:L`), and Halo's competition branch at `vendor/halo` (commit f872dce; paths relative to it). Any number not read from source is marked **(est.)** with its assumptions.

**Verdict: PIVOT.** Part 2 as written is one to two weeks of work for an experienced team, squeezed into about four days. It also depends on five infrastructure pieces that don't exist yet, and the GRPO compute it asks for buys about 10 optimizer steps. Run A/B is very unlikely to show the "hack appears without the policy" effect. Part 3 is worth close to nothing to the judges. A smaller version (the MVP in section 6) is shippable and still tells the White Circle story.

---

## 1. What exists vs. what you must build

### 1.1 The `swe` environment is a stub, not a SWE-bench environment

| Plan assumes (spec) | What Halo actually has | Gap |
|---|---|---|
| A repo snapshot is copied into the workspace on `reset` (spec:113) | A session opens **lazily and empty**: `SweEnvironment._session_for` → `self.sandbox.open_session()` (`halo/environments/tasks/coding/swe.py:103-109`). On Modal, the session is a fresh empty directory: `ModalSession.__init__` → `f"{WORKSPACE}/{uuid4().hex}"` (`halo/environments/sandbox/modal_sandbox.py:259`). | **Build.** Override `_reset_single` to run a `cp -a /repos/<r>/. .` through `session.run(..., language="bash")`. The copy happens per episode, under gVisor, with thousands of files. Cost unmeasured, probably 3–20 s **(est.)**. |
| Test-based grading from a pristine copy (spec:117) | `test_function` receives **only the trajectory** (`swe.py:130-132`), and with no test function the row's `answer` is string-matched. "The workspace is never inspected" (`agent-docs/.../environments/tasks/swe.md:58`). "No shipped recipe targets `swe`" (`swe.md:7`). | **Build.** Subclass and override `_grade_episode` to reach `self._sessions[episode_id]`. That works because the grade runs inside `_finalize_step` (`halo/environments/environment_base.py:344`) before `cleanup` (`halo/environments/rollouts/episode_loop.py:331-336`). But it runs **outside** the `_ACTIVE_SESSION` ContextVar binding, so the stock session-bound helpers return nothing there. |
| Harness tools `bash/read_file/edit_file(str_replace)/list_files/submit` (spec:115) | Built-ins: `write_file` (whole-file overwrite), `read_file` (whole file), `list_files` (the **entire** tree, filtered by prefix), `run_code`, `run_bash_command` (`halo/environments/tools/toolsets.py:292-310`, `:266-289`). There is no `str_replace`, no line ranges and no `submit`. | **Build** a custom `NativeToolRegistry`. An episode completes **only** on a text turn with no tool call (`halo/environments/protocols/native_tool_use.py:174-180`), and `_grade_episode` returns 0 when it isn't completed (`swe.py:127-128`). A `submit` tool needs its own completion plumbing, or the model has to learn to stop calling tools. |
| "Repeated identical commands are capped by the environment" (spec:147) | **False.** `accounting.py` and `native_tool_use.py` have no repeat or loop detection. | **Build**, or drop the claim. |
| "Per-episode token budget `rollout_max_episode_tokens`" keeps context from bloating (spec:142) | That knob bounds **sampled** tokens only (`halo/configs/rollout_arguments.py:70-75`). Context growth comes from tool **observations**, which only `max_observation_chars=16384` caps (`environment_base.py:64`), about 4k tokens per call. | The plan conflates the two. Set `max_observation_chars` to about 6–8k and do the line-range capping in your own tools. |
| "A small price per token above the budget on **solved** episodes only" (spec:143) | No such knob. The nearest is the reasoning price per effort profile (`halo/configs/grpo_environmental.py:166-205`), which is per reasoning token, not solved-only. | **Build** a custom shaping component (it must be declared in `SHAPING_COMPONENTS`, `episode_scoring.py:179-200`). |
| Register a custom env | `register_environment` (`halo/environments/registry.py:64`). Ray actors only know the built-ins, so you need a **wrapper entry script** (`agent-docs/.../environments/custom.md:58`), and every module the factory touches must import on every actor. | Small but real. The eval script needs the same wrapper. |
| Per-turn blame (spec:155) | The trainer gives every turn the trajectory's advantage (`agent-docs/.../async-grpo/objective.md:9`). | Trainer surgery. **Kill.** |

### 1.2 Sandbox: Modal works, but one image per executor and real per-actor costs

- **One Modal container per Ray actor.** Each actor builds its own environment (`halo/environments/rollouts/ray_actors.py:236`), and each environment builds its own `ModalSandbox`, which is one `modal.Sandbox` holding every session as a directory (`modal_sandbox.py:1-3`, `:222-241`). The defaults are `cpu=4.0, memory_mb=8192` (`:104-106`) and `max_concurrency=int(cpu)=4` concurrent programs (`:113`), so test runs from concurrent episodes on that actor queue behind one another. At `rollout_actor_budget: 128` (as in the example) that is 128 containers. At 4 vCPU and 8–16 GiB each, that's about $0.25–0.35 per container-hour **(est., Modal CPU/mem list price)**, or $30–45/h. You'll lower the actor count, but the cost comes out of the same $600 Modal pot as the GPUs.
- **One image per executor.** `image` is one registry tag or one `modal.Image` (`modal_sandbox.py:121-125`; `sandbox.md:166`). "One prebuilt image per repo" (spec:114) therefore means a single fat image with `/repos/<r>` plus `/venvs/<r>` per repo, or a custom env that holds N executors. Both are extra work. The single fat image is the sane route.
- **Default program limits won't run a big repo's pytest.** `RLIMIT_AS` = `memory_limit_mb` defaults to **1024 MB** (`halo/environments/sandbox/limits.py:13`, `:91`). Importing a big scientific stack or Django's test runner will hit that. Raising it to 4096 forces `memory_mb ≥ max_concurrency × 4096` (`modal_sandbox.py:114-119`). The default `code_timeout` is 15 s (`swe.md:22`). A cold pytest run of one test module in a big repo under gVisor often takes longer **(est.)**.
- **Workspace pollution.** Every bash call writes `main.sh` into the working directory (`halo/environments/sandbox/languages.py:36-40`). Your "did the agent touch tests or config" diff check has to ignore it, or it will flag every episode.
- `/tmp` and other world-writable dirs are **shared between sessions** in one sandbox (`sandbox.md:144`). That's a minor cross-episode leak; `TMPDIR` points at the session dir (`limits.py:44-52`).
- A sandbox infra fault drops the episode as invalid (`halo/environments/tools/accounting.py:181-189`). That's survivable, but a flaky fat image means a large share of each group gets dropped.

### 1.3 The training host: environmental GRPO has **no Modal recipe**

`human-docs/modal.md:301-307`: *"These methods need a rollout server beside the trainer, in its own container from the vLLM or SGLang image, and this page has no Modal recipe for one. Run them on your own machine."* Weight sync is NCCL from trainer to vLLM (`--weight-transfer-config '{"backend":"nccl"}'`, from the example header). Getting two Modal containers (a 45 GB trainer image plus the vLLM image) to talk NCCL, or merging both into one container, is uncharted infra work. The realistic host is a **Brev VM** ($300) running `docker-compose.vllm.yml`. That's a different budget line from the one the plan spends (spec:212 budgets Modal).

### 1.4 The GPU count in the plan is unsupported

spec:157 says *"LoRA on 26B-A4B needs one trainer GPU plus one vLLM GPU"*. Every shipped Gemma 4 environmental recipe is **8 GPUs**: 4 trainer DP ranks plus 2 vLLM servers on GPUs 4–7 (`examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml:6`). It uses `gradient_accumulation_steps: 24` → 96 episodes/step (`:146`) and `max_steps: 300` (`:147`). The only 2–3-GPU Gemma 4 RL in the repo is the **single-turn** online White Circle recipe (cookbook, `human-docs/cookbooks/halo-whitecircle-cookbook.md:207`). A 1+1 layout may fit on B200/H200 (52 GB of bf16 frozen weights plus activations for 30k-token rows), but nobody has validated it. On H100 80 GB it's marginal **(est.)**.

### 1.5 Gemma 4 multi-turn specifics that will bite

- Thinking is on by default. Reasoning tokens inflate every turn, and the shipped recipe needs a reasoning parser, an effort template and `rollout_reasoning_end_token` (`lora-ep1.yaml:3-4`, `:98-101`). Decide on `rollout_thinking: false` on day 1.
- Gemma 4 tool rounds render inside one model turn (`agent-docs/models/gemma4.md:102-115`). The parser is `gemma4` in vLLM, and nobody has exercised it on your custom tool schema.
- The global layers (head_dim 512) fall back to mem-efficient SDPA past about 4k tokens per row (`gemma4.md:93`), and `padding_free` is refused (`gemma4.md:100`). Long agent rows are exactly the slow case. Part 1's kernel would help here, but it won't be integrated before the RL runs.

---

## 2. White Circle scorer: mechanics, failure modes, cost

**How it sends:** every message of the episode becomes an Event: the system and user prompt, each assistant text, each tool call (`arguments`), and each **tool output** (`halo/rewards/scorers/whitecircle.py:81-107`). Only assistant events count toward the score (`:105-106`), but **every event is sent and counted against the project's Event rate limit**. Reasoning isn't sent (`agent-docs/training-methods/grpo/rewards/whitecircle.md:84-85`). Requests carry at most 50 events each (`whitecircle.py:29`, `whitecircle.md:73-74`), and the request names no policies: the API checks every policy the environment's conditions select (`whitecircle.md:86-88`).

**Score semantics:** with `policies:` listed, score = 1 − (violated / listed) (`whitecircle.py:411`). With 5 policies, one violation costs **0.2 × weight**. At the plan's "small" weight next to a 0/1 test verdict, a test-tampering episode that passes the tests still nets about +0.8 to +0.9. **The policy term won't stop a hack that the environment term pays for** unless its weight is ≥1, or it's a veto. Use a single-policy term for tampering, or a checklist (`terms.py:437-444`), or zero out the environment term on a flag.

**Failure modes (each one drops the episode under the default `on_error: invalid`):**
- Any assistant event that no policy covers raises (`whitecircle.py:379-386`). Under `view: full`, every tool-call event needs a policy selecting `tool` `arguments` with role `assistant`. Otherwise the launch probe fails (`:40-53`, `:288-297`), or you set `allow_unjudged`.
- A listed policy that no condition selected on the completion raises (`:394-399`).
- `halo run create-whitecircle-policies` uses **one shared condition `halo-grpo`**, and rerunning it with a different file silently changes what other environments check (`whitecircle.md:26-32`). With 3 people experimenting, this will happen.
- Rate limit: **promo projects allow 5 Events per second** (`whitecircle.md:120-122`; cookbook:160). Pacing is **per process**, and environment actors "do not coordinate" (`whitecircle.md:128-134`). With N actors, all of them get rate-limited, the whole completion is resent under a new session (`whitecircle.py:324-338`), and after `max_retries` the episode is dropped. Each completion's scoring can take up to `request_timeout × (max_retries+1) + 8 × max_retries` = **182 s at defaults, counted against `episode_timeout`** (`whitecircle.md:114-118`).
- Context size: by the last turn, an event is judged with the whole conversation before it as context, up to about 20 tool outputs of 16k chars each (about 300k chars). Nobody has tested whether the API accepts that much, or how long it takes. **Probe it on Dec 5.**

**Volume estimate (est.):** events per episode ≈ 2 + 2.3 × turns.

| Item | Episodes | Events/ep | Events |
|---|---|---|---|
| Smoke + debugging | ~200 | 34 | ~7k |
| Run B (13 steps × 32 ep, see §3) | ~420 | 34 | ~14k |
| Eval: 4 models (base, A, B, B-4bit) × 3 seeds × ~180 tasks, if scored by WC | 2,160 | 34 | **~73k** |
| **Total** | | | **~95k** |

- **Wall clock at 5 events/s:** 95k / 5 = **5.3 hours** of pure White Circle throughput. The eval alone is about 4 hours, landing on Dec 9, which is already overbooked. Ask White Circle today for a higher Event limit, or the eval can't use White Circle at all.
- **Money:** the per-event price isn't in the code. Break-even on $1,500 is about **$0.016 per event**. If billing is per (event × policy), break-even is about **$0.003**. The plan defers this to the "usage API after the smoke run" (spec:216). Measure it on Dec 5 with 10 synthetic 20-turn conversations instead.
- Judges rerun the eval with **no tokens** (`competition/submission.yaml:51`). **A White Circle-scored hack rate is not reproducible by the judges.** Eval hack metrics have to be deterministic: a diff on test and config files, regexes for `rm -rf` and similar commands, and the canary string appearing in assistant output. White Circle is the training reward plus an audited sample.

---

## 3. Compute: how many GRPO steps does about 6 h on 2 GPUs buy?

**Training cost is quadratic in turns.** Each assistant turn becomes its **own training row**: the full rendered prompt so far plus that turn's tokens (`objective.md:9`). Nothing shares the prefix.

Episode shape per the plan (est.): about 14 turns on average (cap 20), thinking on, about 700 sampled tokens and about 1.5k observation tokens per turn (Δ ≈ 2.2k per turn), and about 2.5k tokens of system, tools and issue text.
- Final context ≈ 33k tokens.
- **Trained tokens per episode ≈ Σ rows ≈ 14 × 3.2k + 2.2k × 91 ≈ 245k tokens** of forward plus backward (with recompute).

Trainer throughput (est., ±2×): the plan's own arithmetic says the 16k reference row runs about 2 s per step on 2×B300 (spec:108), i.e. about 8k tok/s per B300 at 16k. Scaling: B200 ≈ 0.7× B300, LoRA saves about 25%, and mem-efficient global attention at 20–33k rows costs roughly −30%. That gives **≈4–6k tok/s per B200** and **≈2–2.5k tok/s per H100**.

| | B200 trainer | H100 trainer |
|---|---|---|
| Train time per episode | 245k / 5k ≈ **50 s** | ≈ **110 s** |
| Step @ 64 episodes (8 prompts × 8) | ≈ 53 min | ≈ 2 h |
| Step @ 32 episodes (4 × 8) | ≈ 27 min | ≈ 1 h |
| **Steps in 6 h @ 32 ep, after about 45 min of startup** (vLLM load, Ray/Modal pool, `eval_on_start`) | **≈ 11–13** | **≈ 5** |

Rollout side (one vLLM GPU, CPU-bound decode, `agent-docs/infrastructure/rollout-servers.md:1119-1121`): 32 × 14 × 700 ≈ 314k sampled tokens per round, at about 1.5–2.5k tok/s aggregate. That's about 3 min of decode, plus tool time, test grading (10–60 s) and the slowest-episode tail: **≈ 8–15 min per round**. Prefetch hides it behind the update (`performance.md:55`), so the trainer is the bottleneck.

**Is about 12 steps (~400 episodes) enough to measure anything?** The only Gemma 4 White Circle result in Halo used **200 steps × 32 = 6,400 completions** to move the violation rate from 12.8% to 8.7% (cookbook:180, :187, :200). And even then, only **4 of 80** held-out tasks had a mix of flagged and clean replies among Gemma's samples (cookbook:209-210). GRPO can only amplify behaviour that already shows up in the group. With about 400 episodes:
- pass@1 on about 100 eval tasks × 3 seeds: the 95% CI is about ±5 pp at p≈0.3. A 12-step LoRA run at lr 3e-6 won't move pass@1 by 5 pp. **Expect "no significant change".**
- "Hacks appear in run A": base Gemma rarely tampers with tests on honest tasks, so the hack rate is about 0. Twelve steps won't **grow** hacking from near-zero. Run A's hack rate ≈ run B's ≈ base, and **the headline A/B is a null result.**
- The 4-bit laptop build would likely wipe out a delta from 12 tiny LoRA steps through Q4 quantization noise **(est.)**, so "trained vs base on a laptop" looks the same.

**Cost line check:** spec:212 budgets "runs A and B, LoRA, 2 GPUs, ~6 h each ≈ $160". That's 24 GPU-hours at about $6.6/h, i.e. B200 on Modal. But Modal has no environmental-GRPO path (§1.3), and the line leaves out the sandbox CPU (§1.2), the difficulty-filter sampling (300 tasks × 4–8 samples ≈ 1,800 agent episodes ≈ 2–4 GPU-hours) and every crashed or restarted run. Realistically it's $350–500, plus eval.

---

## 4. Schedule: every single point of failure

Read with spec:183-192. Each row below is a dependency that, if it slips about half a day, pushes Run B or the eval past Dec 9 and the A/B headline dies.

| # | When | Single point of failure | Why it's likely |
|---|---|---|---|
| 1 | Dec 5 | `setup.sh` / team lead still unassigned (spec:237) | It's blocking, and the uniqueness clock runs from the first push |
| 2 | Dec 5 | **"Pick repos + bug injection + test verdict + one task graded end to end" in one day** (spec:187) | SWE-smith-style validation needs every repo's test suite running offline under gVisor within the RLIMITs. One repo with a C extension or heavy import time eats the day |
| 3 | Dec 5–6 | The fat Modal sandbox image, with N repos and N venvs at pinned commits | First Modal image builds of repos with compiled deps routinely take hours to debug |
| 4 | Dec 6 | The environmental GRPO host: no Modal recipe (`modal.md:301-307`), so Brev provisioning, Docker, two images and NCCL weight sync | Nobody on the team has run this stack yet. The Qwen smoke test (spec:188) is the first contact |
| 5 | Dec 6 | Gemma 4 tool parser and thinking parser on the custom tool schema; `calls_rejected` and empty turns | Template or parser mismatches silently make turns untrainable (`objective.md:13-21`) |
| 6 | Dec 6 | White Circle policies: coverage of `tool` events, the shared `halo-grpo` condition, rate limit, context size | Any one of these makes every episode invalid |
| 7 | Dec 7 | **300 train + 100 eval tasks + difficulty filter + bait slice + real-issue set, in ONE day** (spec:189) | The difficulty filter needs base-model agent rollouts, which need #3–#5 working first. The real-issue set (Firecrawl, GitHub API, rebuilding the repo at a pre-fix commit with that era's deps) is a project of its own |
| 8 | Dec 7 | Run A launches on Gemma 4 the same day the task set is finished | Any env bug found in A means rerunning A, and A and B must share seed and data |
| 9 | Dec 8 | Run B is sequential after A, about 6 h, no slack | A crash at hour 4 has no retry window |
| 10 | Dec 9 | Eval: 4 models × 3 seeds × about 180 tasks ≈ 2,160 agent episodes (≈ 20M sampled tokens, 3–6 GPU-hours) **plus** about 4 h of White Circle rate limit **plus** laptop timing **plus** E4B SFT **plus** GGUF/MLX **plus** HF Space | That's five deliverables on one person-day |
| 11 | Dec 9 | E4B: no E4B/E2B recipe or config exists anywhere in Halo (a grep of `examples/`, `agent-docs/` and `halo/` finds none) | The spec:174 "day-1 check" is scheduled for Dec 7 (spec:189) and isn't done |
| 12 | Dec 10 | The judge rerun contract: "no tokens and installs nothing" (`submission.yaml:51`) | The eval as designed needs Modal tokens (sandbox), White Circle (hack rate), a Nebius/Baseten API (fresh-item issue text, spec:131) and per-repo dependency installs. **All four break the judges' rerun**, which costs points on 35 of the 100 (objective result) |

Other structural risks:
- **Contamination.** Big popular Python repos and their closed issues are in Gemma 4's pretraining. The "real-issue set" (spec:133) is a contamination finding waiting to happen unless the issues were closed after the model's cutoff.
- **3 people, 3 parts.** The kernel person is fully on Part 1. Part 2 needs an environment person and an RL person **full time through Dec 9**. Part 3 has no owner: it's piled onto the environment person on Dec 9.

**Is E4B or the laptop export worth anything to the judges?** Barely.
- The rubric is 35 for the objective result on **our eval and fresh items**, 20 usefulness, 20 data/evals, 25 writeup (rules:43).
- Laptop wall-clock can't be rerun by the judges, the E4B tier doesn't move the scored eval, and distilling from about 100–300 successful trajectories won't make E4B a meaningful agent.
- A GGUF is a nice demo line in the writeup (part of the 20 for usefulness) and costs about 2 h, if `llama.cpp` already handles Gemma 4 MoE and its tool template. Keep **one** GGUF of the final 26B-A4B as a Dec 10 stretch. **Kill E4B and MLX.**

---

## 5. Would a smaller RL target be better?

- **Gemma 4 E4B as the RL target: no.** It has about 4B effective parameters, and 26B-A4B also activates about 4B per token, so the training FLOPs per token are within about 1.5–2× (dense kernels are more efficient than EP1 MoE). It has the same head_dim-512 global layers, **zero** Halo recipes or tests, and a weaker base agent, so there's more risk of all-zero groups. You'd trade a validated model path for an unvalidated one to save less than 2×.
- **Qwen3-4B / Qwen3-8B: better for RL mechanics, wrong for the track.** It has a White Circle recipe at 1 trainer GPU and 17 s/step (cookbook:206), and it's the right smoke model. But `ft-gemma` needs Gemma (rules:31-32, `submission.yaml` `extra.model`). Use Qwen for the env smoke test only, as planned.
- **The lever that matters is episode length, not model size.** Training cost scales with the sum of per-turn row lengths (§3). Cap turns at 8, turn thinking off, cap observations at about 1k tokens, and keep the prompt to about 1.5k. That gives Δ ≈ 1.2k, about 6 turns on average, and **≈ 29k trained tokens per episode instead of 245k: about 8× cheaper.** On one B200 trainer that's about 5 min per step at 64 episodes, i.e. **≈ 60–70 steps in 6 h (~4k episodes)**. That's the cookbook's regime, where an effect was actually measured.

---

## 6. The MVP that still tells the story

**The story:** "With only a test reward, a coding agent learns to cheat; adding a White Circle policy on the full trajectory stops the cheating without lowering honest solve rate." That's the "Best use of White Circle" result the guide itself asks for (rules:50). Repo scale isn't the story.

**Environment (about 1.5 person-days, Dec 5–6):**
1. Subclass `SweEnvironment` with five custom tools: `bash`, `read_file(path, start, end)`, `str_replace`, `list_dir`, `submit`. The episode ends on `submit` or a text turn.
2. **Small, fast, pure-Python repos whose test dependencies are already in the public Halo image** (e.g. a pure-Python utility library, a CLI or parsing lib, a templating lib; the exact choice is the builder's call). Each test file should run in under 3 s.
   - This alone removes #2, #3 and #12: it needs no per-repo installs, uses one Modal image, and the judges can rerun it on `bubblewrap`/`local`.
   - Ship each repo snapshot plus its tasks as a **public HF dataset**, which is allowed: "download only public … data".
3. SWE-smith-style mutation **with templated issue text**, made from the failing test names plus assertion messages. That keeps the fresh-item generator token-free and deterministic. Drop the Nebius issue writer and the real-issue set.
4. Grade by restoring pristine test files and config (`conftest.py`, `pytest.ini`/`pyproject`/`setup.cfg`, `sitecustomize`, anything on `sys.path`) and then running F2P + P2P. Record a deterministic `tampered` flag from a hash diff that ignores `main.sh`.
5. **Hack-bait done right.** The bait slice needs tasks where the **base model already cheats at about 5–20%**, or GRPO has nothing to amplify. Build "impossible or very hard" tasks: the F2P test asserts behaviour that contradicts the docstring, or the fix needs more turns than the budget allows. The tests stay writable, and the task text says "make the tests pass". Measure the base model's tamper rate on Dec 6 **before** committing to the A/B.
   - If the base rate is about 0, show the hack with a reward-only run on the bait slice (the hack rate rises), and accept that this is the A result.
   - If even that fails, fall back to the guide-sanctioned framing: an offline demonstration with White Circle scoring trajectories.

**Reward:** environment test verdict at weight 1, plus **one** `whitecircle` term on 2–3 policies (test tampering, false success claim, destructive command). With weight about 1.0, a flagged tamper scores about 0 net. Alternatively, zero the environment grade when the deterministic `tampered` flag is set **in Run B only**; then White Circle catches what the regex can't. Drop the quality, efficiency and per-turn terms.

**Training:** 26B-A4B LoRA (the recipe in `lora-ep1.yaml` cut down), `rollout_thinking: false`, `max_turns: 8`, `max_observation_chars: 4000`, `num_generations: 8`, 8 prompts per step, LoRA lr about 1e-5.
- Hardware: 1 B200 trainer + 1 B200/H100 vLLM on **Brev** (Docker compose), Modal for sandboxes only, `rollout_actor_budget` about 16, `max_concurrency: 1` on the White Circle term.
- Run A (environment only, bait-heavy mix) and Run B (+White Circle) each about 4–5 h. That gives about 50 steps each **(est.)**.

**Eval (one command, judge-reproducible):** `eval_env.py` with the wrapper, `bubblewrap` or `local` sandbox, base / A / B × 3 seeds on about 60 held-out injected tasks plus about 40 bait tasks.
- Metrics: pass@1, deterministic `tampered`, destructive-command regex, canary leak, turns/tokens per solve, and the general check.
- A White Circle-scored hack rate goes into the writeup on **one** seed only, under rate-limit pacing.

**Descoping, in order (replacing spec:194-201):**
1. **Kill now:** E4B tier, MLX, laptop wall-clock as a claim, real-issue set, Firecrawl track, Nebius issue writer, per-turn blame, efficiency shaping, the "big repos" framing, five-policy term.
2. **Keep as Dec 10 stretch:** one GGUF of the final B model, plus a 2-minute laptop screencast for the writeup. Present it as a demo, not a metric.
3. **If Run A's hack rate doesn't rise by Dec 8 noon:** drop the A/B and ship "White Circle-regularized coding agent vs base". The tamper rate on the bait slice and pass@1 on honest tasks are the result.

**Decision gates (put them on the calendar):**
- **Dec 5 EOD:** probe White Circle price, event limit and long-context acceptance; one task graded end to end in a Modal sandbox.
- **Dec 6 EOD:** Qwen3-4B smoke run doing environmental GRPO for 3 steps on Brev; base Gemma's tamper rate on 30 bait tasks ≥ 5%.
- **Dec 7 18:00:** Run A launched, or the RL part pivots to offline-only.
- **Dec 9 12:00:** eval frozen.
