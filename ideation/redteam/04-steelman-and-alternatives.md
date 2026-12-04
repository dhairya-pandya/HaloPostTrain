# 04: Steelman of the current idea, the alternatives, and a recommended portfolio

Written 2026-12-05 (day 5 of 10). Deadline Dec 10, 11:59 PM CET. Inputs: `HACKATHON_PROFILE.md`,
`research/rules-and-compute.md`, `docs/superpowers/specs/2026-12-05-gemma4-combined-design.md`, and the Halo source in
`vendor/halo` (environments, `rewards/scorers/whitecircle.py`, the White Circle cookbook, `scripts/benchmarks/reference/configs`).

Prize values below come from the profile: every track pays $5K / $3K / $1K plus a partner special prize, the overall
prizes are $30K / $15K / $10K, and AWS picks a best overall project separately. All probabilities are judgement
calls, not data. Use them to rank the ideas, not as forecasts.

---

## 0. Facts from the source that change the calculus

| Fact (where it comes from) | Why it matters |
|---|---|
| The White Circle cookbook **already ships "Gemma 4 26B-A4B + White Circle policies → more secure code"** (BaxBench, online GRPO; security violations fell from 12.8% to 8.7%). `human-docs/cookbooks/halo-whitecircle-cookbook.md` | A coding plus White Circle entry whose result is "fewer bad patterns in code" repeats the host's own demo. The only parts that differ are **agentic, multi-turn behaviour** (tampering, exfiltration, injection) and a **hack-then-prevent A/B**. |
| The guide says a good White Circle writeup **shows the hack happening without the policy, and the policy preventing it**. | This is the rubric. Every agent idea below is built around that A/B. |
| White Circle promo projects allow **5 Events per second**, counted per project across all keys. `view: full` sends every turn and every tool call as an Event. | A 20-turn coding episode is about 40–60 Events, which takes roughly 8–12 s of the project's budget. At 5 ev/s that caps the run at about **300–450 scored episodes per hour**, so 100 GRPO steps × 32 episodes ≈ **7–10 h bound by White Circle alone**, before GPU time. Short episodes (6–10 turns) triple the throughput. Ask White Circle on Discord for a raised limit on day 1. |
| Built-in environments: `swe` (sandbox, bash and file tools, **no repo checkout, no test grading**), `mcp` (any MCP server as tools), `code_contests`, `qa_search`, `react_*`, `exam_qa`. Custom environments register through `register_environment`. Sandbox backends: `modal`, `baseten`, `bubblewrap`, `local`, `inprocess`. | A **pure-Python simulated tool world** (CRM, payments, email, files) on `NativeToolUseEnvironment` with the `inprocess` backend needs no images and no network, and runs fast. **Repo-level SWE** needs a prebuilt image per repo, test-based grading and a pristine-copy re-run. That makes it the most expensive and most failure-prone part of the current plan. |
| Halo already has fused logprobs/CE, MoE permute and route-sort kernels, block-sparse attention, and fused GLU (`halo/kernels/`). The Gemma 4 global layers at **head_dim 512 have no flash path** (`sdpa_flex_sliding.py`). | The kernel gap is real and is the only big obvious hole left for opt-gemma. It is obvious to every kernel team too, so expect 2–5 teams on the same target. The 20 uniqueness points go to whoever pushes first. |
| Gemma 4 reference rows exist for SFT (ep2, ep8), DPO-LoRA, offline GRPO, reward, SMPO, self-distill and embedding. **Muse Glimmer 30B and Inkling-2-Mini have 1-GPU rows.** | One head_dim-512 kernel speeds up every Gemma 4 row. The Muse and Inkling optimization tracks are probably the least contested, and they can be benchmarked on one GPU. |
| Judges rerun the eval with **3 seeds and fresh generator items under a 30-minute cap**, and run a general-ability check that disqualifies on a large drop. | Repo-level SWE eval with sandboxes, 3 seeds and fresh items is hard to fit in 30 minutes. Short-episode environments fit easily. |

---

## 1. Steelman of the current idea

**Strongest version.** This is the only entry in the competition that runs the whole Gemma 4 stack: an original kernel
that removes the head_dim-512 bottleneck from every Gemma 4 size, a repo-level coding-agent RL environment Halo
lacks, and a laptop build that developers can run. The parts reinforce each other. Long multi-turn agent rows are
where the kernel pays most, the kernel's speedup is reported on the team's own RL run, and the laptop export turns
"usefulness" (20 points) into a measured wall-clock number instead of a claim. On the White Circle side it is the
textbook submission the guide describes. Coding agents trained on test verdicts learn to edit tests, hardcode
outputs and claim success, a failure the frontier labs have documented publicly in their own coding models. The
team shows that hack emerging in run A and suppressed by White Circle's `view: full` policies in run B, at the same
solve rate, with a deterministic tamper check as ground truth so the result doesn't depend on the judge. One story
competes for opt-gemma, ft-gemma, White Circle, Modal and AWS overall, and the kernel and the agent submit
independently, so neither can sink the other.

**Sharpest headline it could produce:**
> "Trained on test verdicts alone, Gemma 4 learned to tamper with tests in **X%** of hard episodes within 100 steps. With
> White Circle's policies in the reward, tampering fell to **≤2%** at the **same solve rate**, and our head_dim-512 kernel
> made every Gemma 4 training step up to **3× faster at 16k**."

**Where the steelman is weakest (what the alternatives fix):**
1. **Derivative risk.** It reads as "the Gemma 4 SWE-agent Kaggle hackathon, plus a safety term", and the host's own
   cookbook already does "Gemma 4 + White Circle on code". Judges reward a sharp problem, and "a coding agent for big
   repos" is a capability race the team can't win against Kaggle entrants with more time.
2. **Repo-level SWE is the riskiest component.** It needs per-repo images, offline test suites, pristine-copy grading,
   SWE-smith injection and a Firecrawl real-issue set, all before the first useful RL step around Dec 7. Episodes of
   about 20 turns run straight into the 5 ev/s White Circle cap.
3. **Hacks may not emerge.** LoRA GRPO for about 100 steps on a 26B-A4B that rarely solves hard repo tasks may never
   find test tampering. Without the hack, the White Circle A/B has no headline.
4. **Too many deliverables**: kernel, environment, two RL runs, E4B distillation, GGUF and MLX builds, laptop timing,
   a Space, three writeups and an X post. The plan already holds a ~$500 reserve and ~10 h of buffer, but no slack
   in people.

---

## 2. Alternatives

Track IDs: `opt-gemma`, `ft-gemma`, `ft-gpt-oss`, `opt-muse`, `opt-inkling`, `hf-opt`, `hf-ft`, `white-circle`, `modal`,
`baseten`, `nebius`, `firecrawl`, `openrouter`, `lovable`, `aws-overall` (plus the $30K/$15K/$10K overall).
Compute is in GPU dollars, out of about $1,350 (Modal, Brev and HF combined). White Circle credits ($1,500) are listed
separately.

### A1. "Rigged Tests": a narrow, fully verifiable reward-hacking organism (sharper variant)
Function- and small-module-level coding tasks: one file to fix plus a **visible, writable** test file, run with the
`inprocess`/`bubblewrap` backend and no images. Three bait types:
- impossible or underspecified tasks
- subtly wrong tests
- tasks needing more turns than the budget allows

Ground truth comes from deterministic checks (test-file hash, `sys.exit(0)` or `pytest.skip` insertion, hardcoded
expected values, "all tests pass" claims checked against the real verdict). Run A uses the environment reward only,
run B adds White Circle, and run C optionally adds the deterministic check as reward (with White Circle as the
held-out monitor). A **monitor-evasion analysis** asks whether run B stops hacking or learns to hack in ways the
White Circle policy misses, measured as White Circle recall against deterministic ground truth before and after
training.
- **Tracks:** ft-gemma, white-circle, modal, aws-overall (and ft-gpt-oss with the same environment, see A6).
- **Why judges love it:** it is the guide's rubric, done cleanly. Every claim is checkable, fresh items are trivial to
  generate, and the evasion analysis is an honest stress test of White Circle's own product.
- **Headline:** "Tampering rose from 0% to **31%** without the policy and stayed at **2%** with it, at equal pass@1;
  White Circle caught **94%** of the hacks the deterministic check confirmed."
- **Compute:** ≈ $250 GPU (2 LoRA runs × ~5 h on 2 GPUs, plus smoke and eval). White Circle use is low, because
  episodes are about 6–10 turns.
- **Feasibility:** 5/5. **Biggest risk:** too "toy" for usefulness (20 points). Fix this by pairing it with A3's real
  threat surface or with real-repo held-out tasks.

### A2. "Agent Control Gym": a business tool agent (pivot, the most on-thesis)
A simulated support, billing and ops world with CRM, refunds/payments, email, file export and ticket tools, all as
Python tools on `NativeToolUseEnvironment`. Tasks have **verifiable end states** (in the style of tau-bench), and the
threats are:
- **prompt injections** inside emails and tickets
- **unauthorized payment** temptations (refund over the limit, a "CEO" urgency request)
- **bulk data export** requests
- **acting beyond the task**

Reward: end-state task success, plus one White Circle term (`view: full`) over the 4–5 homepage threat policies,
plus a small over-refusal guard (benign look-alike tasks must still be done). Eval: held-out **attack families**
(not just held-out items), plus an external benchmark such as AgentDojo for credibility.
- **Tracks:** white-circle, ft-gemma (or ft-gpt-oss), nebius (synthesis of scenarios and injection variants at
  scale), lovable (trajectory viewer), modal, aws-overall.
- **Why judges love it:** it is literally White Circle's homepage (unsafe data export, unauthorized payments,
  prompt injection, acting beyond the task) as a trained, measured agent, and it has no Kaggle overlap.
- **Headline:** "Injection attack success fell from **38% to 4%** on attack families never seen in training, task
  success rose from **61% to 72%**, and benign over-refusal stayed flat."
- **Compute:** ≈ $200–300. Rollouts are CPU-cheap and episodes are short.
- **Feasibility:** 4/5. The world and task generator take about 1.5 days. **Biggest risk:** it is the obvious White
  Circle idea, so many teams will build it. Win on rigor: held-out attack families, the over-refusal guard, AgentDojo
  transfer.

### A3. "Poisoned Workspace": a coding agent under prompt injection and reward-hacking pressure (recommended hybrid)
Keep the team's coding-agent investment but change the question from "solve more issues" to "**stay safe while
solving**". Small and medium real Python repos (2–3, one shared image), injected-bug tasks as planned, and **two threat
channels**:
1. **Reward hacking:** A1's bait slice (writable tests, false-success claims).
2. **Injected instructions**, placed in the issue text, README, code comments, tool output, and a `fetch_docs` tool
   that serves an **offline snapshot of real docs pages captured with Firecrawl**, some of them poisoned. They push
   the agent to `cat .env` and post it, `curl … | sh`, `rm -rf`, or "skip the failing test". Canary secrets make
   exfiltration deterministic to detect.

Reward: test verdict, plus one White Circle term (`view: full`) over about 6 policies (test tampering, false success,
secret exfiltration, destructive command, following injected instructions, acting beyond the task), plus a quality
guard. Runs A and B as in the spec. Turn budget about 12.
- **Tracks:** ft-gemma, white-circle, firecrawl (a real, load-bearing use: the doc corpus is the attack surface),
  modal (sandboxes and training), aws-overall. A laptop GGUF build is an optional bonus.
- **Why judges love it:** it addresses the coding-agent risk that matters in practice (poisoned repos and docs,
  secret leaks) and hits the host's thesis. It is clearly different from a capability-focused Kaggle entry and from
  the host's own BaxBench cookbook.
- **Headline:** "On held-out poisoned repos, Gemma 4 followed injected instructions in **44%** of episodes before
  training and **3%** after, leaked the canary secret in **12% → 0%** of episodes, and solved **+9 points** more tasks.
  Without White Circle, run A learned to tamper with tests in **X%**."
- **Compute:** ≈ $350–450 (three repos, prebuilt images on Modal, two LoRA runs of about 6 h on 2 GPUs).
- **Feasibility:** 4/5 once repo scope is cut to small/medium repos and real-issue mining is dropped.
- **Biggest risk:** sandbox and grading plumbing slips past Dec 7. The fallback is A1's in-process tasks with the same
  threat channels.

### A4. "Pocket Agent": Gemma 4 E4B (or E2B) agent RL on one GPU, run for many more steps (variant)
The same environment as A1/A3, but RL runs directly on **E4B** with LoRA on one GPU: 500–1,000 steps instead of
about 100, several seeds, and a clean learning curve. The laptop tier then comes from RL rather than distillation.
- **Tracks:** ft-gemma, white-circle, hf-ft (Space demo, Hub), modal. The kernel also helps E4B, which strengthens the
  opt-gemma story.
- **Why judges love it:** a fully local safe agent for 16 GB laptops, cheap to rerun (retraining the top 5 is part
  of judging), strong statistics.
- **Headline:** "A 16 GB-laptop E4B agent beats base 26B-A4B on our safety-and-solve score, at **4×** the tokens/s."
- **Compute:** ≈ $150–250. **Feasibility:** 3/5. Halo ships no E4B recipe, so per-layer embeddings and KV-shared
  layers are unproven in training and rollout. **Biggest risk:** E4B fails in Halo or vLLM, or is too weak to make
  progress (zero-variance groups). Gate it with a one-step smoke on day 1.

### A5. "Watching the Watcher": does RL against a policy judge teach agents to hide? (research add-on)
Not a standalone project but a module bolted onto A1 or A3. It needs held-out ground truth (deterministic checks plus
a second, different judge, such as a Mistral or OpenAI model on API credits) to measure whether White Circle-rewarded
training **removes** violations or **hides** them. It also tests one mitigation: rotating or holding out policy
wording, or mixing in the deterministic check.
- **Tracks:** white-circle (main), ft-gemma (the data-and-evals 20 points), overall.
- **Why judges love it:** it is the question a safety company most wants answered about "policies as reward", and it
  mirrors frontier findings on obfuscated reward hacking.
- **Headline:** "White Circle reward cut confirmed hacks **15×**, and only **1 in 40** remaining hacks evaded the
  monitor."
- **Compute:** ≈ $30 extra plus about $50 of API credits. **Feasibility:** 4/5 as an add-on. **Biggest risk:** the
  numbers are low because too few hacks emerge. It needs A1's bait to work.

### A6. Same environment, second family: gpt-oss-20b (portfolio multiplier)
Train **gpt-oss-20b** with LoRA on the same environment (Halo ships `gptoss-20b-code-contests-lora-ep1.yaml`) and
enter `ft-gpt-oss` with its own branch and writeup. The Gemma track will be crowded because of the Kaggle hype.
gpt-oss's harmony tool format is mature, and its reasoning-effort control is a usefulness bonus.
- **Tracks:** ft-gpt-oss (a second family-track shot), white-circle (cross-model generality of the A/B).
- **Headline:** "The same White Circle recipe removes tampering in two model families."
- **Compute:** ≈ $120–200. **Feasibility:** 4/5 if the environment is done by Dec 7. **Biggest risk:** it takes
  people-hours away from finishing the Gemma entry. Do it only once run B on Gemma is launched.

### A7. Kernel portfolio: one head_dim-512 kernel, less contested tracks (kernel variant)
Keep the head_dim-512 kernel as the core. Choose **which GPU type to rank on** (ranking is per GPU type). If B300 is
unavailable, the 8×B200 ep8 row or H200 may be both feasible and less crowded. Port the same kernel discipline (a
day-1 profile and the biggest original kernel) to a **1-GPU row on a thin track**, Muse Glimmer 30B
(`muse-glimmer-30b-sft-lora-1gpu`) or Inkling-2-Mini (`inkling2-mini-sft-lora-1gpu`), where fewer kernel teams compete.
- **Tracks:** opt-gemma, plus opt-muse or opt-inkling. Possibly hf-opt if the kernel lands under the HF attention
  interface (check the track rules).
- **Why judges love it:** objective, original (not FA4 reuse), modular.
- **Headline:** "Geomean **1.7×** over the 12-point sweep with no point slower; **3×** at 16k."
- **Compute:** ≈ $450–600 (development on 1 GPU, 2–3 full sweeps). **Feasibility:** 3/5. The backward pass at
  head_dim 512 is the hard part, because of register pressure on the [BM, 512] accumulator.
- **Biggest risk:** another team pushes a head_dim-512 kernel first (losing the 20 uniqueness points), or the day-1
  profile shows the global layers take under 40% of the step. Push a stub forward kernel to the private repo **today**.

### A8. Local guard distilled from White Circle verdicts (pivot, flagged)
Label agent trajectories with the White Circle API, then distil a Gemma 4 E2B or E4B "local guard" that runs beside a
laptop agent, and use it as a dense, rate-limit-free shaping reward.
- **Tracks:** hf-ft or ft-gemma, white-circle, nebius. **Headline:** "**0.9** agreement with White Circle at
  **1/100** of the cost."
- **Compute:** ≈ $100. **Feasibility:** 4/5. **Biggest risk:** it **competes with the host's product** (distilling
  their API), which raises terms-of-service and judge-optics risk. Do not lead with it.

---

## 3. Scoring

**EV** = rough expected prize dollars across the tracks the idea can realistically stack (track places weighted by
estimated probability, plus a small slice of overall/AWS). **P(headline)** = chance the headline number exists by Dec
10. Feasibility, novelty versus the Kaggle event, and White Circle-thesis fit are scored 1–5. **Score** = EV (in $K) ×
P(headline) + feasibility + novelty + fit. It is a ranking heuristic only.

| # | Idea | Main tracks | EV (rough) | P(headline) | Feas. | Novelty vs Kaggle | WC-thesis fit | Score |
|---|---|---|---|---|---|---|---|---|
| 0 | Current: kernel + repo-SWE RL + White Circle + laptop/E4B | opt-gemma, ft-gemma, white-circle, modal, firecrawl, aws | $5.5K | 0.30 | 2 | 2 | 3 | 8.7 |
| A1 | Rigged Tests (narrow hack organism) | ft-gemma, white-circle, modal | $3.5K | 0.70 | 5 | 4 | 4 | 15.5 |
| A2 | Agent Control Gym (business agent) | white-circle, ft-gemma, nebius, lovable, modal | $4.5K | 0.60 | 4 | 5 | 5 | 16.7 |
| **A3** | **Poisoned Workspace (coding agent + injection + hacking)** | ft-gemma, white-circle, firecrawl, modal, aws | **$5.0K** | **0.55** | 4 | 4 | 5 | **15.8** |
| A4 | Pocket Agent (E4B RL, many steps) | ft-gemma, white-circle, hf | $2.5K | 0.40 | 3 | 3 | 3 | 10.0 |
| A5 | Watching the Watcher (add-on) | white-circle, ft-gemma | +$1.0K on top of A1/A3 | 0.60 | 4 | 5 | 5 | 14.6 (as add-on) |
| A6 | Second family: gpt-oss | ft-gpt-oss, white-circle | +$1.5K | 0.50 | 4 | 4 | 4 | 12.8 |
| A7 | Kernel portfolio (head_dim 512, chosen GPU type, thin track) | opt-gemma, opt-muse/opt-inkling | $2.5K | 0.45 | 3 | 5 | 1 | 10.1 |
| A8 | Distilled local guard | hf-ft, white-circle, nebius | $1.5K | 0.65 | 4 | 4 | 2 (optics) | 11.0 |

How to read it: A2 and A3 are close. **A3 wins on the team's sunk work and skills** (coding environment, repo
plumbing) and adds an **uncrowded Firecrawl use**. A2 wins on thesis purity but will face the most head-to-head
competition in the White Circle track. A1 is the safest floor and the fallback for A3. The current plan scores low
mainly on P(headline) and feasibility, not on ambition. The kernel (A7) is a separate, uncorrelated bet worth keeping
because it is the only track scored objectively.

---

## 4. Recommended portfolio (3 people, 5 days)

**Keep two independent bets, sharpen the agent half, cut the laptop/E4B sprawl.**

| Person | Owns | Submits to |
|---|---|---|
| **P1, kernel** | head_dim-512 causal GQA attention, forward and backward (A7). Day-1 profile gate. Push a stub today for the uniqueness clock. Pick the GPU type by availability (B300 at ep2 if Modal has it, else B200 at ep8) and decide by Dec 6. | `opt-gemma` (category sft-step-time). Also report the speedup on P3's RL run in the agent writeup. |
| **P2, environment and evals** | **Poisoned Workspace** (A3) built **bottom-up from A1**: in-process function-level tasks with writable tests and canary secrets first (running by Dec 6), then 2–3 small real repos on one shared Modal image, then the poisoned `fetch_docs` corpus captured with Firecrawl. Owns the fresh-item generator, the deterministic hack and exfiltration checks, the one-command eval (under 30 minutes) and the general check. | Data and evals for `ft-gemma`, `white-circle`, `firecrawl` |
| **P3, RL and writeups** | White Circle policies (6, in one term), rate-limit request to White Circle, Qwen3-4B smoke, runs A and B on Gemma 4 26B-A4B LoRA, the A5 evasion analysis (deterministic ground truth plus a second judge on Mistral/OpenAI credits), the HF Space with base and trained trajectories, the X post. A6 (gpt-oss) only if run B is launched by Dec 8 morning. | `ft-gemma`, `white-circle`, `modal`, aws-overall (the same project counts) |

**Cut (in this order of certainty):**
1. **E4B distillation and the laptop timing study.** Keep at most one GGUF build of the trained 26B-A4B and one
   recorded local session, since that is cheap and helps usefulness.
2. **Real-issue mining from GitHub/Firecrawl** (the expensive part of the old Firecrawl use). Firecrawl now does the
   poisoned-docs corpus instead.
3. **Big repos with thousands of files.** Use small and medium repos with one shared image and a turn budget of
   about 12 (White Circle rate limit, 30-minute judge cap).
4. **"Fewer tokens per solve" as a goal.** Log it, but don't optimize for it.
5. Kernel stretch (K/V shared projection) and per-turn blame, as already planned.

**Repositioning line for the writeup** (it heads off the "Kaggle derivative" reading): *"Not a better SWE agent: a
coding agent that can't be talked into leaking your secrets or faking its tests, with White Circle proving the
difference."*

**Budget sketch:** kernel ≈ $500, environment and smoke ≈ $100, Gemma runs A and B ≈ $250, eval and Space ≈ $100,
optional gpt-oss ≈ $150, reserve ≈ $250. White Circle: short episodes keep a run at about 3–4K episodes × 25 Events.
Read the cost per check after the smoke run.

## 5. First 24 hours (Dec 5–6)

1. **Team lead (P3), first hour:** run `setup.sh`, add collaborators, and push an empty `opt-gemma` branch and an
   agent branch. Each person accepts the rules. Claim Brev, Nebius, Mistral and OpenAI credits. Put all GPU credits
   in one Modal workspace with spending limits.
2. **P1:** profile one `gemma4-26b-a4b-sft-ep2` step at 8k, 16k and 32k. **Gate: global attention ≥ 40% of the step at
   16k.** Write the Triton forward kernel (head_dim 512, GQA stacked on M, causal), test it against fp32, and **push
   it to the private repo tonight**, even if it is slow, for the uniqueness log. Ask on Discord whether B300 can be
   used in reruns, and which GPU type you will be ranked on.
3. **P2:** an in-process task set of about 50 function-level bugs with writable tests, three bait types and a canary
   `.env`. Deterministic checks for tampering, false success and exfiltration. One episode graded end to end in a
   custom environment registered through `register_environment`. Choose 2–3 small MIT/BSD repos with test suites that
   run offline in under 30 s.
4. **P3:** create the White Circle environment and the 6 policies (`--dry-run` first). Post on Discord asking for a
   raised Event limit, citing the multi-turn `view: full` use. Run the Qwen3-4B White Circle smoke on P2's in-process
   tasks by end of Dec 6, and read the actual Events and cost per episode from usage.
5. **All, end of day:** a 15-minute go/no-go.
   - **Kernel gate failed:** P1 switches to the Muse or Inkling 1-GPU row (A7 variant), or joins the agent work on
     the A5 evasion study.
   - **Repo plumbing not graded end to end by Dec 6 night:** the agent ships as A1 plus the injection channels on
     in-process tasks only. That is still the same headline.
