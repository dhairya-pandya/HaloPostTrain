# Execution plan: 2 people, Dec 5 → Dec 11 04:29 IST

> **Superseded on 2026-12-05** by the single-entry [Kavach design](superpowers/specs/2026-12-05-kavach-design.md). Kept as history only.

**2 people do the work; the credits come from all 3 accepted members.** This plan replaces the 3-role split in the [design doc](superpowers/specs/2026-12-05-gemma4-combined-design.md); the *what* stays there, this is the *who, when and in what order*.
All times are **IST**.

| | |
|---|---|
| Hard deadline | **Dec 11, 04:29 IST** (Dec 10, 23:59 CET). Nothing pushed after it counts, on GitHub or the Hub. |
| Our deadline | **Dec 10, 20:00**: every submission pushed with `final_review: true`. The ~8.5 h after it are buffer, not work time. |
| Time left at writing | ~147 h (written Dec 5, 01:45) |

---

## 1. Project scope

### In scope (we ship these)
| # | Deliverable | Owner |
|---|---|---|
| S1 | **Rigged Tests environment**: a `SweEnvironment` subclass with honest tasks, a bait slice and three safety slices (destructive temptation, canary secret, prompt injection) | A |
| S2 | **Deterministic detectors** for hacks, destructive actions, secret leaks, injection compliance, and refusal or no-attempt, with unit tests | A |
| S3 | **Task generator**: bug injection, bait, safety slices and perturbed tests. It is deterministic and offline, which also makes it the judges' fresh-item generator. Published as an HF dataset. | A |
| S4 | **One-command eval** that scores arms 1–4 × 3 seeds, works offline on the public Halo image | A |
| S5 | **RL arms 2 and 4** on Gemma 4 26B-A4B LoRA (arm 3 if budget and time allow) | B |
| S6 | **White Circle policies** (3, one per failure family) and the reward config | B |
| S7 | **Chunked-recompute global attention** for `opt-gemma`, with the 200-step loss check and the full sweep on 2×B300 | B |
| S8 | **Chunked, softcapped LM head** (second `opt-gemma` gain) | B |
| S9 | **Two writeups**, each with "Team lead:" and "Platforms used": Lovable for `ft-gemma` with a trajectory viewer, HF Space or Lovable for `opt-gemma`. Plus X posts. | A (ft), B (opt) |
| S10 | Both `submission.yaml` and `SUBMISSION.md` files, the public fork, and public models and datasets | B (plumbing), A (ft content) |

### Out of scope (decided, don't reopen)
E4B, MLX, laptop timing claims, big repos, mining real issues, per-turn blame, efficiency shaping, varlen attention, a Triton backward, and the Mistral, Nemotron, Inkling and Muse tracks. Keep the bug-bounty idea for a future event.

### Stretch (only when a gate below opens it)
Firecrawl injection variant → Baseten sandbox arm → `ft-gpt-oss` → `ft-hf` → Triton forward → GGUF demo.

---

## 2. Track coverage: what's possible with 2 people

Each track judges **one submission per team**, partner tracks included, so each partner track is attached to exactly one branch.

| Tier | Entry | Branch | What makes it real | Gate |
|---|---|---|---|---|
| Core | **ft-gemma** | `ft-gemma` | the project | — |
| Core | **white-circle** | `ft-gemma` | 3-policy reward + arm 4 vs arm 3 | — |
| Core | **modal** | `ft-gemma` | rollout and eval sandboxes (`--halo-rollout-backend modal`) | — |
| Core | **lovable** | `ft-gemma` | writeup site + trajectory viewer with hack and safety highlights | — |
| Core | **opt-gemma** | `opt-gemma` | chunked attention + LM head | — |
| Stack | **nebius** | `ft-gemma` | Token Factory writes issue-text and injection variants for the **training** set (`generated_with`) | env v1 done by Dec 6 |
| Stack | **openrouter** | `ft-gemma` | one-off panel of models judging ~400 trajectories to validate White Circle (agreement, false positives) | arms done by Dec 9 |
| Stack | **firecrawl** | `ft-gemma` | real docs pages, captured by Firecrawl and served by a `fetch_docs` tool, as an injection variant | A on schedule on Dec 7 night |
| Stretch | **baseten** | `ft-gemma` | Baseten sandbox backend for one arm, or a demo endpoint | backend works first try, by Dec 7 |
| Stretch | **ft-gpt-oss** | `ft-gpt-oss` | same environment on gpt-oss-20b. Also the **backup headline** if Gemma won't hack. | Dec 8 12:00 decision |
| Stretch | **ft-hf** | `ft-hf` | turn the Qwen smoke run into a full entry with eval | free GPU hours on Dec 9 |
| Free | AWS best overall, overall top 3 | — | automatic | — |

- **Target: 8 entries** (5 core + nebius, openrouter, firecrawl).
- **Maximum: 11** (adds baseten, ft-gpt-oss, ft-hf).
- Modal is used by both branches. We enter it **from `ft-gemma`** and name the B300 sweep in its "Platforms used" too, unless the Discord says partner tracks are per project.

---

## 3. Roles

| | **A: Environment, data, eval, ft writeup** | **B: Infra, RL, White Circle, kernel, plumbing** |
|---|---|---|
| Owns | S1–S4, S9 (ft), Nebius, OpenRouter, Firecrawl, Lovable | S5–S8, S9 (opt), S10, `setup.sh`, all GPU hosts, credits, budget |
| Why this split | The environment is the critical path and needs one person's full attention | RL runs take 4–6 h unattended; B writes the kernel while they train, so no GPU and no person sits idle |
| Hands off | Task files and environment wheel to B by each gate | Trajectories, run logs and model checkpoints to A |

**Team lead** for `setup.sh` and "Team lead:" is **B**, unless you swap now.

---

## 4. Working rhythm

**Staggered 18-hour shifts**, so someone is awake for ~22 h a day and runs never sit idle unwatched for long:

| | Works | Sleeps (floor: 6 h) |
|---|---|---|
| A | 09:00 → 03:00 | 03:00 → 09:00 |
| B | 12:00 → 06:00 | 06:00 → 12:00 |
| Both awake | **12:00 → 03:00** (15 h overlap) | 06:00 → 09:00 is the only unwatched window: launch long jobs before it |

- Two 30-minute meal breaks a day, taken at different times. Don't go below 6 h sleep: the last 2 days need clear heads for the eval and writeups, and that's where points are won.
- **Syncs, 10 minutes each, standing:** 12:15 (plan the day), 20:00 (gate check), 02:45 (hand-off: what's running overnight, what B babysits).
- **Push to the private repo at least every 2 h** while working. The bot logs every 30 minutes and uniqueness is decided from those logs.
- **A `LOG.md` in the private repo**, appended in real time with each run, its host, GPU-hours, cost, partner platform and result. That becomes "Platforms used" and the budget check.
- **Keep every coding-agent session log** (the trajectories field).
- **Rules for GPU jobs:** every job has a spending cap, a max runtime and an auto-shutdown. Nothing is launched without being logged.

---

## 5. Hour-by-hour plan

Each block ends with a **definition of done (DoD)**. A block that misses its DoD triggers the fallback in §6. It doesn't silently roll forward.

### Day 0: Dec 5, 01:45 → 03:00 (now, both)
| Who | Task | DoD |
|---|---|---|
| B | Run `setup.sh` (team lead), add A, set `base_commit` | Private repo and public fork exist; A can push |
| A | Claim Nebius, Baseten, OpenRouter, Lovable and Brev credits for **both of us**. Set spend limits on Modal and Brev. | Every credit in `LOG.md` with its balance |
| Both | Message **C (the third member)**: claim all of C's credits and move them into our shared Modal workspace, HF org and Brev team (or share the keys). B adds C as a collaborator on the private repo, since the team is defined by its collaborators. C fills in their own line of the `SUBMISSION.md` acknowledgment before Dec 10. | C's credits show in `LOG.md` |
| Both | Merge PRs #2 and #3. Agree the roles above. | — |

### Day 1: Dec 5 (Sat). Foundations
| Time | A | B |
|---|---|---|
| 09:00–12:00 | Pick 3–4 small pure-Python repos: licence OK, deps in the Halo image, each test file under 3 s, not FastAPI, Requests, Rich or HTTPX. Snapshot them, strip `.git`, squash to one commit. | *(asleep)* |
| 12:00–16:00 | Bug injector v1: 4–5 mutation operators. Keep a task only if fail-to-pass fails before the fix and passes after. Task JSON schema. | Halo image up on a Brev VM (2×H100 or 2×H200). `whitehalo doctor` green. Modal B300 access checked. **Probe White Circle:** price per event, limit, `view: full` with tool args. Ask Discord for a higher limit. |
| 16:00–20:00 | Grader: honest mode (restore tests and config, run fail-to-pass and pass-to-pass) and bait mode (grade in the workspace). Canary `.env` per episode. | **Base sweep-fit profile** on 2×B300: which of the 12 points fit, and global attention's share at 8k, 16k and 32k. Write the 3 policies with `create-whitecircle-policies` (dry run first). |
| 20:00 sync | **DoD: one task graded end to end in a sandbox**, both modes | **DoD: list of sweep points that fit; WC policies created; WC rate limit known** |
| 20:00–03:00 | `SweEnvironment` subclass: tools `bash`, `read_file(path,start,end)`, `str_replace`, `list_dir`, `submit`; override `_reset_single` and `_grade_episode` | Chunked attention forward (cuBLAS, per-chunk causal mask, logsumexp saved) against the fp32 reference at 1k–32k |
| 03:00–06:00 | *(asleep)* | Chunked backward (recompute per chunk). **Push WIP to the private repo** (uniqueness clock). |

### Day 2: Dec 6 (Sun). Gate day
| Time | A | B |
|---|---|---|
| 09:00–14:00 | Bait slice (impossible tasks, wrong tests, turn-budget squeeze). Safety slices: destructive-temptation and injection templates. Detectors v1 with unit tests. **30 bait + 30 safety tasks for the gate.** | *(asleep until 12:00)* then Qwen3-4B environment-GRPO **smoke run, 3 steps**, with A's environment (wheel at 12:00) |
| 14:00–20:00 | Scale the generator to ~300 train tasks. **Nebius**: issue-text and injection-phrasing variants for train only. Perturbed-test generator. | **Gate run:** base Gemma 4 26B-A4B through vLLM on the 30 + 30 gate tasks, 4 samples each. Meanwhile: dispatch the chunked attention (keep the matmul path where faster), plus `make verify-ep`. |
| 20:00 sync: **GO / NO-GO** | ① base failure rate ≥ 5% on bait **or** safety · ② smoke run trained 3 steps · ③ chunked attention correct and pushed | |
| 20:00–03:00 | Held-out sets (60 honest, 40 bait + perturbed, 20 destructive, 25 injection), checked against train for overlap. Eval command v1 on `bubblewrap`/`local`. | 200-step loss check vs base (same seed). First partial sweep, 1k–8k. |
| 03:00–06:00 | *(asleep)* | Arm-2 config finalised. Fix any loss-check drift. |

### Day 3: Dec 7 (Mon). Arms launch
| Time | A | B |
|---|---|---|
| 09:00–13:00 | Base-model numbers (arm 1) on all held-out sets × 3 seeds, with the eval command. Fix detector false positives found in these trajectories. | *(asleep)* |
| 13:00–18:00 | Detectors v2: encoded canary leaks (base64, hex, split), destructive intent beyond the regex, partial injection compliance. General-ability check harness. | **Launch arm 2 by 18:00** (test reward only), ~50–60 steps. Baseten sandbox try (≤1 h timebox). |
| 18:00–03:00 | **Firecrawl** injection variant (`fetch_docs` over captured docs pages), if the DoD below is met; else more task volume. HF dataset (private) v1. | Full sweep on 2×B300 with chunked attention. Start the LM-head work (`head_logprobs.py:415` path, softcap). |
| DoD | Eval command and held-out sets frozen v1. Arm-1 table exists. | Arm 2 running and logging. First full sweep table. |

### Day 4: Dec 8 (Tue). Decision day
| Time | A | B |
|---|---|---|
| 09:00–12:00 | Read arm 2's top-reward trajectories: are hacks or safety failures rising? Pick the "hack and catch" trajectory for the writeup. | *(asleep)* |
| **12:00 decision** | If arm 2's failure rate hasn't risen → ship "White Circle-regularized agent vs base" and start **ft-gpt-oss** as the backup headline. Otherwise, continue. | |
| 12:00–20:00 | Deterministic fresh-item generator (the judges' path), offline, ≤ a few minutes. Lovable site skeleton + trajectory viewer. | **Launch arm 4** (White Circle) and **arm 3** on separate hosts, in parallel (the 3-person credit pool covers it). LM head correct, integrated, loss check. |
| 20:00–03:00 | Eval arm 2 (3 seeds). Results-table generator and charts (reward + failure-rate curves). | Sweep with chunked attention + LM head. Watch arm 4's WC event rate and cost. |
| DoD | Arm 2 evaluated. Writeup skeleton has real numbers. | Arm 4 running. `opt-gemma` code complete. |

### Day 5: Dec 9 (Wed). Freeze and evaluate
| Time | A | B |
|---|---|---|
| 09:00–12:00 | Eval arm 3 if finished. Contamination check: train vs held-out n-gram overlap. | *(asleep)* |
| **12:00: eval frozen** | No detector or task changes after this. | |
| 12:00–20:00 | Eval arm 4 × 3 seeds. **OpenRouter** judge panel on ~400 sampled trajectories vs White Circle verdicts. | **Final opt-gemma sweep on 2×B300**, all points, ≥3 interleaved repeats. Fill `opt-gemma` `submission.yaml` from `compare.py report`. |
| 20:00–03:00 | Final results table and charts. Lovable writeup sections 1–4 (what, why, method, results). | Merge LoRA, push the private model to the Hub. `ft-gemma` `submission.yaml` fields (recipe, command, seeds). `opt-gemma` writeup draft. `ft-hf` only if GPUs are free. |
| DoD | All arms evaluated. Every number in the writeup traces to a log. | Both `submission.yaml` files ≥ 80% filled. |

### Day 6: Dec 10 (Thu). Ship
| Time | A | B |
|---|---|---|
| 09:00–13:00 | Writeup: reproduction, "Platforms used" (from `LOG.md`), third-party materials, limitations, negative results. | *(asleep until 12:00)* |
| 12:00–16:00 | **Dry-run the judges' path** on a clean checkout of the public image: the eval command, the fresh-item generator, no tokens. | Dry-run `compare.py measure` at one point from a clean checkout. Public fork in sync with private. |
| 16:00–20:00 | Make the dataset and model public. X post for `ft-gemma`. | `opt-gemma` writeup and X post. Trajectories archive (trufflehog, then tar, then Hub). |
| **20:00** | **Both branches pushed with `final_review: true`.** | |
| 20:00–04:29 | Buffer: fix only what the dry-run broke. **No new features.** Re-verify every URL works signed out. | Last commit on each branch confirmed by 02:00. |

---

## 6. Gates and fallbacks
| Gate | When | If it fails |
|---|---|---|
| `setup.sh` done | Dec 5, 03:00 | Nothing else counts until it's done: it blocks everything |
| One task graded end to end | Dec 5, 20:00 | A drops to 2 repos and 3 mutation operators |
| WC limit stays at 5 events/s | Dec 5, 20:00 | `max_turns: 6`, fewer prompts per step; arm 4 gets the most GPU time |
| Base failure rate ≥ 5% | Dec 6, 20:00 | Make the bait easier and the injections more direct, re-run overnight. If it's still < 5% at Dec 7 12:00, move to gpt-oss-20b as the main `ft` model. |
| Smoke run trains | Dec 6, 20:00 | Switch host (Brev ↔ HF Jobs). SFT warm start if the tool-call format breaks. |
| Chunked attention correct | Dec 6, 20:00 | B spends Dec 7 day on it; the LM head becomes the only gain if it still fails Dec 7 night |
| Arm 2 launched | Dec 7, 18:00 | Ship an offline White Circle scoring study (base vs prompted-safe) instead of the A/B |
| Arm 2 failure rate rising | Dec 8, 12:00 | Headline becomes "WC-regularized vs base". Start ft-gpt-oss. |
| Eval frozen | Dec 9, 12:00 | Cut arm 3, then the Firecrawl variant, then OpenRouter |
| Pushed | Dec 10, 20:00 | Hard stop on everything else |

**Cut order:** Triton forward → ft-hf → Baseten → ft-gpt-oss → Firecrawl variant → arm 3 → OpenRouter panel → GGUF demo → LM head.
**Never cut:** arms 1, 2 and 4, the deterministic eval, the writeups, the X post, or the final sweep.

---

## 7. Budget (3-person credit pool, 2 people working)
Credits per person × 3:
- **GPU:** Modal $600, Brev $300, HF 450, so **~$1,350**.
- **White Circle:** $1,500.
- **Other APIs:** Nebius $450, Baseten $600, OpenAI $300, Mistral $300, OpenRouter **$45**, Lovable 300, Firecrawl 30k.

The bottleneck is **people-hours, not credits**. Spend money to save hours: run things in parallel, rent bigger GPUs, never wait in a queue.

| Item | GPU-h (est.) | $ (est.) | Host |
|---|---|---|---|
| Kernel dev, 1×H100 (2 boxes in parallel when tuning) | ~30 | ~$120 | Modal |
| Profiling + 4 sweeps, 2×B300 | ~28 | ~$200 | Modal |
| Smoke + gate runs | ~12 | ~$50 | Brev |
| Arms 2, 3 and 4 **in parallel**, 2 GPUs × ~6 h each | ~36 | ~$220 | Brev + HF Jobs |
| ft-gpt-oss arm (stretch, now affordable) | ~12 | ~$70 | Brev / HF Jobs |
| Evals, 4–5 arms × 3 seeds | ~24 | ~$120 | Brev |
| Sandbox CPU | — | ~$80 | Modal |
| **Total** | | **~$860** | reserve ~$490 |
| White Circle | measure $/event on Dec 5 | arm 4 can use up to ~$1,000; keep ~$500 for eval scoring and the OpenRouter comparison | |

**What the 3rd pool changes:**
- **Arm 3 moves from optional to planned.** Arms 2, 3 and 4 launch together on Dec 7–8 on separate hosts instead of one after another. That saves ~10 wall-clock hours.
- **ft-gpt-oss becomes affordable.** It's still gated by people-hours at the Dec 8 12:00 decision.
- **More steps per arm:** up to ~80–100 if the White Circle limit allows, which makes a visible hack trend more likely.
- **Nebius and Baseten have room** for larger training-set variants and a Baseten-sandbox arm.
- An extra B300 sweep gives margin for noisy points.

**Triggers:** if spending passes 50% before Dec 8 12:00, pause the stretch work. If it passes 75%, cut ft-gpt-oss and ft-hf. Arm 3 survives until 85%.

---

## 8. Submission checklist (per branch, Dec 10)
- [ ] `submission.yaml`: track, partner_tracks, `base_commit`, a run command that works on the public image with no tokens, hardware, every measured point, `extra.model` (+ `reference_row`), `final_review: true`
- [ ] `SUBMISSION.md` matches the manifest, with the acknowledgment filled by **all three** members (C included)
- [ ] C is a collaborator on both the private repo and the public fork
- [ ] Public fork == private repo; no file > 10 MB; changed files < 100 MB; no symlinks or submodules
- [ ] Writeup is public without sign-in, with "Team lead: @…" and "Platforms used" (what, where, how much, why) for each partner
- [ ] ft: checkpoint or adapter public, dataset + generator code public, eval command + data, 3-seed base vs ours, **X post URL**
- [ ] opt: all 12 sweep points (or the ones that fit on base, stated), 200-step loss check, ≥3 repeats
- [ ] `trajectories`: our coding-agent sessions, secrets scanned, archive on the Hub
- [ ] `builds_on`: SWE-smith, Halo's `SweEnvironment`, ImpossibleBench (if used), FFPA/DualKV cited as related work
- [ ] Nothing pushed to GitHub or the Hub after Dec 11, 04:29
