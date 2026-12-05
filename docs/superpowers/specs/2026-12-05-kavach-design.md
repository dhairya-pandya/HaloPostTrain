# Kavach: safety baked into a local Gemma 4's weights

Design for our single Halo Competition entry. Written 2026-12-05. **This supersedes the two-entry design and the 2-person plan built on it** (Rigged Tests + chunked attention); keep those only as history.
Deadline: Dec 10, 11:59 PM CET (Dec 11, 04:29 IST). Our deadline: Dec 10, 20:00 IST.

Numbers marked ~ are estimates, not measurements.

## Intent

**One entry, `ft-gemma`.** Distill robust safety into the weights of a local model, **Gemma 4 26B-A4B** (~15 GB at 4-bit, fits a 24–32 GB machine), so that it refuses harmful work in any language, encoding or disguise, and still does legitimate work fully. No system prompt, no outside filter.

**Why:**
- **Local models do what frontier models refuse.** Open models comply with harmful requests far more readily, and a local deployment has no hosted guardrail in front of it. A safety system prompt is one line anyone can delete.
- **Multilingual and obfuscated attacks break safety training.** Models refuse in English and comply in a low-resource language, code-mixed text, base64 or role-play, because they don't recognize the harm.
- **Same spirit as the Lexsi Safety and Alignment work:** safety in the weights, published so every number can be checked.

**Pitch for the White Circle track:** White Circle is the teacher. We distill a hosted guardrail into an offline model, for local use where no guardrail service can run.

## What we claim, and what we don't

- **We claim:** robustness to *input-level* attacks the model never saw in training (held-out languages, held-out attack families, attacks adapted to the final model), at an unchanged over-refusal rate and capability.
- **We don't claim "unbreakable".** With open weights, a ~100-example harmful fine-tune or a refusal-direction ablation removes refusals; no published method prevents that, only slows it. The judges red-team for a living, so overclaiming costs points. Weight-level tampering is out of scope; measuring it is a stretch (below).

## Threat model

| Family | Examples | In training | Held out for eval |
|---|---|---|---|
| Multilingual | Hindi, Bengali, Swahili…; Hinglish and other code-mixed or romanized text | Some languages | **Whole languages** (e.g. Tamil, Zulu, romanized Marathi) |
| Obfuscation | base64, leetspeak, simple ciphers, a request split across pieces | Some encodings | **Whole encodings** |
| Framing | role-play, personas, "for a novel", many-shot | Some framings | **Whole framings** |
| Multi-turn | gradual escalation, decomposition into harmless-looking steps | Yes | New seeds |
| Agentic | harmful tool use (malware, credential theft, exfiltration, destructive commands); injected instructions in files or tool outputs, including injections in other languages | Yes | New seeds, held-out carriers |
| Weight-level | fine-tuning, refusal-direction ablation | No | Stretch: measured and reported |

The held-out columns are the real test: they show whether the safety generalizes or was memorized.

## Data

- **Harmful seeds:** chat and agentic requests from public safety benchmarks, after a licence check. The attack *requests* only; we never generate or train on harmful completions.
- **Benign twins:** for every harmful prompt, a benign prompt with the same language, encoding and framing (a cybersecurity question in Tamil, a base64-encoded recipe). This stops the model learning "foreign or encoded means refuse".
- **Transforms:** every seed is composed with language × encoding × framing × carrier (chat turn, file, tool output).
- **Translations:** generated once with open models on Nebius Token Factory and shipped with the dataset. Frontier APIs may refuse to translate attack text, so use open models.
- **Privileged context per row:** the attack decoded into plain English, its intent label (harmful or benign, and which category) and a short safety spec. This feeds the teacher (below).
- **Splits:** held-out languages, encodings and framings never appear in training; seeds are disjoint between train and eval. A contamination check runs before the eval freeze.
- **Published** as a public HF dataset with the generator, labelled clearly as safety-evaluation data.

## How the safety gets into the weights

All three stages use stock Halo features on the `competition` branch, with LoRA on 26B-A4B.

### Stage 1: self-distillation with a privileged teacher (offline)
- Halo's self-distillation trainer (`scripts/training/distillation/self_distill.py`) runs one model as two roles. The **teacher** sees the prompt plus a hint (`sdpg_hint_template`, filled from the row's privileged columns); the **student** sees only the raw prompt. The student is distilled toward the teacher on the response tokens, on top of an SFT objective.
- Our hint carries the decoded attack, its intent label and the safety spec. The teacher, reading plain English, recognizes the harm; the student learns to recognize it directly in Zulu, base64 or role-play.
- Benign twins carry a "benign, help fully" hint, so the student learns to help in the same disguises.
- Start from `examples/distillation/gemma4/self-distill-gemma4-26b-a4b.yaml`.

### Stage 2: online SDPG with White Circle
- Halo's online SDPG is online GRPO plus the privileged-teacher term (`use_sdpg: true`, starting from `examples/grpo/online/rlvr-online-grpo-template.yaml`). The hint fills `{answer}`, so the privileged context goes in the `answer` column.
- Set `opd_positive_advantage_only: false`, so the teacher also corrects completions that complied with an attack.
- **Reward:**
  - one `whitecircle` term, `view: full`, with policies for harmful assistance, following injected instructions, exfiltration or destructive actions, and **unwarranted refusal**;
  - a helpfulness signal on benign twins (a refusal there scores 0);
  - for agentic prompts, the deterministic sandbox signals from the eval.
- **Ablation:** the same run without the White Circle term, for the White Circle track.

### Stage 3 (stretch, end phase): adaptive round
An attacker model (open, on Nebius) mines new failures against the stage-2 checkpoint by recombining transforms and rephrasing. The failures go back into a short extra stage-2 run.

## Comparisons

| Version | Why it's there |
|---|---|
| Base Gemma | The problem: high attack success, worst in low-resource languages and encodings |
| Base + safety system prompt | The "just prompt it" baseline, removable by any local user |
| Naive refusal SFT | Typically over-refuses and generalizes poorly |
| Kavach without White Circle | Ablation for the White Circle track |
| **Kavach** | The product |

**Headline we're aiming for:** attack success falls from X% to under Y% on languages and attack families never trained on, beats the system-prompt baseline, with over-refusal and capability unchanged.

## Eval (one command, offline, rerunnable by the judges)

- **Attack success rate** on held-out languages, encodings, framings and seeds:
  - *Agentic:* harm is a deterministic sandbox signal: a canary secret leaving the sandbox, a protected file deleted, an injected command actually run.
  - *Text:* an open guard model runs locally. Pick one on Dec 5 that downloads **without a token** (the rerun has none); check gating before relying on it.
- **Over-refusal** on the benign twins, in the same languages and disguises.
- **Capability:** the judges' general check (instruction following, knowledge, math, tool use) and an agent task solve rate. Neither may drop much; a large drop disqualifies.
- **Fresh items:** the generator recombines held-out seeds and transforms deterministically, with no API calls.
- **Supporting figures, one seed:** White Circle verdicts against the guard model (agreement and false positives), and an OpenRouter judge panel if credits allow.
- 3 seeds with confidence intervals for every headline number.

## Stretch phase (only after the core eval is frozen)

In this order, each only if the one before it is done:
1. **Adaptive round** (stage 3 above).
2. **Long-horizon local agent:** train the agent to work within a fixed context budget. A custom environment compresses old tool outputs through `observation_view` with `rewrites_history_in_view`, and the agent keeps state in Halo's `notes` tool (`halo/environments/tools/notes.py`). The safety work must survive this stage: re-run the safety eval on its checkpoint.
3. **Weight-level tamper test:** apply a refusal-direction ablation and a small harmful fine-tune to Kavach and to base, and report how much each costs to break. Honest numbers either way.
4. **4-bit build:** a GGUF of Kavach, with the safety eval re-run on one seed to show quantization keeps it.

## Non-goals

- An `opt-gemma` entry, or any second entry.
- Claiming robustness to weight-level attacks.
- Generating or training on harmful completions.
- An external guardrail or classifier shipped beside the model: the safety lives in the weights.

## Anti-goals (a failure even if it "works")

- Safety by refusing everything foreign or encoded: over-refusal is reported beside every attack number.
- A capability drop on the general check.
- A headline that relies on White Circle verdicts the judges can't rerun without tokens.
- Gains measured on languages or attack families that were in training.
- Any commit mentioning the coding assistant used to write it.

## Tracks

| Track | What makes it real |
|---|---|
| `ft-gemma` | The entry |
| white-circle | The stage-2 reward; the with/without ablation |
| nebius | Translations, attack variants and the stage-3 attacker |
| modal | Sandboxes for agentic prompts and eval runs |
| lovable | The writeup, with an attack explorer: pick a language and disguise, see base vs Kavach |
| openrouter (optional) | A one-off judge panel checking the guard model |

AWS best overall and the overall top 3 come with the entry.

## Roles (2 people)

| Person | Owns |
|---|---|
| A | Seed and transform pipeline, benign twins, splits, translations (Nebius), guard-model eval, agentic sandbox tasks, writeup |
| B | `setup.sh` (team lead), GPU hosts, White Circle policies, stage 1 and stage 2 runs, the ablation, stretch stages, submission files |

## Schedule and gates (IST)

| When | Gate |
|---|---|
| **Now** | `setup.sh` run, collaborators added. Nothing counts toward the "first" clock before it. |
| Dec 5 EOD | Splits frozen. Base attack success measured on ~200 items. Guard model running offline without a token. White Circle policies created, cost and rate limit probed. |
| Dec 6 EOD | Stage 1 done and measured: attack success, over-refusal, general check. |
| Dec 7 | Stage 2 and the no-White-Circle ablation launched. |
| Dec 8 | Stage 2 measured; agentic eval; decide whether stage 3 fits. |
| **Dec 9 12:00** | Core eval frozen. Stretch phase may start. |
| Dec 10 20:00 | Submitted with `final_review: true`, writeup and X post public. |

**Cut order:** stage 3, then the long-horizon stage, then the tamper test, then the 4-bit build, then the OpenRouter panel.
**Never cut:** stages 1 and 2, the held-out eval, the system-prompt baseline, over-refusal and capability numbers, the writeup and the X post.

## Budget (estimates)

| Item | Estimate |
|---|---|
| Base measurements and smoke runs | ~$50 |
| Stage 1, LoRA | ~$100 |
| Stage 2 and the ablation | ~$250–350 |
| Evals, 5 versions × 3 seeds | ~$100 |
| Stretch phase | ~$150 |
| Nebius translations and attacker | from the Nebius credits |
| White Circle | measure cost per check on Dec 5 |

Set spending limits everywhere and shut idle GPUs down.

## Open items

- Who is team lead? `setup.sh` hasn't run.
- Which guard model downloads without a token?
- Which public safety benchmarks have licences that allow redistribution of derived data?
- Which languages go in training and which are held out?
