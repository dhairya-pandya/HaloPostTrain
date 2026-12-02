# Halo Competition — Hackathon Profile

Sources: whitecircle.com, whitecircle.com/halo/competition, /halo/competition/terms, github.com/whitecircle/halo (read 2026-12-01).

## At a glance

| | |
|---|---|
| Organizer | White Circle (AI safety/control platform: red-team, guardrails, analytics) |
| What it is | "The largest post-training competition ever", built around **Halo**, their open-source post-training framework |
| Dates | **Dec 1–10** (online). Submissions close Dec 10. Reruns/judging Dec 11–17. Winners Dec 18 |
| Today | Dec 1 — **day 1 of 10** |
| Teams | 1–4 people, each member accepted individually. One team per track, unlimited tracks |
| Prizes | $200K cash. Overall: $30K / $15K / $10K. Every track: $5K / $3K / $1K + a partner special prize |
| Credits | $1.5M compute + API credits, free for accepted participants |
| Tracks | 22 |
| Comms | Discord (invite on acceptance). Track-specific rules are only published to accepted participants |

## What Halo is (the thing every submission must use)

- Open-source framework for training LLMs and multimodal models: pre-training, SFT, DPO/SMPO/KTO, GRPO (online, offline, environmental/multi-turn), SDPG distillation, reward modeling, embeddings.
- Trains Hugging Face models directly; checkpoints stay `from_pretrained`-compatible.
- Parallelism: Data, Tensor, Expert, Expert-Tensor, Context, Pipeline, multi-node; FSDP2, DeepEP, FA4, Liger, grouped GEMM, tree packing.
- Async RL: rollouts as Ray actors against vLLM/SGLang, NCCL weight sync.
- Halo **1.3.0 shipped Nov 30**: faster GRPO, **White Circle policies as a reward**, Inkling 2 LoRA over frozen NVFP4/MXFP8 experts, Inkling-2-Mini (looped model) on one GPU, MaxRL advantages, FP8-weight rollouts, chunked distillation losses, DeepGEMM backend.
- Runs via Docker images (Blackwell B200/B300, Hopper H100/H200) and the `whitehalo` PyPI launcher.
- Ships agent docs and skills for coding agents inside the repo (`agent-docs/`, `skills/`).
- Model families with cookbooks: GPT-OSS, Gemma 4 MoE, Mistral 4 MoE, Inkling, Nemotron 3.5 Super, Qwen3.5/3.6 MoE, GLM-4.7-Flash, Laguna 2.1, LFM-2 MoE, ZAYA1, Command A+, Ling, DeepSeek-V4, GLM-5 Next, Step-3.7 Flash.

## Rules that shape what we build

1. **Must use Halo** (the version in the track rules) **and the partner's tech** for partner tracks.
2. **Open source on submission.** Code and configs must be public; Halo modifications fall under the Halo License, separable code under Apache 2.0.
3. **Everything is rerun.** Optimization tracks are measured only on White Circle's hardware. Other tracks are judged by White Circle + partner, and the leading recipes are rerun for reproducibility. The model must come from the submitted recipe.
4. **Fair play.** No benchmark-tailoring (detecting shapes or timers, caching outputs), no breaking numerical tolerances, no hidden-data access. Final standings include hidden data, so the provisional leaderboard can change.
5. **Prior work is allowed**, as long as the submission uses Halo and the track partner's technology.
6. One submission may go to multiple tracks, so a single project can collect several prizes.

## The 22 tracks, segregated

### A. Optimization tracks (7): "make Halo faster and leaner on model X"
Scored objectively: White Circle runs our code on their hardware and measures it (exact metric, shapes and tolerances come in the track rules).

| Partner | Track |
|---|---|
| OpenAI | Best gpt-oss optimization |
| Google DeepMind | Best Gemma optimization |
| Mistral | Best Mistral optimization |
| Thinking Machines | Best Inkling optimization |
| NVIDIA | Best Nemotron optimization |
| Meta | Best Muse optimization (Muse Glimmer / Muse Spark) |
| Hugging Face | Best HF optimization (where Halo uses HF abstractions underneath) |

**What can be built:**
- **Large-vocab loss:** fused or chunked linear + cross-entropy so full logits are never materialized. Gemma's very large vocab makes this a big memory win.
- **Family-specific attention kernels:** Gemma local/global sliding-window and softcapping paths, gpt-oss attention sinks, in FA4/FA3 paths with fallbacks.
- **MoE path:** token permute/unpermute fusion, grouped-GEMM tile tuning per expert shape, DeepEP dispatch/combine tuning, router fused top-k, low-precision (MXFP4/NVFP4/FP8) expert GEMMs via DeepGEMM.
- **Memory:** selective activation checkpointing policies per layer type, optimizer-state offload, better packing efficiency.
- **Overhead:** `torch.compile` regions, CUDA graphs for small-batch RL training steps, fewer HF wrapper copies and dtype casts (HF track).
- **Muse:** Muse is not in the cookbook list, so Halo support may be new or thin. That could mean the easiest gains but also the most integration risk.

**Fit:** strongest if someone on the team writes Triton/CUDA kernels or tunes distributed training. The scoring is clear-cut, and a merged PR also gets you credited in the Halo repo.

### B. Post-training tracks (7): "use Halo to post-train model X on a task of your choice"
Judged by White Circle + the partner, with reruns for reproducibility.

| Partner | Track |
|---|---|
| OpenAI | Best gpt-oss post-training |
| Google DeepMind | Best Gemma post-training |
| Mistral | Best Mistral post-training |
| Thinking Machines | Best Inkling post-training |
| NVIDIA | Best Nemotron post-training |
| Meta | Best Muse post-training |
| Hugging Face | Best HF post-training (any HF model) |

**What can be built (per family):**
- **gpt-oss:** multi-turn tool-use RL (SQL or data-analysis agent with verifiable rewards). Or "adaptive reasoning effort": RL that keeps accuracy while cutting thinking tokens.
- **Gemma:** multimodal (chart/document/GUI grounding) or low-resource multilingual. On-device-sized specialist models.
- **Mistral:** coding agent with execution-verified RL (fits the Mistral Vibe credits). European legal/regulatory reasoning.
- **Inkling:** Inkling-2-Mini is a looped model that trains on one GPU. RL that teaches it to choose loop depth (adaptive compute) is a research-grade story.
- **Nemotron:** reasoning on/off control, long-context tool calling, science QA.
- **Muse:** to be researched once we know what Glimmer and Spark are.
- **HF (any model):** SDPG distillation of a large teacher into a small student for a niche domain, or a reward/guard model.
- **Safety-flavoured, any family (fits the judges):** a guard/moderation model scored on CircleGuardBench, an RL red-team attacker in the style of RISE, or an agent that refuses unsafe tool actions while staying helpful.

**Fit:** the open-ended "task of your choice" track. It's won by a sharp problem, a clean eval with before/after numbers, and a reproducible recipe.

### C. Partner "best use" tracks (7): "build the most interesting Halo project using X"

| Partner | Track | Natural role in a Halo project |
|---|---|---|
| **White Circle** | Best use of White Circle | **Optimize an agent with Halo, with White Circle scoring its RL trajectories** (the host's own track) |
| Modal | Best use of Modal | Serverless GPUs and sandboxes for training and code-execution rollouts |
| Baseten | Best use of Baseten | Rollout sandboxes, data-generation API, serving the trained model |
| Nebius Token Factory | Best use of Token Factory | Large-scale synthetic data generation with open models |
| Firecrawl | Best use of Firecrawl | Web data collection, or a live web tool inside an RL environment |
| OpenRouter | Best use of OpenRouter | Multi-model data generation and LLM-judge panels as rewards |
| Lovable | Best use of Lovable | A UI to showcase results or tools for Halo users (config builder, run monitor, trajectory viewer) |

### D. Overall (1)
- **AWS: Best overall project**, chosen by AWS across all tracks. Also separate from the $30K/$15K/$10K top-three overall.

Count: 7 + 7 + 7 + 1 = 22.

## Strategy observations

1. **Stacking works.** One well-built post-training project can enter one family track, the White Circle track, 2–3 partner tracks (data via Firecrawl or Token Factory, judging via OpenRouter, compute on Modal or Baseten, results UI on Lovable) and the overall prizes. Each "best use" track rewards *meaningful* use, so the partner tools have to do real work in the project, not just be name-checked.
2. **The host's thesis is safe, controllable agents.** Their homepage flags unsafe data export, unauthorized payments, prompt injection and acting beyond the task. Halo 1.3.0 added White Circle policies as an RL reward the day before the competition. A project that trains an agent to be both **helpful and policy-compliant**, using White Circle scoring as part of the reward, is directly on-thesis for the organizer, who judges every non-optimization track.
3. **Optimization tracks are a separate skill bet.** They're measured objectively, there's probably less competition per family, and they could pay out across several families if one technique (such as a fused large-vocab CE or MoE permute fusion) generalizes. They need kernel and profiling skills plus B200/H100 access.
4. **Reproducibility is a hard gate.** Everything gets rerun, so pin configs, seeds, data snapshots and the Halo version from day 1.
5. **Time is short.** 10 days, day 1 now. Realistic scope: one hero project, plus at most one optimization side-bet.

## Candidate directions to research next

| # | Direction | Primary tracks | Stackable with |
|---|---|---|---|
| 1 | **Safe-and-helpful tool agent via GRPO**: a support/billing/ops agent in a simulated environment (CRM, payments, email tools). Reward = task success − White Circle policy violations | White Circle; gpt-oss or Gemma post-training | OpenRouter (judges), Token Factory (scenario synthesis), Modal/Baseten (rollout sandboxes), Lovable (trajectory viewer), overall |
| 2 | **Web research agent RL**: multi-turn agent with Firecrawl as its live tool, rewarded on verifiable QA plus citation faithfulness (White Circle "fabricated citations" policy) | Firecrawl; any family post-training | White Circle, OpenRouter, overall |
| 3 | **Small guard model**: distil or RL a compact moderation/guard model, evaluated on CircleGuardBench, multilingual | HF or Gemma post-training | Token Factory (data), OpenRouter (labels), White Circle |
| 4 | **Adaptive compute**: teach gpt-oss to pick reasoning effort, or Inkling-2-Mini to pick loop depth, keeping accuracy at fewer tokens | gpt-oss or Inkling post-training | Modal |
| 5 | **Cross-family kernel win**: fused large-vocab linear+CE and/or MoE permute fusion, upstreamed to Halo | Gemma, gpt-oss, Mistral, Nemotron, HF optimization | — |
| 6 | **Halo Studio (Lovable)**: config builder + run monitor + RL trajectory viewer for Halo users | Lovable | Pairs with any of the above as the showcase layer |

## Open questions for the research phase

- Is the team accepted, and have we seen the Discord and the **track rules** (exact metrics, hardware, base-model versions, submission format)?
- How large is the team, and what are its skills (kernels/distributed vs RL/agents vs data/eval vs frontend)?
- What GPUs can we get: partner credits only (Modal, HF, AWS, Nebius), or our own?
- How do White Circle trajectory scoring and "White Circle policies as a reward" in Halo 1.3.0 work (API, latency, cost, config)?
- What are Muse Glimmer and Muse Spark, and how mature is Halo's support for them?
- What is Inkling-2-Mini's size, and does a single-GPU GRPO loop run end to end?
- How do the optimization tracks measure results: tokens/s, peak memory, wall-clock to a fixed loss, which shapes?
