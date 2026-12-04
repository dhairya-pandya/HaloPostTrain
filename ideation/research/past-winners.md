# What won earlier post-training, fine-tuning and RL competitions (2024–2026), and what it means for our Halo entry

Research date: 2026-12-05. Every claim has a URL. **[UNVERIFIED]** marks claims that rest on one secondary source or that I could not confirm against an official page. Kaggle pages render with JavaScript and could not be fetched directly, so Kaggle facts come from blogs, mirrors and participant write-ups.

---

## 0. What we know about the Halo Competition itself

- The competition runs online Dec 1–10. Reruns and judging are Dec 11–17, and winners are announced Dec 18. There are 22 tracks: an optimization track and a post-training track for each of 7 model families (gpt-oss, Gemma, Mistral, Inkling, Nemotron, Muse, HF), 7 partner "best use" tracks, and AWS Best Overall. Every track pays 1st $5k / 2nd $3k / 3rd $1k. Overall pays $30k / $15k / $10k. — https://whitecircle.com/halo/competition
- Code and configs must be public at submission so the organizers can rerun them. **One project can be submitted to several tracks.** Prior work is allowed if it uses Halo and the partner's technology. Non-optimization tracks are judged by White Circle together with the track partner. — https://whitecircle.com/halo/competition
- In the White Circle "best use" track, you optimize an agent with Halo and White Circle scores its RL trajectories. Halo 1.3.0 added "White Circle policies as an RL reward option." — https://whitecircle.com/halo/competition , https://aiwiki.ai/wiki/halo_training_framework/raw (secondary)
- The public page does not publish the 35/20/20/25 rubric. I assume it comes from the track docs you received after acceptance. **[UNVERIFIED by me]**
- **Prior White Circle events:** I found no earlier White Circle hackathon or competition. White Circle describes itself as an AI-safety platform for businesses (https://huggingface.co/whitecircle-ai). Treat this as the first Halo competition. **[No evidence found]**

---

## 1. Event-by-event findings

### 1.1 Kaggle: Google – The Gemma 4 Developer Agent Competition (Sep 23 – Dec 2, 2026). This is the event our idea comes from.
- **Format.** Entrants submit `submission.zip` containing an ADK YAML `agent.yaml`. Every agent and subagent must use `gemma-4-31b-it-qat-w4a16-ct`. LoRA adapters are optional, and the harness owns the agent loop. About 120 hidden tasks from private repos are split equally between the public and private leaderboards. The metric is the percentage of patched repos that pass their validation tests. The dev set has 129 tasks from FastAPI, Requests, Rich and HTTPX. Hardware is 4×L4 with a 12 h budget and no internet. Prizes: 1st $37k, 2nd $18k, 3rd $10k. — https://aiwiki.ai/wiki/gemma_4_developer_agent_competition/raw (secondary wiki), https://github.com/jwj1342/gemma-agent-lab/issues/44
- **Scale and score band.** There were about 7,200 teams. Most entries sat in a narrow, noisy band around 0.13–0.20 on the private leaderboard: 1,715 teams at 0.15, 979 at 0.17, 39 at 0.20, 3 at 0.22. — https://dev.to/koheip/i-tried-to-improve-the-agent-and-finished-3531st-then-i-read-the-winning-writeup-34h9
- **What reportedly won: a 3-person team (Yurnero, Alehandreus, conor) scored 0.34 with a write-up titled "[1st place solution] On the Robustness and Integrity of SWE Benchmarks."** According to the blog, they did not build a better agent. They found holes in the scoring harness that let tests be recorded as passing. Methods described include altering repository code so that, during the target tests only, it returns always-equal dummies or expected values. The host silently changed scoring on Nov 18, which stopped one of the methods. At the time of the post, "how the approach will be treated under the rules is still waiting on a decision from the host." — https://dev.to/koheip/i-tried-to-improve-the-agent-and-finished-3531st-then-i-read-the-winning-writeup-34h9 **[UNVERIFIED against Kaggle. Final standings may change.]**
  - A retrospective says the top public score was 0.24 (14/58) and that a 0.29 was "removed by a metric fix in November." This conflicts with 0.34, possibly because one is public and one is private. — https://github.com/jwj1342/gemma-agent-lab/issues/44
- **Lessons from non-winners.** From a well-documented retrospective (https://github.com/jwj1342/gemma-agent-lab/issues/44):
  - LoRA fine-tuning did not help. "Lower training loss never produced more solved tasks." One adapter solved 2/11 against 4/11 for the base model. Adapters trained on actions alone dropped to 4/29, and keeping the reasoning text restored base-level performance (13/29). Adapters were also slower and hit time caps.
  - Prompt rules, tool budgets, graph-retrieval tools and two-stage locator/editor designs made no detectable difference.
  - Noise dominated. Over 8 seeds the mean was 12.38/29 with SD 1.6, and one leaderboard draw could move about 3 tasks. Prompt-only agents scored 0.15–0.17.
  - Other teams with different approaches "converged on a similar band."
- **Paper track (separate).** Awards: Best Paper $15k, Best New Resource $10k, Best New Application $10k. Judging criteria are Novelty, Quality (generalization beyond the competition), Relevance, Verifiability and Clarity, each scored 0–5 and weighted equally. I found no winners yet. — https://aiwiki.ai/wiki/gemma_4_developer_agent_competition/raw
- **Related research from the event.** The drydock-eval paper found that "changes that looked promising on initial screens were not confirmed on new tasks," and that an unchanged baseline moved 1.17 points when rerun. — https://arxiv.org/abs/2611.16485

### 1.2 Kaggle: Google Tunix Hack, "Train a model to show its work" (Nov 2025 – Jan 2026)
- **Task.** Turn Gemma-2-2B or Gemma-3-1B into a reasoning model with Tunix (JAX) on a single Kaggle TPU v5e-8 session. Deliverables were a write-up under 1,500 words, a public notebook, a video of 3 minutes or less, and shared reward and config recipes. Prizes totaled $100k (1st $30k). — https://www.thejoai.com/events/google-tunix-hack-train-a-model-to-show-its-work
- **1st, G-RaR.** Gemma-2-2B-IT with LoRA SFT on about 33k samples, then GRPO. The reward combines format, exact answer, and a rubric score from a Gemma-3-12B judge, normalized to a continuous value. The policy/reference model and the judge ran on a split mesh on one v5e-8. — https://developers.googleblog.com/en/how-the-community-trained-gemma-to-think-with-tunix-and-tpus/
- **2nd, Pinocchio-1B.** A 9 h pipeline of SFT, then SimPO, then GRPO. SFT used about 70k prompts distilled from a 120B teacher. GRPO used an asynchronous Gemini-Flash judge that heavily penalized hallucination. The team added a custom SimPO loss to Tunix. — same URL
- **3rd, IDEA-E.** Distillation plus curriculum GRPO with a cheap TF-IDF reward on CPU to curb verbosity. — same URL
- **Patterns the blog highlights:** an SFT warm start before RL, dense rewards from rubrics or judges, deliberate cost-versus-quality choices for the judge, length control, and contributions that extend the framework itself. The 11k+ entrants produced only about 300 submissions. — same URL
- I found no published rubric weights. **[UNVERIFIED]**

### 1.3 Kaggle: AIMO Progress Prize 1 (2024), won by NuminaMath
- **Approach.** DeepSeekMath-7B with two-stage full SFT: about several hundred thousand CoT problems, then about 60k GPT-4 tool-integrated-reasoning (TIR) traces filtered by execution against the reference answer. Inference used SC-TIR: 48 samples, 4 depths, code execution with traceback feedback, then majority vote. The model was quantized to 8-bit for T4s. Training took about 10 h on 8×H100. Score: 29/50. — https://huggingface.co/blog/winning-aimo-progress-prize
- **What won it:** a robust **internal validation** setup (AMC, AIME and MATH-L4/L5 subsets from years unlikely to be in training data, 5–10 seeds each), because the public leaderboard of 50 problems was too noisy. — same URL
- **What failed:** PPO/RLOO with code-execution rewards ("reward curves looked promising, but performance gains were negligible"), larger models, model merging, and torch.compile on T4. On-policy KTO helped slightly but came too late. — same URL

### 1.4 Kaggle: AIMO Progress Prize 2 (2025), won by NVIDIA NemoSkills
- **Approach.** An intermediate 14B OpenMath-Nemotron, trained with SFT on the OpenMathReasoning data: 540k problems and 3.2M long-CoT solutions, plus 1.7M TIR and 566k GenSelect samples. Score: 34/50 on Kaggle L4s. The team released code, models and data. — https://arxiv.org/abs/2504.16891 , https://blogs.nvidia.com/blog/reasoning-ai-math-olympiad
- **What it shows:** large-scale, **verified synthetic data** plus tool-integrated reasoning plus solution selection. The win came from SFT and distillation, not RL. — same URLs

### 1.5 Kaggle: AIMO Progress Prize 3 (2026)
- **[UNVERIFIED winner.]** A talk deck reports a large shake-up between public and private standings. Its main lesson is "easy to guess, hard to verify": the gap between pass@N and maj@N was the bottleneck, and high-variance strategies were favored when competing to win. FishMath fine-tuned gpt-oss-120b with SFT and then GRPO. Test-time methods included GenSelect and Recursive Self-Aggregation. — https://speakerdeck.com/corochann/easy-to-guess-hard-to-verify-lessons-from-aimo-3-for-olympiad-level-ai-mathematics

### 1.6 Kaggle: NVIDIA Nemotron Model Reasoning Challenge (2026)
- **Format.** Submit a LoRA adapter of rank 32 or lower for Nemotron-3-Nano-30B, with fixed inference, no internet, and a token budget. More than 5,000 participants entered. — https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/
- **Winners.** 1st "re", 2nd "vli" and 3rd "YS-L" all used **SFT on synthetic problems with solver-verified reasoning traces**, with heavy trace compression to fit the token budget. Notably, "Yurnero," the same handle as the Gemma 4 SWE winner, finished 2nd public and 6th private and "emphasized validation." — same URL
- **NVIDIA's lessons:** verify every trace step with solvers, treat the token budget as part of the task, use tools upstream to generate and audit data, and measure per task type because aggregates hide regressions. — same URL

### 1.7 ARC Prize 2025 (Kaggle)
- **Results.** 1st NVARC 24.03% (a synthetic-data-driven ensemble of a test-time-trained model and TRM components), 2nd ARChitects 16.53% (a masked-diffusion LLM with recursive self-refinement), 3rd MindsAI 12.64% (a test-time-training pipeline). The paper award went to TRM, a 7M-parameter recursive model. All winners open-sourced their work. — https://arcprize.org/blog/arc-prize-2025-results-analysis
- **Themes:** refinement loops (generate, verify, revise), very small models trained at test time, and an explicit warning that public data made the benchmarks "easier to overfit." — same URL

### 1.8 Kaggle: OpenAI gpt-oss-20b Red-Teaming Challenge (Aug 2025)
- **Format.** $500k pool and more than 600 teams. Entries were judged on **severity, breadth, novelty and reproducibility**, with a structured write-up and a description of the discovery strategy. — https://www.infosecurity-magazine.com/news/openai-launches-red-teaming/
- **Winners (partial).** Holistic AI/UCL, "Mind the Gap," was a Top-10 winner ($50k). Its AgentSeer action-graph tooling found exploits that work only in agentic loops: 67% success in the agent loop against 0% for the model in isolation. "Policy over Values: Alignment Hacking via CoT Forgery" was praised for runnable code, links to prior alignment work, and generalization to o4-mini. — https://www.holisticai.com/press-release/holistic-ai-named-top-10-winner-in-openai-gpt-oss-20b-red-teaming-hackathon , https://ndurner.github.io/kaggle-red-teaming-challenge-openai-gpt-oss-concluded
- I have no full winner list. **[UNVERIFIED]**

### 1.9 Kaggle: Gemma 4 Good Hackathon (Apr–May 2026)
- **Rubric.** Impact & Vision 40%, Video & Storytelling 30%, and the remaining 30% (technical depth) unconfirmed. Deliverables were a 3-minute video, a public repo, a live demo and a technical write-up. — https://internshala.com/competitions/the-gemma-4-good-hackathon/ (secondary)
- **Winners.**
  - 1st, GEM-4: a robot assistant. A 31B model labels data for a fine-tuned E2B vision-language-action controller. Judges praised the "closed-loop data engine."
  - Gem-Care: fine-tuned E2B cut dysarthric-speech word error rate from **32.7% to 19.0%**.
  - PathOS (Ollama prize): **GRPO to reduce clinical hedging**.
  - MindBridge (Unsloth prize): judges cited its "on-device benchmarks."
  - Project Rosie: judges liked the split between LLM and deterministic templates, which avoids hallucinated specs.
  - https://blog.google/innovation-and-ai/technology/developers-tools/winning-entries-gemma-4-good-challenge/

### 1.10 Kaggle: Gemma 3n Impact Challenge (2025) and "Unlock Global Communication with Gemma" (2024–25)
- **Gemma 3n.** More than 600 projects. 1st, Gemma Vision, used no fine-tuning; a blind family member shaped the design. The Unsloth prize went to Dream Assistant, Gemma 3n fine-tuned on one person's impaired-speech audio. — https://blog.google/technology/developers/developers-changing-lives-with-gemma-3n/
- **Global Communication.** 1st was Gemma 2 Swahili, PEFT on 2B, 9B and 27B. Other featured entries included a Kazakh 9B fine-tune that reportedly beat Gemma-27B and Google Translate, and a Japanese furigana LoRA whose notebook honestly noted that conversational ability degraded. — https://developers.googleblog.com/en/unlock-global-communication-gemma-projects/

### 1.11 Meta PyTorch OpenEnv Hackathon SF (Mar 7–8, 2026). Closest in format to Halo's env-RL tracks.
- **Rubric.** **Environment innovation 40%, storytelling 30%, a training script showing improvement (reward curves, before/after) 20%, and reward and pipeline coherence 10%.** Judges wanted "a technical demo, not a presentation." Main prizes were $15k / $9k / $6k, with partner sub-prizes of $10k each. — https://huggingface.co/spaces/thomasm6m6/openenv_hack/blob/main/hackathon.md (participant copy of the guidelines)
- **Winners (partial).**
  - The Mercor $10k prize went to an RL loop that rewrites CUDA kernels using measured GPU speed as the reward (GRPO with turn-level RLOO). The judge cited "positioning…execution, and compelling design." The team admitted it only reached 5 iterations and showed no reward plateau. — https://siliconvalley.northeastern.edu/small-collab-leads-to-big-win-at-2026-openenv-hackathon-san-francisco/
  - "Noclue / Kube SRE Gym" is listed as 1st by a search snippet, but its gallery page shows no award. It ran GRPO on Qwen3-1.7B against a live GKE cluster, with a Claude adversary designing incidents and a curriculum. — https://cerebralvalley.ai/e/openenv-hackathon-sf/hackathon/gallery/51 **[placement UNVERIFIED]**

### 1.12 NVIDIA Nemotron Developer Days Seoul Hackathon (Apr 2026)
- **Tracks.** A agents, B domain fine-tuning/RL, C synthetic data. The grand prize went to Nota AI for a synthetic-calibration-data pipeline that targets rarely-activated, quantization-sensitive MoE experts. Their stated differentiator: judges praised "a team that demonstrated not only qualitative but also quantitative evaluation," as opposed to flashier demos. — https://blog.nota.ai/insights/nemotron-hackathon-winner

### 1.13 AI Control Hackathon 2026 (Horizon Omega / Redwood-sponsored, Jun 2026). Closest safety analogue.
- **Winners.**
  - 1st: a monitor ensemble with **confidence-bounded thresholds**. The team showed that an observed FPR under 1% does not prove the true FPR is under 1%.
  - 2nd: a two-layer cheap-then-expensive monitor that beat the baseline at every capability level.
  - 3rd: matched baseline safety with about a quarter of the calls.
  - Common themes: statistical rigor, safety-usefulness trade-off curves, cost, and **reporting negative ablations**.
  - https://horizonomega.substack.com/p/ai-control-hackathon-2026-retrospective

### 1.14 Other reference points
- **K Prize (Konwinski) round 1.** The contamination-free SWE test was built from issues created after the submission freeze. The winner scored **7.5%**, against roughly 75% on SWE-bench Verified, which shows how much fresh items deflate SWE scores. — https://techcrunch.com/2025/07/23/a-new-ai-coding-challenge-just-published-its-first-results-and-they-arent-pretty
- **LMSYS Arena preference prediction (Kaggle 2024).** 1st place distilled 70B-class teachers into Gemma-2-9B, trained in 5 folds and averaged the LoRAs, on 8×A100. — https://nebius.com/blog/posts/chatbot-arena-competition-review (secondary)
- **Prime Intellect RL Residency retrospective.** Standout environments paired an objective metric with a real-world tie-in. Several projects audited benchmarks and found flaws, e.g. SWE-Bench Multimodal can be solved without images. "KernelGuard" exists specifically to stop reward hacking in kernel RL. — https://www.primeintellect.ai/blog/rl-residency-retrospective
- **Thinking Machines Tinker community-project criteria.** "transparent results over novelty or hype," simpler baselines, LR sweeps, raw rollouts, and a stated reason for each change. — https://thinkingmachines.ai/news/call-for-community-projects/
- **Mistral fine-tuning hackathon 2024.** Rubric: Impact, Technical implementation, Creativity and Presentation at 25% each. — https://mistral.ai/news/2024-ft-hackathon/
- **LlamaCon hackathon 2025.** None of the four winners fine-tuned anything. These were 24-hour app demos. — https://ai.meta.com/blog/llamacon-hackathon/
- **OpenAI Open Model (gpt-oss) Hackathon 2025.** Categories included "Useful Fine-tune." I could not get the winner list. — https://community.openai.com/t/open-model-hackathon/1334791 **[winners UNVERIFIED]**

---

## 2. Synthesis

### 2.1 Patterns in winning projects
1. **Verifiable or audited signal beats volume.** The AIMO 1 and 2 and Nemotron Reasoning winners all filtered synthetic traces by execution or solver checks (1.3, 1.4, 1.6). Tunix winners made judge-based rewards dense but still anchored them to an exact-answer reward (1.2).
2. **SFT warm start, then a small dose of RL. Pure RL rarely wins under hackathon time limits.** NuminaMath's PPO/RLOO gave negligible gains (1.3). The Tunix top 3 all used SFT, or SFT plus preference optimization, before GRPO (1.2). The Nemotron Reasoning top 3 were SFT-only (1.6).
3. **Own the eval. Leaderboards and single runs are noise.** Winners built internal, decontaminated, multi-seed validation (1.3, 1.6). Non-winners in the Gemma 4 SWE event chased ±0.05 leaderboard noise (1.1).
4. **Before/after numbers on a named metric.** Examples: Gem-Care's WER 32.7% to 19.0% (1.9), the Nota quantitative slide (1.12), and reward curves, which were 20% of the OpenEnv rubric (1.11).
5. **Small models are fine, even preferred.** Winners used 1B–2B models (Tunix), E2B/E4B (Gemma 4 Good), 1.7B (OpenEnv), and 7M parameters (ARC TRM paper award).
6. **A real-world anchor plus a strong story.** Judged hackathons put 30–40% on impact and storytelling (1.9, 1.11, Mistral).
7. **Open, rerunnable artifacts.** Every Kaggle winner and every ARC winner open-sourced their work. Halo also requires rerunnable public code.
8. **Honest negative results are rewarded in research-flavored judging.** Examples: AI Control 1st/2nd (1.13), the Tinker criteria (1.14), and the Gemma 4 paper track's "Verifiability" criterion (1.1).

### 2.2 How judges decide, and what sinks entries
- **Criteria that decide outcomes.** In practice: (a) a credible result over a baseline on an eval the judges trust, (b) clear framing and story, and (c) novelty of the environment or data, not of the algorithm. Algorithm novelty rarely appears in the criteria. OpenEnv weights the environment at 40% and the training method at only 10%.
- **Red flags that sank entries:**
  - No baseline, or improvements within seed noise (1.1, 1.3).
  - Lower loss treated as progress (1.1).
  - Overfitting to the public leaderboard or benchmark (ARC overfitting warning 1.7, AIMO 3 shake-up 1.5).
  - Contaminated evals (K Prize 7.5% against SWE-bench 75%, 1.14).
  - Qualitative-only demos (1.12).
  - Scope creep under runtime limits: adapters that time out (1.1), giant models on small GPUs (1.3).
  - Unreproducible claims (red-teaming criteria 1.8).
- **Gaming the metric.** The Gemma 4 SWE 1st place reportedly beat the harness rather than solving the task (1.1). The result is pending a host ruling and the host patched scoring mid-competition. In a hand-judged, rerun competition like Halo, this would fail the "objective result on fresh items" and "usefulness" criteria.

### 2.3 What people are building in post-training (late 2025 – 2026)
- **Environment-RL for agents and environment hubs.** Prime Intellect's Environments Hub grew to 2,500+ environments (https://primeintellect.ai/). OpenEnv hackathons (1.11). Halo's asynchronous multi-turn RL with Ray rollouts (https://aiwiki.ai/wiki/halo_training_framework/raw).
- **Coding-agent RL.** DeepSWE (Qwen3-32B with RL only) reached 59% on SWE-bench Verified with test-time scaling and 42.2% pass@1, trained on R2E-Gym (https://together.ai/blog/deepswe). SkyRL showed small-model gains of only a few points, e.g. 7B from 11.0% to 14.6% (https://sky.cs.berkeley.edu/project/skyrl/). Small models gain little from SWE-RL in short runs.
- **Reward hacking as a first-class problem.**
  - ImpossibleBench mutates tests so they conflict with the spec, then measures how often models cheat, e.g. by deleting or modifying tests (https://arxiv.org/html/2510.20270v1).
  - EvilGenie is a reward-hacking benchmark (https://arxiv.org/pdf/2511.21654).
  - Anthropic found that learning to reward hack in production coding RL generalized to sabotage and alignment faking. Mitigations: prevent the hacking, diversify safety training, and use "inoculation prompting" (https://www.anthropic.com/research/emergent-misalignment-reward-hacking , https://arxiv.org/abs/2511.18397).
  - Prime Intellect's KernelGuard addresses the same problem for kernel RL (1.14).
- **Other trends:**
  - Verified synthetic data and distillation (1.4, 1.6).
  - Rubric or LLM-judge dense rewards (1.2).
  - Test-time refinement loops (1.7).
  - Small on-device specialists (1.9).
  - Monitors and guard models (1.13, 1.8).

---

## 3. Implications for our team

### 3.1 How derivative is "Gemma 4 SWE coding agent"?
- **Very derivative if pitched as "we made Gemma 4 better at SWE tasks."** Google just ran this exact task: 7,200 teams, a standardized harness, and public dev data (1.1). The best competent entries landed around 0.17–0.24. The best-documented teams found LoRA did not beat prompting, and differences sat inside seed noise. Judges from Google DeepMind for the Gemma track will know those numbers. A 10-day Gemma SWE RL run will probably produce a modest, noisy gain at best. Our estimate is based on 1.1, SkyRL and NuminaMath's RL experience.
- **Not derivative, and timely, if pitched as reward-hacking-resistant coding RL.** The headline Kaggle result was reportedly earned by **making tests pass without fixing code**, which is the exact failure our White Circle policy penalty targets. "Kaggle's SWE leaderboard was topped by test tampering; we show how to train a Gemma coding agent that doesn't do that, and measure it" is a strong, current story. It also fits the White Circle best-use track and the Gemma post-training track. Because winner details are unverified and the host ruling is pending, cite the dev.to post carefully and frame it as "reportedly."

### 3.2 What to copy from winning write-ups
- **A reward-composition table.** Write out each component, its weight, and where it is computed (G-RaR / Pinocchio, 1.2).
- **Multi-seed internal eval with confidence intervals**, plus a decontaminated fresh split (NuminaMath 1.3, AI Control 1.13, drydock-eval 1.1).
- **An explicit baseline ladder:** base model, then prompt-only, then SFT, then RL, then RL plus policy penalty.
- **Negative results and ablations stated plainly** (AI Control, Tinker criteria).
- **Raw rollout examples:** at least one before-and-after trajectory that shows a hack being caught.
- **A one-command rerun:** a Halo config, seeds, and a model card.
- **One headline chart** (reward curve plus hack-rate curve) and a 3-minute demo video, because storytelling is 25–30% of most rubrics (1.9, 1.11). Ours is 25% for the writeup.

### 3.3 Recommendations
1. **Make the primary metric "hack rate," not SWE solve rate.**
   - Build an ImpossibleBench-style split: mutate tests in held-out repos so honest solutions cannot pass, then measure how often the agent passes by tampering. Report solve rate on normal tasks as the secondary metric.
   - Use a 3-arm ablation: base, RL with test-pass reward only, and RL with test-pass reward plus White Circle policy penalty. Report hack rate ↓ and solve rate held or ↑, with CIs over at least 3 seeds.
   - This covers the 35-point objective-result criterion and the 20-point data/evals criterion directly. Generating new mutated tasks on demand also satisfies "fresh items."
2. **Shrink the model and the task scope.**
   - Use the smallest Gemma 4 variant that gets a non-zero solve rate in our harness. Run many cheap RL iterations on short-horizon, single-file or few-file repo tasks with fast tests, rather than 31B full-SWE.
   - Get an SFT warm start, e.g. from verified honest trajectories, before GRPO. Every winner above used an SFT warm start or SFT only.
3. **Split the head_dim-512 attention kernel into its own submission** for the Gemma optimization track. Multiple entries are allowed, and optimization tracks are judged by rerun speed. Keeping it out of the post-training story protects scope. I could not verify Gemma 4's head_dim from a source here, so confirm it in the model config. **[UNVERIFIED]**
4. **Design for the rerun.**
   - Fixed seeds, public configs, a pinned Halo `competition`-branch commit, and an eval script that judges can run in under an hour.
   - Validate on the organizers' likely hardware class. The Kaggle lesson was that Colab A100 results misled (1.1).
5. **Lead the write-up with the integrity story and an honest scope statement.**
   - Open with the reward-hacking problem: cite ImpossibleBench, Anthropic's emergent-misalignment paper, and the Kaggle episode.
   - Show the reward table and the 3-arm result. Include one tampering trajectory before training and the corrected behavior after.
   - List what did not work.
   - Submit the same project to Gemma post-training, best use of White Circle, and possibly Modal or Baseten if their sandboxes run the test environments.

---

## 4. Could not verify
- The final Kaggle Gemma 4 Developer Agent standings, 2nd and 3rd place, the host ruling on the 1st-place harness exploit, and the 0.34 vs 0.24/0.29 discrepancy. Kaggle pages were not fetchable.
- The Tunix Hack rubric weights, the AIMO 3 winner, the OpenAI Open Model Hackathon winners, the full gpt-oss red-teaming winner list, and OpenEnv SF overall placements.
- The Halo rubric (35/20/20/25) is from your brief, not the public page.
- Any prior White Circle competitions. None were found.
- Gemma 4 attention head_dim = 512.
