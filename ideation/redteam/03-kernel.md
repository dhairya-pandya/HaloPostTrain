# Red team 03: the head_dim-512 kernel plan (Part 1)

Reviewer angle: a skeptical GPU-kernel engineer. Scope: Part 1 of `docs/superpowers/specs/2026-12-05-gemma4-combined-design.md` (lines 85–108 and the kernel column of the schedule), checked against `vendor/halo` (competition branch, `f872dce`).
Paths below are relative to `vendor/halo/` unless they start with `docs/` or `research/`.

**Verdict: PIVOT.** The target is right: global attention is the largest slice of the step at 8k–16k. The vehicle is wrong. A from-scratch Triton forward and backward at D=512 with varlen, in 4 days, is the highest-risk way to get a speedup that a 1-day cuBLAS-based change gets nearly all of. The 1.7× headline is arithmetic on points that never enter the score. And the "original kernel" was published by at least four groups this year, one of them already inside NVIDIA's own trainer.

---

## 1. Fact-check of Part 1

| Claim in the plan | Verdict | Evidence |
|---|---|---|
| Global layers use head_dim 512 | ✅ | `agent-docs/models/gemma4.md:86`, `agent-docs/optimization/flash-attention.md:115` |
| 16 query heads | ✅ | `halo/models/attention/sdpa_flex_sliding.py:36` ("16 heads at 4,096 tokens per row") |
| 2 KV heads (GQA group 8) | ✅ probably | The repo never states it for the real checkpoint. `tests/common/models.py:155-170` mirrors "the hub's attention geometry" with `num_global_key_value_heads: 2` and `attention_k_eq_v: True`. **Read `config.json` at revision `4d7ae498…` on day 1.** |
| Scale 1.0, no attention softcap | ✅ | `agent-docs/optimization/flash-attention.md:365` ("`scaling` 1.0, RMS-normed 512-wide heads"). A softcap would have kept plain SDPA (`sdpa_flex_sliding.py:476-488`). Note: the *final-logit* softcap is real, see §5. |
| 5 global layers | ✅ | `flash-attention.md:115`. FA issue #2427 said 4 at first, then corrected to 5. |
| Matmul path while the saved scores fit 2 GiB, fp32 scores, query heads stacked per KV group, no KV copy | ✅ | `sdpa_flex_sliding.py:35-37, 236-275, 441-446`. The budget is `B·16·S²·6 B ≤ 2 GiB`, so batch 1 switches over at **S ≈ 4,729**. At 1k the path holds up to B=21, at 2k up to B=5, at 4k only B=1. |
| The varlen path copies KV 8× | ✅ but incomplete | `sdpa_flex_sliding.py:339-343` (`repeat_interleave(group)`). The plan implies only varlen copies, but the **plain-SDPA path copies too**: `patch_sdpa_for_wide_heads` forces `use_gqa_in_sdpa → False`, so transformers runs `repeat_kv` (`halo/models/attention/backend_setup.py:130-151`, `gemma4.md:88,98`). The scored rows run on that plain path. |
| "Plain mem-efficient SDPA, the path the reference rows take at 8k+" | ✅ but understated | A reference row is one unpadded causal sequence (`scripts/benchmarks/reference/rows.yaml:58-62`). Its global layers get **no mask** ("A full layer over one unpadded document gets no mask and keeps SDPA's causal kernel", `flash-attention.md:364`). So both `_flex_serves` and `_varlen_serves` fail on `attention_mask is None` (`sdpa_flex_sliding.py:375-377, 401-405`), and the call falls to `ALL_ATTENTION_FUNCTIONS["sdpa"]` (`:455`). The plan misses that this also happens at **2k and 4k at max batch**, which exceed the matmul budget (B>5 at 2k, B>1 at 4k). |
| `padding_free` is refused for Gemma 4 | ✅ but irrelevant | `gemma4.md:100`. The scored rows never pack documents, so the varlen/`cu_seqlens` half of the kernel earns **zero** scored speedup. It only serves the RL story. Cut it from the critical path. |
| "≈2% of B300 peak" for mem-efficient SDPA | ≈ ✅ | 19.7 ms per layer fwd+bwd at 4k (`gemma4.md:93`). Causal FA2 FLOP accounting (3.5 × 2·S²·D·H ≈ 9.6e11) gives **≈49 TFLOP/s**, about 2% of B300's ~2.3–2.5 PF dense bf16. |
| "At 16k, global layers ≈ 1.5 s of a ≈2 s step" | ≈ ✅, plausibly 1.1–1.5 s | 16,204 cluster tok/s at 16k, micro-batch 1 per GPU, gives a 2.02 s step (`agent-docs/optimization/throughput-benchmarks.md:294-320`). 5 layers at 49 TFLOP/s gives 1.57 s, and mem-efficient efficiency may rise somewhat with length. The 2k step (0.27 s for 2,048 tok/GPU) only fits if about 0.2 s of every step is fixed overhead (optimizer, FSDP, DeepEP latency, launches). My model, calibrated to both measured steps, gives 2.11 s at 16k with global attention at 74%. **The day-1 gate (≥40% at 16k) will pass trivially, so it gates nothing.** |
| The final numbers go on 2×B300 because 16k needs 225 GiB | ✅ | `rows.yaml:287-290`; B200 has about 167 GiB usable |
| "~1.7× geomean" | ❌ | See §2. 32k does not fit on the base, so it is excluded. A realistic figure is 1.3–1.5×. |
| FlexAttention cannot do D=512 well | ✅ | "FlexAttention only fits shared memory at head_dim 512 with its smallest tiles, and those are slower than SDPA" (`gemma4.md:93`) |
| "(b) a grid axis over output-width chunks … about 1.5× forward FLOPs" | ⚠️ only for 2 chunks | Each output chunk recomputes the full-D QKᵀ, so c chunks cost (c+1)/2 × forward FLOPs: 1.5× at 2×256 and **2.5× at 4×128**. The same paragraph says "4×128" for the QKᵀ accumulation, which a reader can confuse with this. |

## 2. What the scorer actually sees

**The judging rules** (`scripts/benchmarks/reference/judging.py`):
- The gain is the geometric mean over the points **both sides fit** (`judging.py:579, 583-598`).
- A point the base cannot fit is listed separately and **left out of the gain**. The row's notes say the same: "A point that does not fit is recorded as 'does not fit', and a head that makes it fit is listed" (`rows.yaml:292-294`).
- `batch: max` is searched **on the base** (`compare.py:177-195`, at most 6 probes, `launching.py:342-363`), and the head runs at that same batch. Saving memory buys no larger batch.
- A speedup within max(1%, 4× the deviation) counts as exactly 1.0 (`judging.py:33-36, 67-82`).

**Memory on 2×B300, extrapolated from the two measured points.** 101.8 GiB at 2k and 225 GiB at 16k (`rows.yaml:288`) give about 8.8 MiB of activations per token per GPU. That puts 32k batch 1 at roughly **366 GiB**, against about 268 GiB on a B300. So:
- **Both 32k points almost certainly fail on the base and drop out of the geomean.** The plan's "4× at 32k" contributes nothing.
- **16k at max batch is batch 1**, the same point counted twice. That is good for you: 16k carries double weight.
- 8k max is probably B≈2. The max batch is ≈4 at 4k, ≈8 at 2k and ≈16 at 1k. These are guesses; the base probe decides.

Verify the 32k estimate in the day-1 profile. If 32k does fit, add it back.

**A per-point model on 2×B300**, calibrated to the measured 2k and 16k steps (a back-of-envelope script, not saved in this repo; assumptions: 0.20 s fixed overhead, 15 µs/token for the non-attention marginal, sliding Flex timings from `gemma4.md:92`):

| point | base step | global share | Triton @150 TF/s | Triton @300 TF/s | chunked cuBLAS (§4, calibrated) |
|---|---|---|---|---|---|
| 1k ×1 | 0.22 s | 1% | 1.00 | 1.00 | 1.00 |
| 1k ×16 (matmul path) | 0.58 s | 6% | 1.00 | 1.03 | 1.00 |
| 2k ×1 | 0.25 s | 3% | 1.00 | 1.02 | 1.00 |
| 2k ×8 (mem-eff) | 0.74 s | 27% | 1.22 | 1.29 | 1.23 |
| 4k ×1 (matmul) | 0.32 s | 11% | 1.00 | 1.06 | 1.02 |
| 4k ×4 (mem-eff) | 0.93 s | 42% | 1.39 | 1.54 | 1.43 |
| 8k ×1 | 0.76 s | 51% | 1.53 | 1.76 | 1.58 |
| 8k ×2 | 1.33 s | 59% | 1.66 | 1.98 | 1.73 |
| 16k ×1 | 2.11 s | 74% | 2.00 | 2.65 | 2.13 |
| 16k ×max (=1) | 2.11 s | 74% | 2.00 | 2.65 | 2.13 |
| **geomean (10 points)** | | | **1.33** | **1.49** | **1.36** |

So yes, short sequences drag the geomean down. The 1k–2k batch-1 points are about 1.0 whatever you do. Five of the 10 scorable points carry the whole result, and the max-batch points at 2k and 4k matter more than the plan thinks.

**1.7× is not reachable.** About 1.3× is what a correct-but-ordinary kernel gets, and about 1.5× needs a Triton D=512 backward at 300 TF/s on Blackwell, which nobody has shown.

## 3. Prior art and uniqueness: the "original kernel" isn't

- **FFPA (Split-D)**: "supports up to 1024 head dim", with Triton and CUDA backends for D 320–1024. It has a Hopper CuTe-DSL D=512 forward plus a recompute-based backward, claimed at ~426 TFLOP/s on H200 and **1.4–1.5× end to end on Gemma4-31B training**. It is **already integrated into NVIDIA NeMo AutoModel**, which routes head_dim-512 layers to it.
  - https://ffpa-attn.readthedocs.io/en/latest/assets/papers/ffpa-tech-report-v1.pdf
  - https://pypi.org/project/ffpa-attn/
  - https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/attention/ffpa_attention
- **DualKV** (arXiv 2605.15422): a d=512 forward and backward for Gemma-4's global layers, with the backward tiles spelled out (B_M=64, B_N=32, 8 warps, V in registers, single-buffered KV). https://arxiv.org/pdf/2605.15422
- **FA3 PR #2467**: hdim-512 forward on SM90, ~480 TFLOP/s causal on H200. Open and not merged; forward only. https://github.com/Dao-AILab/flash-attention/pull/2467
- **FA issue #2427** links more: a Triton kernel tuned for Gemma 4, a FlexAttention small-block workaround, and KohakuFA-CuTe, which claims ≥4× over CUTLASS mem-efficient at d=512 on Hopper and Blackwell. https://github.com/Dao-AILab/flash-attention/issues/2427
- **cuDNN** caps backward at d ≤ 128 on Blackwell and d ≤ 256 on Hopper: https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html

**What this means for the score:**
- **Originality (writeup, plus "reusing earns less").** The judges will find FFPA in a single search. "We wrote the missing kernel" is false as stated. It has to become "an in-tree, dependency-free kernel for Halo's exact shapes, with measured differences from FFPA".
- **Uniqueness (20 pts).** "Fix the D=512 global layers" is *the* obvious Gemma-4 optimization: Halo's own docs point straight at it (`gemma4.md:86-98`). Expect several teams. A team vendoring FFPA's Triton backend (no install needed, since Triton JITs) can push a working version faster than you can write a backward. First-in-logs goes to whoever pushes *something that works* first, so a 4-day Triton build loses this race by design.
- **What may still be unique:** the observation in §4, that at D=512 you barely need flash-style fusion; GQA-stacked causal tiling on cuBLAS; and pairing it with the softcapped fused CE in §5.

## 4. Feasibility of the Triton plan in about 4 days

**Forward at D=512:**
- A [BM,512] fp32 output accumulator at BM=64 is 128 KB, i.e. 256 registers/thread at 4 warps or 128 at 8 warps, before S/P and the Q fragment. That means spills.
- Shared memory: Q 64 KB + K 32 KB + V 32 KB per stage at BN=32 is about 192 KB with 2 KV stages. That fits Hopper and Blackwell's ~228 KB with no headroom.
- Option (b) with 2×256 chunks is feasible. Expect Triton to reach 100–200 TF/s on H100 after tuning.

**Backward is where the 4 days go.**
- dK and dV accumulators [BN,512] fp32 ×2 at BN=32 are 128 KB of registers, while streaming Q[BM,512] and dO[BM,512] tiles.
- DualKV needed single-buffering and V in registers to make it fit at all.
- Stacking 8 query heads per KV program multiplies the dK/dV program's loop length by 8. At 16k that is about 1,024 programs on 148 SMs, which is fine, but each program is long and tail effects at 8k are real.
- Budget 2 days for a correct backward and 1 more to make it fast, and you are at Dec 9 with no slack. Your own schedule puts the backward on Dec 7 and integration plus a loss check on Dec 8, which leaves no time for the tuning that decides 1.3× vs 1.5×.

**Blackwell specifics:**
- Triton lowers `tl.dot` to tcgen05 on SM100/103, but TMEM is 128 lanes × 512 fp32 columns. An O accumulator of [128,512] fp32 fills **all of TMEM** with no room for S. That is precisely why FA4 asserts (`flash-attention.md:115`).
- So the output must be split, or O kept in registers. Either way you are fighting the compiler's TMEM allocator.
- Developing on H100, as the budget row says ("1×B200 or H100"), tunes for the wrong chip. Tile configs do not transfer from SM90 to SM100/103.

**Which GPU to target:**
- Only B300 (and maybe B200 at 8k) fits the 8k–16k points where the kernel pays. On H100/H200, ep2 does not fit at all, or not past 4k. ep8 on H100 stops around 4k. There the kernel scores about 1.0×.
- **So B300, ep2.** Modal lists B300 at about $7.10/GPU-h, preemptible by default (https://modal.com/pricing). Confirm capacity today, use non-preemptible for the final sweep, and keep Brev as the fallback.
- B300 is also the organizers' own hardware (`reference-benchmarks.md:396, 606`), so it is the most contested category. Accept that.

## 5. Cheaper, higher-yield alternatives, ranked by expected score per engineering day

### 1. Chunked-recompute causal matmul attention (cuBLAS, no new kernel): 1–1.5 days, ≈1.3–1.4× geomean

Extend `_matmul_global_attention` (`sdpa_flex_sliding.py:236-275`) into a custom `autograd.Function`:
- **Forward**, per Q-chunk of C rows (head-stacked per KV group, as today): use `bmm_fp32` (`halo/kernels/fp32_matmul.py:32`) against keys `[0:chunk_end]` only, then fp32 softmax and the PV GEMM. Save **only the logsumexp**.
- **Backward**, per chunk: recompute the scores from LSE, then dV, dP, dS, dQ and dK as GEMMs.
- No KV copy. Transient memory is one chunk (16·C·S·4 B, e.g. 1 GiB at C=1k, S=16k). Causal tiling at chunk granularity skips about half the FLOPs that today's matmul path wastes on the masked triangle.

**Why it works at D=512 specifically:** every score element carries 2·D = 1,024 FLOPs per GEMM. Writing and reading the fp32 score chunk a few times costs little next to that, unlike at D=128, where flash fusion is essential.
- Raw arithmetic puts the 16k per-layer time at about 27 ms.
- Calibrated against Halo's own measured matmul path (6.73 ms at 4k, about 3.4× my raw model), it is about 90 ms, against about 315 ms on mem-efficient.

**Scoring properties:**
- It applies at every point where the base leaves the matmul budget, including 2k and 4k at max batch.
- Numerics are identical to the already-validated matmul path (`flash-attention.md:365`), so the loss check is low risk.
- It is about 150 lines inside an existing module, which helps LoC and modularity.
- It ships on Dec 6, which starts the uniqueness clock.
- Original framing for the writeup: "at D=512, flash fusion buys less than you think".

### 2. Fused, chunked, softcapped LM-head CE for `Gemma4ForConditionalGeneration`: 1–1.5 days, ≈1.03–1.06× at every point plus a large memory cut

- The reference row loads the multimodal wrapper, so **Halo forces the fused linear CE off** and the full 262k-vocab logits plane materializes (`agent-docs/optimization/liger-kernels.md:119-130`).
- Halo's fused head also refuses softcaps (`liger-kernels.md:104-110`), and Gemma 4 softcaps the final logits (`halo/models/head_transform.py:57-64`).
- Halo already ships a compiled, chunked head with softcap support for GRPO, `chunked_head_logprobs` (`halo/kernels/head_logprobs.py:415`). SFT CE is −mean of those log-probs at the label positions.
- Speed: a small but uniform gain. The logits plane is about 2–3 MB/token of the ~8.8 MiB/token, so cutting it removes several elementwise passes over 4.3G elements at 16k.
- Memory: probably enough to make **32k fit on the head**. That point is listed as head-only, not scored, but it is a strong writeup line.
- It compounds multiplicatively with #1 and is independent of it, so it is a second `submission`-quality module.

### 3. Host-sync and overhead audit of the 1k–2k steps: 1 day, 0–5% at 4 points

- About 0.2 s of a 0.25 s step at 1k/2k is fixed overhead. Those points are 40% of the geomean, and every rival scores 1.0 there.
- Profile one 1k step and look at:
  - the `.item()` syncs in mask analysis (`sdpa_flex_sliding.py:97, 165`), though the scored rows' global layers take no mask, so check whether the sliding masks still pay this per forward;
  - DeepEP dispatch latency;
  - the fused AdamW step.
- Speculative, but it is the only lever on the points everything else leaves at 1.0.

### 4. Raising `MATMUL_GLOBAL_BUDGET_BYTES`: 0.1 day, but a trap

- Setting it to about 7 GiB puts 8k batch 1 on the matmul path, about 1.4× there for a one-line change.
- But the head then needs about 32 GiB more at 8k, so it **OOMs at the base's max batch**, and "fits on the base, not on the head" fails the point (`judging.py:584-593`).
- Use #1 instead, which needs no budget.

### 5. Triton D=512 forward and backward (the current plan): 4+ days, 1.33–1.49× if it lands, high risk

- Worth it only as a stretch after #1 and #2 have shipped, and only the GQA-stacked forward first: forward FLOPs are about 29% of fwd+bwd.
- Its marginal gain over #1 is about 0 to +0.13 geomean, for 3–4 extra days.

### 6. Varlen `cu_seqlens` support: 0 scored value

- The rows are unpacked (`rows.yaml:58-62`). Keep it only for the RL writeup.

### Not worth it

- **torch.compile on the EP MoE**: Halo measured ≤1% (`agent-docs/optimization/torch-compile.md:3`).
- **MoE permute/grouped-GEMM work**: the 16k step is about 74% attention, and at 1k–2k the MoE compute is small next to fixed overhead. Little geomean leverage in 4 days.

## 6. Concrete changes to the plan

1. **Replace the day-1 gate.** Profile ep2 at 1k, 2k×max, 4k×max, 8k, 16k and 32k on 2×B300, and record which points the base fits and its max batches. Plug the measured breakdown into the §2 model. Gate on the predicted 10-point geomean, not on the 16k share.
2. **Dec 5–6: build alternative #1**, test it against the fp32 reference, and **push to the private repo on Dec 6** to start the uniqueness clock. Run `compare.py run gemma4-26b-a4b-sft-ep2 --points 16384x1` first.
3. **Dec 7: build alternative #2**, the softcapped chunked CE.
4. **Dec 8: one full sweep** (72 launches plus up to 36 probes; at about 1–2 min per launch that is roughly 2–3 h on 2×B300), then the loss check.
5. **Triton forward only if ahead.** Drop varlen from the opt-gemma critical path.
6. **Rewrite the writeup claim.** Cite FFPA, DualKV and FA3 #2467. Then say why in-tree cuBLAS recompute or the CE fusion is the better trade for Halo: zero dependencies, which matters because the rerun installs nothing (`competition/submission.yaml` §2); fp32-score numerics identical to the base; and a small LoC delta.
7. **Pick the headline point for `run.command`.** The judges rerun one point in 30 minutes (`competition/submission.yaml` §2), so make it 16k×1, the point with the largest and least noisy gain.
8. **Develop and tune on B300 (SM103) or at least B200**, not H100.

## 7. Open risks to check on day 1

- **The real `config.json`**: KV heads, `attention_k_eq_v`, `final_logit_softcapping`.
- **Does 32k fit on base 2×B300?** If it does, the geomean picture improves for every option.
- **The base's actual max batches** at 1k, 2k, 4k and 8k. They decide which points leave the matmul budget.
- **Modal B300**: capacity, and whether preemption can kill a multi-hour `compare.py` run.
- **Loss check**: Gemma 4 ep2's loss band at 1k is wide (floor 0.245, `rows.yaml:285`). At 8k and 16k there is no measured floor (5% or 35× the range), so keep fp32 softmax and the LSE.
