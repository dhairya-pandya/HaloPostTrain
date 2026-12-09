# 1.83x faster Gemma 4 SFT at 16k tokens in Halo: chunked global attention and a fused softcapped head

Halo Competition, track **opt-gemma** (SFT step time), model `google/gemma-4-26B-A4B-it`.
Team lead: @dhairya-pandya. Team: @dhairya-pandya, @rounak-agl, @ByteKnight28.

**Result:** on the reference row `gemma4-26b-a4b-sft-ep2` on its own hardware, 2x B300, throughput rises from
9,045.6 to 12,959.6 tokens/s/GPU, a gain of **1.4327** over the row's points (3 repeats per side).
- 16k tokens runs **1.833x** faster, and 8k runs 1.436x (batch 1) and 1.476x (batch 2) faster.
- One point, 4k at batch 5, runs 5.617x faster, mostly because the base runs at the edge of the GPU's memory there.
  Counted as 1.0, the gain is 1.1827.
- Peak memory is lower at every point, and every check of the reference kit passed on every repeat.

Code: branch `opt-gemma` of our public Halo fork, [dhairya-pandya/halo](https://github.com/dhairya-pandya/halo/tree/opt-gemma),
against Halo's competition branch at `b33183ca`.

## What we changed and why

Two costs in a Gemma 4 26B-A4B SFT step grow with sequence length and have nothing to do with the model's
experts.

**1. Global-layer attention.** Gemma 4 interleaves sliding-window layers with global layers. The global layers use a
head dimension of 512, and Halo's Gemma 4 loader runs attention without flash SDPA. So Halo ran these layers with an
eager matmul path up to a memory budget, and with stock PyTorch SDPA past it. The SDPA fallback at head_dim 512 is slow, and
an SFT step at 8k tokens is past the budget.

`halo/models/attention/chunked_causal.py` computes causal attention in query chunks, so no full score matrix is ever
held, and `sdpa_flex_sliding.py` dispatches the global layers to it past the matmul budget. Within the budget the
matmul path stays, since it is faster there.

**2. The softcapped LM head.** `Gemma4ForConditionalGeneration` multiplies the final hidden states by a head of
262,144 vocabulary entries, softcaps the bf16 logits (`30 * tanh(x / 30)`) and then takes the cross-entropy. At 8k
tokens that is a 4 GiB bf16 logit tensor, plus its softcapped copy, its fp32 upcast and their gradients. Halo's
Liger fused cross-entropy cannot apply: Gemma 4's model class is a multimodal wrapper, which Halo's Liger dispatch
skips.

`halo/kernels/softcap_cross_entropy.py` keeps the head's one GEMM and replaces everything after it with one Triton
program per row. It softcaps in fp32 and takes the log-sum-exp, the loss, the token accuracy and the entropy in a
single pass. A second pass over the same row writes the gradient of the loss with respect to the raw logits, in
bf16, over the logits themselves. The backward is then the head's two GEMMs.
- Because the softcap bounds every logit by 30, the log-sum-exp can use a fixed shift instead of a running maximum.
- `halo/models/families/gemma4.py` patches the model class's forward for a training call that asks for no logits.
  Every other call runs the upstream forward unchanged.
- The SFT trainer asks for that path when the run requests Liger, which the reference row's config does. Without
  this, Halo's loader turned TRL's Liger flag back off, so the fused head would never run.

## Results

### The reference row (the judged measurement)

`python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base b33183ca...`, on a 2x B300 node,
3 interleaved repeats per side, seed 42, 25 steps per launch on `HuggingFaceH4/ultrachat_200k`.

| Point | Base tokens/s/GPU | Ours tokens/s/GPU | Judged | Peak GiB base / ours |
| --- | --- | --- | --- | --- |
| 1k, batch 1 | 4,431.5 | 4,413.6 | within noise (1.0) | 101.7 / 100.3 |
| 1k, largest batch (16) | 16,444.5 | 17,025.2 | 1.035x | 230.9 / 208.2 |
| 2k, batch 1 | 8,234.4 | 8,169.4 | within noise (1.0) | 101.7 / 100.3 |
| 2k, largest batch (8) | 16,976.5 | 19,109.2 | 1.126x | 224.9 / 200.0 |
| 4k, batch 1 | 12,056.9 | 12,160.7 | within noise (1.0) | 121.7 / 117.5 |
| 4k, largest batch (5) | 3,411.6 | 19,163.5 | 5.617x | 261.6 / 230.3 |
| 8k, batch 1 | 10,275.2 | 14,758.7 | **1.436x** | 151.4 / 139.5 |
| 8k, largest batch (2) | 11,566.6 | 17,067.0 | **1.476x** | 225.0 / 200.1 |
| 16k, batch 1 and largest (1) | 8,141.0 | 14,924.1 | **1.833x** | 225.1 / 200.2 |
| 32k | - | - | does not fit on either side | - |

![Reference row on 2x B300: tokens per second per GPU, base against ours, with the judged ratio](https://huggingface.co/spaces/codingpanda06/halo-opt-gemma/resolve/main/charts/opt-throughput.svg)

The gain is the geometric mean over the 9 points both sides fit, with a point inside its noise margin counted as
1.0. The kit's checks passed on every repeat: finite loss, identical batches, data order, step-1 loss, loss band and
loss mean.

- **Where the gains are:** past the global layers' matmul budget. 16k is where chunked attention matters most.
  Below the budget, at batch 1, both sides run the same attention code, and the fused head's saving is within noise.
  At the largest batches up to 2k, the lower memory of the fused head shows as 1.035x and 1.126x.
- **4k at batch 5:** the base reserves 264.9 of the GPU's 268.6 GiB, and its three repeats run 2,832 to 3,516
  tokens/s/GPU, against 12,057 at batch 1. Ours reserves 236 GiB and runs 19,144 to 19,192. The kit picked batch 5
  by probing the base, so the point is measured as the rules define it. But its 5.617x is the base struggling at the
  memory edge, not our kernels being 5.6x faster. Counted as 1.0, the gain is 1.1827.
- **On 2x B200,** where 16k and 32k fit on neither side, an earlier full row measured a gain of 1.0815 (1.220x at 4k
  batch 2, 1.419x at 8k). Chunked attention alone measured 1.0725 there.

### The parts on their own (one B200)

Global-layer attention, forward and backward of one layer (16 query heads, 2 KV heads, head_dim 512, bf16, causal):

| Batch x tokens | Stock SDPA (ms) | Matmul (ms) | Chunked (ms) | Chunked vs SDPA |
| --- | --- | --- | --- | --- |
| 1 x 8,192 | 67.35 | 28.97 | 21.17 | 3.18x |
| 2 x 8,192 | 125.89 | 57.91 | 37.42 | 3.36x |
| 1 x 16,384 | 247.04 | 108.61 | 67.51 | 3.66x |
| 1 x 32,768 | 956.16 | not run (needs 96 GiB more) | 254.79 | 3.75x |

![One global attention layer on one B200: stock SDPA against the chunked kernel](https://huggingface.co/spaces/codingpanda06/halo-opt-gemma/resolve/main/charts/opt-attention.svg)

The softcapped head, forward and backward (hidden 2,816, vocabulary 262,144, half the positions labelled):

| Tokens | Unfused (ms) | Fused (ms) | The head's GEMMs alone (ms) | Peak GiB unfused / fused |
| --- | --- | --- | --- | --- |
| 4,096 | 23.27 | 14.33 | 11.47 | 8.0 / 3.4 |
| 8,192 | 46.54 | 29.77 | 26.01 | 16.0 / 5.5 |
| 16,384 | 94.51 | 57.13 | 50.48 | 32.0 / 9.5 |

![Softcapped head on one B200: time and peak memory, unfused against fused](https://huggingface.co/spaces/codingpanda06/halo-opt-gemma/resolve/main/charts/opt-head.svg)

### Numerics

- **Chunked attention vs fp64:** the same error as the matmul path. Its query and key gradients are slightly closer
  to fp64 than stock SDPA's (8k: 0.03395 vs 0.03443 relative error for dq).
- **The fused head vs an fp32 head at 8k:** its loss is closer (absolute error 9.5e-6 vs 7.7e-4), because it
  softcaps in fp32 where the stock head softcaps in bf16. The gradient error is the same.
- **The patched model forward:** the loss and every parameter's gradient stay within the upstream bf16 forward's own
  error against an fp32 copy.

## How to reproduce

Inside the public Halo image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), from the root of the `opt-gemma`
checkout, on 2 GPUs:

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

One launch takes about a minute on B300. The full row, base and head interleaved:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base b33183caa566f75af85d7d9d71b53f28ac91bd47
python scripts/benchmarks/reference/compare.py report <scratch>/results/gemma4-26b-a4b-sft-ep2
```

Tests:
- CPU, under Triton's interpreter against fp64: `tests/cpu/kernels/test_chunked_causal.py`,
  `tests/cpu/kernels/test_softcap_cross_entropy.py`, `tests/cpu/model_loading/test_gemma4_fused_head_request.py`.
- GPU: `tests/gpu/kernels/test_sdpa_flex_sliding.py`, `tests/gpu/kernels/test_softcap_cross_entropy.py`.

## Limits

- **32k does not fit on either side** on 2x B300, so the row records it as not fitting.
- **The 4k batch 5 point** depends on the base running at the edge of the GPU's memory (see Results).
- **Short sequences:** at 1k to 4k tokens with batch 1, the change neither helps nor hurts beyond noise.
- **Where the fused head applies:** only to a training forward with labels and `skip_logits`, a softcap of at most
  40 and a plain bias-free `lm_head`.
- **Step-1 numbers the kit prints and does not judge** differ at some points, for example the gradient norm at 4k
  batch 2 on B200 (1,349 on the base, 868 on ours). The base varies across its repeats there; ours repeats exactly.
  The loss checks pass at every point.

## Third-party materials

Nothing beyond Halo itself, PyTorch and Triton, both in the public Halo image, and the reference row's public model
and dataset.

## Platforms used

- **Modal.** Every GPU measurement in this writeup ran on Modal, through small team scripts that run the reference
  kit unchanged inside the public Halo image. That covers the reference rows and previews on 2x B200 and 2x B300, the kernel
  benchmarks and the GPU tests on one B200. The judged row ran on 2x B300. The model weights and the kit's scratch space lived on a Modal volume,
  so the checkpoint downloaded once.
  - **How much:** about $108 of Modal credits for this track through Dec 7: about $105 for reference-row runs and
    previews (about $38 of it the B300 row), and $2.24 for GPU tests and kernel benchmarks.
  - **Why:** on-demand 2-GPU Blackwell nodes, the same GPU count as the reference row. A detached run keeps going
    when a laptop loses its connection.

## How we worked

We built this with a coding agent (Claude Code). Its session logs, with emails, handles and keys redacted, are in
[`trajectories.tar.gz`](https://huggingface.co/spaces/codingpanda06/halo-opt-gemma/blob/main/trajectories.tar.gz) in this Space, and in
`competition/trajectories.tar.gz` on the `opt-gemma` branch.
