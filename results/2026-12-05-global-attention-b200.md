# Gemma 4 global-layer attention on one B200 (2026-12-05)

One global layer of Gemma 4 26B-A4B, forward + backward, attention alone: 16 query heads, 2 KV heads, head_dim 512,
`scaling` 1.0, bf16, q and k RMS-normed, causal, no mask, flash SDPA off as the Gemma 4 loader leaves it. Run with
`team/infra/modal/bench_global_attention.py` on a Modal B200 (torch 2.11.0+cu130), halo-private `opt-gemma` at
`8eeaa78e`. Median of 10 timed steps after 3 warm-up steps. Peak is the memory the step allocates above its inputs.
Raw lines: [`2026-12-05-global-attention-b200.jsonl`](2026-12-05-global-attention-b200.jsonl).

These are kernel numbers, not step times: the reference row runs on 2x B300 and its step holds far more than five
attention layers. The end-to-end effect has to come from `compare.py` on the row.

| Batch x tokens | Path before the change | Stock SDPA (ms) | Matmul (ms) | Chunked (ms) | Chunked vs stock | Peak GiB stock / matmul / chunked |
| --- | --- | --- | --- | --- | --- | --- |
| 1 x 4,096 | matmul (within budget) | 19.96 | 7.11 | 8.84 | 2.26x | 0.47 / 4.01 / 2.14 |
| 1 x 8,192 | stock SDPA | 67.35 | 28.97 | 21.17 | 3.18x | 0.89 / 16.05 / 2.78 |
| 2 x 8,192 | stock SDPA | 125.89 | 57.91 | 37.42 | 3.36x | 1.74 / 32.03 / 3.13 |
| 1 x 16,384 | stock SDPA | 247.04 | 108.61 | 67.51 | 3.66x | 1.74 / 64.22 / 3.10 |
| 1 x 32,768 | stock SDPA | 956.16 | not run (saves 96 GiB) | 254.79 | 3.75x | 3.43 / - / 3.65 |

- Past the budget, chunked attention is 3.2x to 3.75x faster than the stock SDPA these layers fell back to, at 1.4 to
  1.9 GiB more peak memory per layer at 8k to 16k and 0.2 GiB more at 32k.
- At 8k and longer it is also faster than raising the matmul budget would be (1.37x to 1.61x), at a fraction of the
  memory. At 4k, within the budget, the matmul path stays faster (7.11 vs 8.84 ms), so the dispatch keeps it there.

Error against fp64 (relative Frobenius norm, bf16 inputs):

| Tokens | Path | out | dq | dk | dv |
| --- | --- | --- | --- | --- | --- |
| 4,096 | stock SDPA | 0.01217 | 0.03457 | 0.03460 | 0.01235 |
| 4,096 | matmul | 0.01222 | 0.03413 | 0.03413 | 0.01224 |
| 4,096 | chunked | 0.01222 | 0.03408 | 0.03408 | 0.01224 |
| 8,192 | stock SDPA | 0.01247 | 0.03443 | 0.03445 | 0.01266 |
| 8,192 | matmul | 0.01251 | 0.03399 | 0.03398 | 0.01255 |
| 8,192 | chunked | 0.01251 | 0.03395 | 0.03393 | 0.01255 |

Chunked attention's error matches the matmul path's, and its query and key gradients are slightly closer to fp64 than
stock SDPA's.
