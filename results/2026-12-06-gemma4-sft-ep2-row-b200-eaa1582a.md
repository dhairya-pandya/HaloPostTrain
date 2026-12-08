# gemma4-26b-a4b-sft-ep2, full row with the fused head, on 2x B200 (2026-12-06)

`compare.py run gemma4-26b-a4b-sft-ep2` at 3 repeats per side, base `b33183ca`, head `eaa1582a` (opt-gemma: chunked
global attention and the fused softcapped head), on a Modal 2x B200 node through `team/infra/modal/compare_row.py`.
As in the [first row](2026-12-05-gemma4-sft-ep2-row-b200.md), 16k and 32k do not fit on a B200; this is a B200
measurement, not the judged one on 2x B300.
Raw result: [`2026-12-06-gemma4-sft-ep2-row-b200-eaa1582a.result.json`](2026-12-06-gemma4-sft-ep2-row-b200-eaa1582a.result.json).

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB base / head | Speedup at `00c9c97a` |
| --- | --- | --- | --- | --- | --- |
| 1k, batch 1 | 4,454.4 | 4,402.7 | within noise (1.0) | 101.7 / 100.3 | 1.0 |
| 1k, largest batch (8) | 13,772.4 | 13,972.8 | within noise (1.0) | 154.4 / 143.6 | 1.0 |
| 2k, batch 1 | 8,556.4 | 8,243.8 | within noise (1.0) | 101.7 / 100.3 | 1.0 |
| 2k, largest batch (4) | 15,399.1 | 15,713.8 | within noise (1.0) | 157.8 / 147.1 | 1.0 |
| 4k, batch 1 | 11,721.7 | 11,881.3 | within noise (1.0) | 121.7 / 117.5 | 1.0 |
| 4k, largest batch (2) | 12,218.3 | 14,903.5 | **1.220x** | 151.5 / 139.7 | 1.184x |
| 8k, batch 1 (also the largest batch) | 9,964.3 | 14,134.5 | **1.419x** | 151.4 / 139.5 | 1.378x |
| 16k, 32k | - | - | does not fit on either side | - | - |

- Result block: baseline 10,206.1, value 11,037.7 tokens/s/GPU, **gain 1.0815 (+8.15%)** over the 7 points both
  sides fit, against 1.0725 at `00c9c97a`. Every check passed on every repeat.
- The base measured faster than in the first row at most points (8k: 9,964 against 9,710), so the speedups are not
  a subtraction of the two rows; each is base and head interleaved in the same run.
- The fused head lowers peak memory at every point, from 1.4 GiB at 1k x 1 to 11.9 GiB at 4k x 2. Its throughput at 1k to 4k batch 1 stays within
  noise, as the 2-repeat preview showed at 1k x 8.
- Step-1 numbers, printed and not judged: at 4k x 2 the gradient norm is 1,349 (1,337 to 1,370) on the base against
  868 on the head, as in the first row; the base's SDPA fallback varies across repeats there and the head repeats
  exactly. The update record matches the first base repeat at every point (627 parameters on both sides).
- The first launch lost its local Modal connection after the batch probes; the rerun, detached, reused those probes.
