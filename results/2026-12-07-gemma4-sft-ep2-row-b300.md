# gemma4-26b-a4b-sft-ep2, full row on 2x B300, the row's own hardware (2026-12-07)

`compare.py run gemma4-26b-a4b-sft-ep2` at 3 repeats per side, base `b33183ca`, head `478d0ec4` (opt-gemma: chunked
global attention and the fused softcapped head; the same code as `eaa1582a`), on a Modal 2x B300 node (268.6 GiB per
GPU) through `team/infra/modal/compare_row.py`, deployed and spawned so the run does not depend on a laptop.
Raw result: [`2026-12-07-gemma4-sft-ep2-row-b300.result.json`](2026-12-07-gemma4-sft-ep2-row-b300.result.json).

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB base / head |
| --- | --- | --- | --- | --- |
| 1k, batch 1 | 4,431.5 | 4,413.6 | within noise (1.0) | 101.7 / 100.3 |
| 1k, largest batch (16) | 16,444.5 | 17,025.2 | 1.035x | 230.9 / 208.2 |
| 2k, batch 1 | 8,234.4 | 8,169.4 | within noise (1.0) | 101.7 / 100.3 |
| 2k, largest batch (8) | 16,976.5 | 19,109.2 | 1.126x | 224.9 / 200.0 |
| 4k, batch 1 | 12,056.9 | 12,160.7 | within noise (1.0) | 121.7 / 117.5 |
| 4k, largest batch (5) | 3,411.6 | 19,163.5 | 5.617x | 261.6 / 230.3 |
| 8k, batch 1 | 10,275.2 | 14,758.7 | 1.436x | 151.4 / 139.5 |
| 8k, largest batch (2) | 11,566.6 | 17,067.0 | 1.476x | 225.0 / 200.1 |
| 16k, batch 1 (also the largest batch) | 8,141.0 | 14,924.1 | **1.833x** | 225.1 / 200.2 |
| 32k, batch 1 and largest | - | - | does not fit on either side | - |

- Result block: baseline 9,045.6, value 12,959.6 tokens/s/GPU, **gain 1.4327 (+43.3%)** over the 9 points both sides
  fit. Verdict pass; every check passed on every repeat. Run wall time 6,922 s.
- **4k batch 5 is the base at the memory edge.** The base reserves 264.9 of 268.6 GiB there, and its three repeats
  run 2,832, 3,412 and 3,516 tokens/s/GPU, against 12,057 at batch 1. The head reserves 236 GiB and runs 19,144 to
  19,192. The kit chose batch 5 by probing the base, so the point counts as measured. Counted as 1.0, the gain over
  the other points would be 1.1827.
- 16k fits here on both sides, and gives the largest clean speedup, 1.833x: past the matmul budget, chunked
  attention matters most at the longest length.
- The largest batches are larger than on B200 (1k: 16 vs 8; 2k: 8 vs 4; 4k: 5 vs 2; 8k: 2 vs 1).
- Two earlier launches of this row were cancelled when the laptop running `modal run` slept; the kit reused their
  batch probes.
- Modal cost of the B300 runs: about $38 (billing report, Dec 6 to 7).
