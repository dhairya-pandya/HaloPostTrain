# gemma4-26b-a4b-sft-ep2, full row, on 2x B200 (2026-12-05)

`compare.py run gemma4-26b-a4b-sft-ep2` at 3 repeats per side, base `b33183ca` (Halo competition branch), head
`00c9c97a` (opt-gemma: chunked global attention), on a Modal 2x B200 node through `team/infra/modal/compare_row.py`.
The row is defined on 2x B300 (288 GB per GPU); a B200 has 180 GB, so 16k and 32k do not fit and the largest batches
are smaller than on B300. This is a B200 measurement, not the judged one.
Raw result: [`2026-12-05-gemma4-sft-ep2-row-b200.result.json`](2026-12-05-gemma4-sft-ep2-row-b200.result.json).

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB base / head |
| --- | --- | --- | --- | --- |
| 1k, batch 1 | 4,114.3 | 4,121.9 | within noise (1.0) | 101.7 / 101.7 |
| 1k, largest batch (8) | 13,810.0 | 13,819.2 | within noise (1.0) | 154.4 / 154.4 |
| 2k, batch 1 | 7,559.2 | 7,661.6 | within noise (1.0) | 101.7 / 101.7 |
| 2k, largest batch (4) | 15,038.5 | 15,049.0 | within noise (1.0) | 157.8 / 157.8 |
| 4k, batch 1 | 11,095.3 | 11,171.7 | within noise (1.0) | 121.7 / 121.8 |
| 4k, largest batch (2) | 11,549.0 | 13,674.9 | **1.184x** | 151.5 / 150.4 |
| 8k, batch 1 (also the largest batch) | 9,710.0 | 13,381.4 | **1.378x** | 151.5 / 150.3 |
| 16k, batch 1 and largest | - | - | does not fit on either side | - |
| 32k, batch 1 and largest | - | - | does not fit on either side | - |

- Result block: baseline 9,692.6, value 10,394.9 tokens/s/GPU, **gain 1.0725 (+7.25%)**, the geometric mean over the
  7 points both sides fit. Verdict pass; every check passed on every repeat.
- The two gains are exactly the points past the global-layer matmul budget. The other five run the same code on both
  sides, and the kit scores them 1.0.
- Run wall time 5,955 s.

Step-1 numbers the kit prints and does not judge, worth a look:
- At 4k x 2 the step-1 loss is 6.8189 on the base and 6.8347 on the head (+0.23%), and the step-1 gradient norm
  1,313 (1,303 to 1,337) against 880.7. At 8k x 1: 6.6957 against 6.6925, and 336.9 against 322.6. The base varies
  across its repeats at both points (its SDPA fallback is not deterministic); the head repeats exactly.
- At 1k x 1, where both sides run the same code, the gradient norm also differs (828 against 815), so step-1 norms
  are sensitive to run-to-run noise. The loss means over steps 2 to 25 stay within the kit's band at every point.
- Not settled here: which side is closer to an fp32 forward at 4k x 2.
