# Gemma 4's softcapped head on the fused plane kernel, one B200 (2026-12-05)

`halo/kernels/softcap_cross_entropy.py` on opt-gemma `ffbb8d62`: one head GEMM, then one Triton program per row that
softcaps in fp32 and takes the loss, token accuracy and entropy in one pass, and writes the gradient over the bf16
plane in place; the backward is the head's two GEMMs over it. Measured with `team/infra/modal/bench_lm_head.py`
(Gemma 4's head: hidden 2,816, vocabulary 262,144, softcap 30, bf16, half the positions labelled), median of 8 timed
steps. Raw lines: [`2026-12-05-softcap-head-b200.jsonl`](2026-12-05-softcap-head-b200.jsonl).

| Tokens | Unfused head today (ms) | Fused plane (ms) | Three GEMMs alone (ms) | Speedup | Peak GiB unfused / fused |
| --- | --- | --- | --- | --- | --- |
| 4,096 | 23.27 | 14.33 | 11.47 | 1.62x | 8.0 / 3.4 |
| 8,192 | 46.54 | 29.77 | 26.01 | 1.56x | 16.0 / 5.5 |
| 16,384 | 94.51 | 57.13 | 50.48 | 1.65x | 32.0 / 9.5 |

Error against the same head in fp32 (bf16 inputs):

| Tokens | Path | Loss, absolute | Hidden grad, rel. Frobenius | Weight grad, rel. Frobenius |
| --- | --- | --- | --- | --- |
| 8,192 | unfused | 7.7e-4 | 2.32e-3 | 2.27e-3 |
| 8,192 | fused plane | 9.5e-6 | 2.32e-3 | 2.27e-3 |

- The fused head sits within 4 to 7 ms of the GEMM floor. It saves about 17 ms of the head at 8k, which was 47 ms of
  a step of about 620 ms on this row.
- Its loss is nearer fp32 than today's, which softcaps in bf16; the gradients' error is the same.
- Kernel launch shape: 1,024 vocabulary entries per block, 8 warps, the fastest of the shapes swept with
  `team/infra/modal/bench_softcap_ce_tune.py`.
- Tests: `tests/cpu/kernels/test_softcap_cross_entropy.py` (interpreted, against fp64) and
  `tests/gpu/kernels/test_softcap_cross_entropy.py` (the kernel at the full vocabulary, and the patched
  `Gemma4ForConditionalGeneration` forward against upstream in bf16) pass on a Modal B200.

## End to end, 2-repeat preview on 2x B200 (not a judged result)

`compare_row.py --points 8192x1,1024x8 --preview 2`, base `b33183ca`.

| Head | 8k x 1 speedup | 1k x 8 speedup | Peak GiB at 8k x 1, base / head | at 1k x 8 |
| --- | --- | --- | --- | --- |
| `ffbb8d62` | 1.376 | 1.015 | 151.4 / 150.3 | 154.4 / 154.4 |
| `eaa1582a` | **1.403** | 1.026 (within noise, scored 1.0) | 151.4 / **139.5** | 154.4 / **143.6** |

- At `ffbb8d62` the fused head never ran: the load turns TRL's `use_liger_kernel` back off when Liger's fused loss is
  not applied, so the trainer never sent `skip_logits`. The unchanged peak memory showed it. `eaa1582a` stamps the
  model at load and the SFT trainer asks for the fused head from the stamp; peak memory then drops about 11 GiB.
- Every check passed at both points. The 1k x 8 gain (about 2.6%) sits inside the kit's noise margin, so it counts as
  1.0; at 8k the head adds about 2 points on top of chunked attention (1.378 before it in the full row).
