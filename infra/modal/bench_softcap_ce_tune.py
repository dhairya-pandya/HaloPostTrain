"""The softcap cross-entropy kernel (halo.kernels.softcap_cross_entropy) alone at 8,192 rows of Gemma 4's vocabulary,
across block sizes and warp counts. Prints one JSON line per launch shape, prefixed "RESULT "."""

import json
import statistics

import torch

from halo.kernels import softcap_cross_entropy as module

ROWS, VOCAB = 8192, 262144

plane = (torch.randn(ROWS, VOCAB, device="cuda") * 3).bfloat16()
targets = torch.randint(0, VOCAB, (ROWS,), device="cuda")
count = torch.tensor(float(ROWS), device="cuda")
outs = [torch.empty(ROWS, device="cuda") for _ in range(3)]
print("RESULT " + json.dumps({"gpu": torch.cuda.get_device_name()}), flush=True)
for block, warps in ((256, 2), (512, 4), (512, 8), (1024, 4), (1024, 8), (1024, 16), (2048, 8), (2048, 16)):
    if True:
        def launch():
            work = plane.clone()
            module._softcap_cross_entropy_kernel[(ROWS,)](
                work, targets, count, *outs, VOCAB, work.stride(0), 30.0, -100, BLOCK=block, num_warps=warps
            )
        clone = []
        for _ in range(5):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); work = plane.clone(); e.record(); torch.cuda.synchronize(); clone.append(s.elapsed_time(e))
        try:
            launch()
            times = []
            for _ in range(10):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); launch(); e.record(); torch.cuda.synchronize(); times.append(s.elapsed_time(e))
            ms = statistics.median(times) - statistics.median(clone)
            print("RESULT " + json.dumps({"block": block, "warps": warps, "kernel_ms": round(ms, 3)}), flush=True)
        except Exception as error:  # a launch shape the compiler refuses
            print("RESULT " + json.dumps({"block": block, "warps": warps, "error": str(error)[:200]}), flush=True)
