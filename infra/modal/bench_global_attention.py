"""Gemma 4 26B-A4B global-layer attention, forward + backward: stock SDPA (what an unmasked global layer past the
matmul budget ran before), Halo's matmul attention, and chunked causal attention. Shape per layer: 16 query heads,
2 KV heads, head_dim 512, scaling 1.0, bf16, q and k RMS-normed as Gemma 4's q/k norms leave them.

Prints one JSON line per measurement, prefixed "RESULT ".
"""

import json
import statistics

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention.chunked_causal import chunked_causal_attention
from halo.models.attention.sdpa_flex_sliding import _SAVED_BYTES_PER_SCORE, _matmul_global_attention

HEADS, KV_HEADS, DIM = 16, 2, 512
SHAPES = [(1, 4096), (1, 8192), (2, 8192), (1, 16384), (1, 32768)]
ERROR_SHAPES = [(1, 4096), (1, 8192)]
MATMUL_MAX_SAVED = 40 * 2**30
WARMUP, ITERS = 3, 10


class GlobalLayer(torch.nn.Module):
    is_causal = True
    num_key_value_groups = HEADS // KV_HEADS


LAYER = GlobalLayer()


def stock_sdpa(q, k, v):
    return ALL_ATTENTION_FUNCTIONS["sdpa"](LAYER, q, k, v, None, scaling=1.0)[0]


def matmul(q, k, v):
    return _matmul_global_attention(q, k, v, None, 1.0, True)


def chunked(q, k, v):
    return chunked_causal_attention(q, k, v, 1.0)


def reference(q, k, v):
    group = HEADS // KV_HEADS
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)
    return out.transpose(1, 2)


def inputs(batch, seq, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rms_normed(*shape):
        x = torch.randn(*shape, device="cuda", generator=g)
        return x * x.pow(2).mean(-1, keepdim=True).rsqrt()

    q = rms_normed(batch, HEADS, seq, DIM)
    k = rms_normed(batch, KV_HEADS, seq, DIM)
    v = torch.randn(batch, KV_HEADS, seq, DIM, device="cuda", generator=g)
    grad = torch.randn(batch, seq, HEADS, DIM, device="cuda", generator=g)
    return (q, k, v), grad


def run(fn, tensors, grad, dtype):
    leaves = [t.to(dtype).detach().requires_grad_() for t in tensors]
    out = fn(*leaves)
    out.backward(grad.to(out.dtype))
    return out.detach(), [leaf.grad for leaf in leaves]


def time_and_memory(fn, tensors, grad):
    leaves = [t.to(torch.bfloat16).detach().requires_grad_() for t in tensors]
    grad = grad.to(torch.bfloat16)

    def step():
        for leaf in leaves:
            leaf.grad = None
        fn(*leaves).backward(grad)

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    times = []
    for _ in range(ITERS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times), min(times), peak


def rel(got, want):
    return ((got.double() - want).norm() / want.norm()).item()


def emit(**fields):
    print("RESULT " + json.dumps(fields), flush=True)


def main():
    # The Gemma 4 loader turns flash SDPA off process-wide, which leaves SDPA on its mem-efficient kernel here.
    torch.backends.cuda.enable_flash_sdp(False)
    emit(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    impls = {"stock_sdpa": stock_sdpa, "matmul": matmul, "chunked": chunked}

    for batch, seq in ERROR_SHAPES:
        tensors, grad = inputs(batch, seq)
        ref_out, ref_grads = run(reference, tensors, grad, torch.float64)
        for name, fn in impls.items():
            out, grads = run(fn, tensors, grad, torch.bfloat16)
            emit(
                kind="error_vs_fp64",
                impl=name,
                batch=batch,
                seq=seq,
                out=rel(out, ref_out),
                dq=rel(grads[0], ref_grads[0]),
                dk=rel(grads[1], ref_grads[1]),
                dv=rel(grads[2], ref_grads[2]),
            )
            del out, grads
        del ref_out, ref_grads, tensors, grad
        torch.cuda.empty_cache()

    for batch, seq in SHAPES:
        tensors, grad = inputs(batch, seq)
        for name, fn in impls.items():
            saved = batch * HEADS * seq * seq * _SAVED_BYTES_PER_SCORE
            if name == "matmul" and saved > MATMUL_MAX_SAVED:
                continue
            try:
                median_ms, min_ms, peak = time_and_memory(fn, tensors, grad)
                emit(
                    kind="fwd_bwd",
                    impl=name,
                    batch=batch,
                    seq=seq,
                    median_ms=round(median_ms, 3),
                    min_ms=round(min_ms, 3),
                    peak_gib=round(peak / 2**30, 3),
                )
            except torch.OutOfMemoryError:
                emit(kind="fwd_bwd", impl=name, batch=batch, seq=seq, error="out of memory")
            torch.cuda.empty_cache()
        del tensors, grad
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
