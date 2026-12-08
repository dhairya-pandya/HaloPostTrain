"""Gemma 4 26B-A4B's head and loss for one rank's micro-batch, forward + backward, as the reference row runs it today
and as a fused, softcapped head would: hidden 2816, vocabulary 262,144, final-logit softcap 30, bf16, about half the
positions labelled (train_on_completions_only).

- unfused: Gemma4ForConditionalGeneration's head (lm_head, then the softcap in bf16), transformers' ForCausalLMLoss
  under Halo's scoped Liger cross-entropy (fp32 upcast of the plane), then the trainer's loss metrics (argmax and
  entropy over the plane, no grad), as halo/trainers/sft.py records them.
- fused: Liger's LigerForCausalLMLoss with final_logit_softcapping and token accuracy, no logits plane.
- chunked / chunked_entropy: Halo's chunked_head_logprobs, which recomputes each chunk's logits in the backward.
- plane: halo.kernels.softcap_cross_entropy (opt-gemma), one head GEMM and one Triton pass over the bf16 plane that
  writes the gradient in place, with token accuracy and entropy.
- gemm_floor: the head's three GEMMs alone, no softcap, loss or metrics: the floor any head path pays.

Prints one JSON line per measurement, prefixed "RESULT ".
"""

import json
import statistics

import torch
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from transformers.loss.loss_utils import ForCausalLMLoss
from trl.trainer.utils import entropy_from_logits

from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.kernels.softcap_cross_entropy import softcap_linear_cross_entropy
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy

HIDDEN, VOCAB, SOFTCAP = 2816, 262144, 30.0
SEQS = [4096, 8192, 16384]
WARMUP, ITERS = 2, 8


def inputs(seq, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(1, seq, HIDDEN, device="cuda", generator=g, dtype=torch.bfloat16)
    weight = (torch.randn(VOCAB, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    labels = torch.randint(0, VOCAB, (1, seq), device="cuda", generator=g)
    labels[torch.rand(1, seq, device="cuda", generator=g) < 0.5] = -100
    return hidden, weight, labels


def unfused(hidden, weight, labels):
    logits = hidden @ weight.t()
    logits = torch.tanh(logits / SOFTCAP) * SOFTCAP
    loss = ForCausalLMLoss(logits, labels, VOCAB)
    with torch.no_grad():
        shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
        mask = shift_labels != -100
        accuracy = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum() / mask.sum()
        entropy = (entropy_from_logits(shift_logits) * mask).sum() / mask.sum()
    return loss, accuracy, entropy


def fused(hidden, weight, labels):
    result = LigerForCausalLMLoss(
        hidden_states=hidden,
        lm_head_weight=weight,
        labels=labels,
        hidden_size=HIDDEN,
        final_logit_softcapping=SOFTCAP,
        return_token_accuracy=True,
    )
    loss, _, accuracy, _ = unpack_cross_entropy_result(result)
    return loss, accuracy, None


def _chunked(hidden, weight, labels, entropy):
    targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
    logps, ent = chunked_head_logprobs(hidden, weight, targets, None, 1.0, softcap=SOFTCAP, compute_entropy=entropy)
    mask = targets != -100
    count = mask.sum()
    loss = -logps.masked_fill(~mask, 0).sum() / count
    entropy_mean = None if ent is None else (ent * mask).sum() / count
    return loss, torch.zeros((), device=hidden.device), entropy_mean


def chunked(hidden, weight, labels):
    return _chunked(hidden, weight, labels, False)


def chunked_entropy(hidden, weight, labels):
    return _chunked(hidden, weight, labels, True)


def plane(hidden, weight, labels):
    targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
    return softcap_linear_cross_entropy(hidden, weight, targets, SOFTCAP)


def fp32_head(hidden, weight, labels):
    logits = torch.tanh((hidden @ weight.t()) / SOFTCAP) * SOFTCAP
    targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
    loss = torch.nn.functional.cross_entropy(logits.view(-1, VOCAB), targets.reshape(-1), ignore_index=-100)
    return loss, torch.zeros((), device=hidden.device), None


def gemm_floor(hidden, weight, labels):
    logits = hidden @ weight.t()
    # A stand-in loss whose gradient is a ready bf16 plane, so only the two backward GEMMs follow.
    return _PlaneLoss.apply(logits), torch.zeros((), device=hidden.device), None


class _PlaneLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        ctx.save_for_backward(logits)
        return logits.new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        (logits,) = ctx.saved_tensors
        return logits


def step(fn, hidden, weight, labels):
    h, w = hidden.detach().requires_grad_(), weight.detach().requires_grad_()
    loss, accuracy, entropy = fn(h, w, labels)
    loss.backward()
    return loss.detach(), accuracy, entropy, h.grad, w.grad


def measure(fn, hidden, weight, labels):
    for _ in range(WARMUP):
        step(fn, hidden, weight, labels)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step(fn, hidden, weight, labels)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    times = []
    for _ in range(ITERS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step(fn, hidden, weight, labels)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times), peak


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def emit(**fields):
    print("RESULT " + json.dumps(fields), flush=True)


def main():
    patch_loss_utils_cross_entropy()
    emit(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    for seq in SEQS:
        hidden, weight, labels = inputs(seq)
        ref = step(unfused, hidden, weight, labels)
        got = step(chunked_entropy, hidden, weight, labels)
        new = step(plane, hidden, weight, labels)
        emit(
            kind="agreement_plane",
            seq=seq,
            loss_unfused=ref[0].item(),
            loss_plane=new[0].item(),
            accuracy_unfused=ref[1].item(),
            accuracy_plane=new[1].item(),
            entropy_unfused=ref[2].item(),
            entropy_plane=new[2].item(),
            grad_hidden_rel=rel(new[3], ref[3]),
            grad_weight_rel=rel(new[4], ref[4]),
        )
        # Both against the same head in fp32 end to end, the plane-free truth the bf16 paths approximate.
        truth = step(fp32_head, hidden.float(), weight.float(), labels)
        for name, got_ in (("unfused", ref), ("plane", new)):
            emit(
                kind="error_vs_fp32",
                seq=seq,
                impl=name,
                loss_abs=abs(got_[0].item() - truth[0].item()),
                grad_hidden_rel=rel(got_[3], truth[3]),
                grad_weight_rel=rel(got_[4], truth[4]),
            )
        del new, truth
        torch.cuda.empty_cache()
        emit(
            kind="agreement",
            seq=seq,
            loss_unfused=ref[0].item(),
            loss_chunked=got[0].item(),
            accuracy_unfused=ref[1].item(),
            grad_hidden_rel=rel(got[3], ref[3]),
            grad_weight_rel=rel(got[4], ref[4]),
        )
        emit(kind="entropy", seq=seq, unfused=ref[2].item(), chunked=got[2].item())
        del ref, got
        torch.cuda.empty_cache()
        for name, fn in (("unfused", unfused), ("plane", plane), ("gemm_floor", gemm_floor), ("chunked", chunked)):
            try:
                ms, peak = measure(fn, hidden, weight, labels)
                emit(kind="fwd_bwd", impl=name, seq=seq, median_ms=round(ms, 3), peak_gib=round(peak / 2**30, 3))
            except torch.OutOfMemoryError:
                emit(kind="fwd_bwd", impl=name, seq=seq, error="out of memory")
            torch.cuda.empty_cache()
        del hidden, weight, labels
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
