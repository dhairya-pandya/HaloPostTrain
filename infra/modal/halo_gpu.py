"""Run GPU tests and benchmarks of our Halo checkout on one Modal B200.

The Halo image holds Halo 1.3.0 at /workspace. This app mounts the private checkout at /checkout and puts it first
on PYTHONPATH, so the code under test is ours, not the image's.

    modal run team/infra/modal/halo_gpu.py                       # the flex-sliding GPU tests, then the attention bench
    modal run team/infra/modal/halo_gpu.py --only bench          # the bench alone
    modal run team/infra/modal/halo_gpu.py --only tests
    modal run team/infra/modal/halo_gpu.py --only lmhead        # the LM-head bench alone
    modal run team/infra/modal/halo_gpu.py --only softcap       # the softcap cross-entropy tests, CPU and GPU
    modal run team/infra/modal/halo_gpu.py --only tune          # the softcap cross-entropy kernel's launch shapes

It mounts the checkout this repository's git worktrees share (the main worktree of halo-private, whichever branch it
has checked out), so keep the `plan` branch in its own worktree. Override with HALO_CHECKOUT=/path/to/checkout.
"""

import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent


def _main_worktree() -> Path:
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=HERE, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(common).parent


# The container imports this file too, from another path and without git: only the laptop resolves the checkout.
CHECKOUT = Path(os.environ.get("HALO_CHECKOUT") or _main_worktree()) if modal.is_local() else Path("/checkout")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/checkout",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        CHECKOUT,
        remote_path="/checkout",
        ignore=[".git", "**/__pycache__", "**/.pytest_cache", "**/.ruff_cache", ".venv", "outputs", "wandb"],
    )
    .add_local_file(HERE / "bench_global_attention.py", remote_path="/bench/bench_global_attention.py")
    .add_local_file(HERE / "bench_lm_head.py", remote_path="/bench/bench_lm_head.py")
    .add_local_file(HERE / "bench_softcap_ce_tune.py", remote_path="/bench/bench_softcap_ce_tune.py")
)

app = modal.App("halopt-gpu-checks", image=image)


def _run(command: list[str]) -> int:
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd="/checkout").returncode


@app.function(gpu="B200", timeout=3600)
def gpu_checks(only: str = "") -> dict:
    _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    _run(["git", "--version"])  # the checkout ships without .git; harness code must not need it
    results = {}
    if only in ("", "tests"):
        results["tests"] = _run(
            ["torchrun", "--nproc_per_node=1", "tests/gpu/kernels/test_sdpa_flex_sliding.py"]
        )
    if only in ("", "bench"):
        results["bench"] = _run(["python", "/bench/bench_global_attention.py"])
    if only == "lmhead":
        results["lmhead"] = _run(["python", "/bench/bench_lm_head.py"])
    if only == "softcap":
        results["softcap_cpu"] = _run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                       "tests/cpu/kernels/test_softcap_cross_entropy.py",
                                       "tests/cpu/model_loading/test_gemma4_fused_head_request.py"])
        results["softcap_gpu"] = _run(
            ["torchrun", "--nproc_per_node=1", "tests/gpu/kernels/test_softcap_cross_entropy.py"]
        )
    if only == "tune":
        results["tune"] = _run(["python", "/bench/bench_softcap_ce_tune.py"])
    return results


@app.local_entrypoint()
def main(only: str = "") -> None:
    print(f"checkout: {CHECKOUT}")
    results = gpu_checks.remote(only)
    print(results)
    if any(results.values()):
        raise SystemExit(1)
