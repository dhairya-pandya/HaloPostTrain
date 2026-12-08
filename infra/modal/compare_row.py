"""Run the reference kit (`compare.py`) on a Modal node: our head against `base_commit`, both on the same GPUs.

The kit exports the base commit with git, so this ships the checkout's .git (not its working tree), clones it inside
the container and checks out the commit to measure. The scratch root, the HF cache and the results live on the Modal
volume `halo-runs`, so the model downloads once.

    # a 1-repeat preview of one point (never a judged result)
    modal run team/infra/modal/compare_row.py --points 8192x1 --preview 1
    # the full row at 3 repeats: the measurement
    modal run team/infra/modal/compare_row.py

Defaults: row gemma4-26b-a4b-sft-ep2 on 2x B200 (HALO_GPU picks another, e.g. B300:2), the head is the checkout's HEAD, the base is `base_commit` from its
competition/submission.yaml. The head must be committed; uncommitted changes are not shipped.
"""

import os
import re
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROW = "gemma4-26b-a4b-sft-ep2"
GPU = os.environ.get("HALO_GPU", "B200:2")  # e.g. HALO_GPU=B300:2 for the row's own hardware
VOLUME_ROOT = "/mnt/halo"


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


if modal.is_local():
    CHECKOUT = Path(os.environ.get("HALO_CHECKOUT") or Path(_git("rev-parse", "--path-format=absolute",
                                                                 "--git-common-dir", cwd=HERE)).parent)
    GIT_DIR = CHECKOUT / ".git"
else:
    CHECKOUT, GIT_DIR = Path("/checkout"), Path("/src.git")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_IN_CONTAINER": "1",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "REF_ROOT": f"{VOLUME_ROOT}/reference",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
        }
    )
    .add_local_dir(GIT_DIR, remote_path="/src.git", ignore=["worktrees"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halopt-compare", image=image)


def _run(command: list[str], cwd: str) -> int:
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd).returncode


@app.function(gpu=GPU, volumes={VOLUME_ROOT: volume}, timeout=12 * 3600)
def compare(row: str, head: str, base: str, points: str, preview: int, out: str) -> int:
    measure = "/root/measure"
    # Modal's sandbox starts the ephemeral range at 16000; Halo's port pool lies below it from 20000. Restore the
    # Linux default, as tests/common/ports.py asks.
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=True)
    _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], cwd="/")
    # The shipped .git is owned by whoever uploaded it; git refuses to read it otherwise.
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", "*"], check=True)
    subprocess.run(["git", "clone", "-q", "--no-local", "--no-checkout", "/src.git", measure], check=True)
    subprocess.run(["git", "-C", measure, "checkout", "-q", "--detach", head], check=True)
    for subdir in ("hf/datasets", "reference"):
        Path(VOLUME_ROOT, subdir).mkdir(parents=True, exist_ok=True)

    options = ["--base", base]
    if points:
        options += ["--points", points]
    if out:
        options += ["--out", out]
    if preview:
        command = ["python", "competition/relaxed_repeats.py", "preview", "run", row, *options]
        if preview == 2:
            command += ["--repeats", "2"]
    else:
        command = ["python", "scripts/benchmarks/reference/compare.py", "run", row, *options]
    try:
        code = _run(command, cwd=measure)
        results = Path(out) if out else Path(VOLUME_ROOT, "reference", "previews" if preview else "results", row)
        _run(["python", "scripts/benchmarks/reference/compare.py", "report", str(results)], cwd=measure)
    finally:
        volume.commit()
    return code


@app.local_entrypoint()
def main(row: str = ROW, points: str = "", preview: int = 0, out: str = "", head: str = "", base: str = "",
         spawn: bool = False) -> None:
    head = head or _git("rev-parse", "HEAD", cwd=CHECKOUT)
    if not base:
        manifest = (CHECKOUT / "competition" / "submission.yaml").read_text()
        base = re.search(r'^base_commit:\s*"?([0-9a-f]{40})', manifest, re.M).group(1)
    print(f"checkout {CHECKOUT}\nrow {row} on {GPU}\nhead {head}\nbase {base}\npoints {points or 'all'}"
          f"{f' (preview at {preview} repeat)' if preview else ''}")
    if spawn:
        # With `modal run --detach`, the call runs on Modal whatever happens to this process; read its result from
        # the volume (or `modal app logs`).
        call = compare.spawn(row, head, base, points, preview, out)
        print(f"spawned {call.object_id}")
        return
    code = compare.remote(row, head, base, points, preview, out)
    if code:
        raise SystemExit(code)
