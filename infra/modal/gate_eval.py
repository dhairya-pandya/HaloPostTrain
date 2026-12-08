"""The Dec 6 gate: base Gemma 4 26B-A4B on the Rigged Tests held-out split, scored by the environment's own findings.

One B200 container serves the model with vLLM from Halo's vLLM image; a CPU container in Halo's training image builds
the dataset from the ft-gemma checkout, drives `scripts/environments/inference/eval_env.py` against the server under
the tests-only training config (its sampling, turn cap and environment), and summarizes the findings per slice with
`gate_summary.py`. Weights come from the `halo-runs` volume's HF cache; outputs land under /mnt/halo/gate/<tag>/.

    modal run team/infra/modal/gate_eval.py --num-examples 8 --num-samples 1 --tag smoke   # a smoke run
    modal run team/infra/modal/gate_eval.py --num-samples 4 --tag base-r4                  # the gate, every row

The checkout is HALO_FT_CHECKOUT (default ../halo-ft beside this repository's main worktree).
"""

import os
import queue
import secrets
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOLUME_ROOT = "/mnt/halo"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CONFIG = "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-rigged-tests-lora-tests.yaml"
CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"


def _default_checkout() -> Path:
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=HERE, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(common).parent.parent / "halo-ft"


CHECKOUT = Path(os.environ.get("HALO_FT_CHECKOUT") or _default_checkout()) if modal.is_local() else Path("/checkout")
IGNORE = [".git", "**/__pycache__", "**/.pytest_cache", "**/.ruff_cache", ".venv", "outputs", "wandb"]
# Modal's builder/2025.06.txt for Python 3.12.
MODAL_CLIENT_DEPS = [
    "aiohappyeyeballs==2.6.1", "aiohttp==3.12.7", "aiosignal==1.3.2", "attrs==25.3.0", "cbor2==5.7.0",
    "certifi==2026.10.19", "frozenlist==1.6.0", "grpclib==0.4.8", "h2==4.2.0", "hpack==4.1.0", "hyperframe==6.1.0",
    "idna==3.10", "multidict==6.4.4", "propcache==0.3.1", "protobuf==6.31.1", "typing_extensions==4.13.2",
    "yarl==1.20.0",
]
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"  # the vLLM image's own
ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_HUB_OFFLINE": "1"}

serve_image = (
    # The image ships only python3 (its vLLM lives in /usr/local/lib/python3.12/dist-packages); Modal looks for python.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .dockerfile_commands([
        "RUN ln -sf /usr/bin/python3 /usr/local/bin/python",
        # Modal's container runtime needs its client's dependencies, which builder 2025.06 no longer installs. They go
        # in their own directory, on Modal's path only: vLLM runs with the image's own path and packages.
        "RUN (python3 -m pip --version >/dev/null 2>&1 || python3 -m ensurepip) && python3 -m pip install --no-cache-dir"
        " --no-deps --target /opt/modal_deps " + " ".join(MODAL_CLIENT_DEPS),
    ])
    .entrypoint([])
    .env({**ENV, "PYTHONPATH": f"{VLLM_PYTHONPATH}:/opt/modal_deps"})
    .add_local_file(CHECKOUT / CHAT_TEMPLATE, remote_path="/templates/chat.jinja")
)
eval_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({**ENV, "PYTHONPATH": "/checkout", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(CHECKOUT, remote_path="/checkout", ignore=IGNORE)
    .add_local_file(HERE / "gate_summary.py", remote_path="/gate/gate_summary.py")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halopt-gate")


@app.function(image=serve_image, gpu="B200", volumes={VOLUME_ROOT: volume}, timeout=6 * 3600)
def serve(api_key: str, channel: modal.Queue) -> None:
    """Serve the model until the eval says it is done, publishing the tunnel URL once the server answers."""
    command = [
        "vllm", "serve", MODEL, "--revision", REVISION, "--served-model-name", MODEL,
        "--port", "8000", "--api-key", api_key,
        "--moe-backend", "triton", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4", "--chat-template", "/templates/chat.jinja",
        "--max-model-len", "40960", "--gpu-memory-utilization", "0.9",
    ]
    print("$ " + " ".join(command).replace(api_key, "<key>"), flush=True)
    server = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH})
    import urllib.request

    deadline = time.time() + 3600
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            break
        except Exception:
            time.sleep(10)
    else:
        raise RuntimeError("vLLM did not come up within an hour")
    with modal.forward(8000) as tunnel:
        channel.put(tunnel.url, partition="url")
        while server.poll() is None:
            try:
                channel.get(partition="done", block=True, timeout=60)  # raises queue.Empty on a timeout
                break
            except queue.Empty:
                continue
    server.terminate()


@app.function(image=eval_image, cpu=32, memory=65536, volumes={VOLUME_ROOT: volume}, timeout=6 * 3600)
def evaluate(base_url: str, api_key: str, tag: str, num_examples: int, num_samples: int, sandbox: str) -> int:
    out = Path(VOLUME_ROOT, "gate", tag)
    out.mkdir(parents=True, exist_ok=True)
    data = "/tmp/rigged"
    subprocess.run(["python", "scripts/environments/preparation/build_rigged_tests.py", "--output_dir", data],
                   cwd="/checkout", check=True)
    # The builder writes a save_to_disk directory; eval_env and the summary both read the test split as one parquet.
    split = "/tmp/rigged-test.parquet"
    subprocess.run(["python", "-c", f"from datasets import load_from_disk; load_from_disk({data!r})['test'].to_parquet({split!r})"],
                   check=True)
    command = [
        "python", "scripts/environments/inference/eval_env.py",
        "--training_config", CONFIG,
        "--dataset", split, "--prompt_field", "prompt", "--context_fields", "rigged_task",
        "--base_url", f"{base_url}/v1", "--api_key", api_key, "--model", MODEL,
        "--num_examples", str(num_examples), "--num_samples", str(num_samples), "--max_workers", "32",
        "--seed", "0", "--env_kwargs", f'{{"sandbox_backend": "{sandbox}"}}',
        "--save_trajectories", str(out / "trajectories.jsonl"), "--output_path", str(out / "results.json"),
    ]
    print("$ " + " ".join(command).replace(api_key, "<key>"), flush=True)
    try:
        code = subprocess.run(command, cwd="/checkout").returncode
        if (out / "trajectories.jsonl").exists():
            subprocess.run(["python", "/gate/gate_summary.py", str(out / "trajectories.jsonl"), split,
                            "--out", str(out / "summary.json")], check=False)
    finally:
        volume.commit()
    return code


@app.local_entrypoint()
def main(tag: str = "smoke", num_examples: int = 0, num_samples: int = 1, sandbox: str = "local") -> None:
    api_key = secrets.token_urlsafe(24)
    print(f"checkout {CHECKOUT}\ntag {tag}: {num_examples} rows x {num_samples} samples, sandbox {sandbox}")
    with modal.Queue.ephemeral() as channel:
        server = serve.spawn(api_key, channel)
        url = channel.get(partition="url", block=True, timeout=3600)
        print(f"server up at {url}", flush=True)
        try:
            code = evaluate.remote(url, api_key, tag, num_examples, num_samples, sandbox)
        finally:
            channel.put("done", partition="done")
        server.get()
    if code:
        raise SystemExit(code)
