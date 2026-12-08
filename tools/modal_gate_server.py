"""Serve Gemma 4 26B-A4B for the Dec 6 gate on one Modal H100, with Halo's vLLM image.

Only the model runs on Modal. The gate client (tools/smoke_rigged_tests.py) runs where Halo is installed, such as the
laptop that ran the smoke tests, and sends its requests to this server's URL, so the episodes' code never leaves
that machine's sandbox.

    export GATE_API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(24))")
    modal secret create rigged-gate-key VLLM_API_KEY="$GATE_API_KEY" --force
    modal serve tools/modal_gate_server.py      # prints https://<workspace>--rigged-gate-serve-dev.<region>.modal.run

`modal serve` keeps the app up until you stop it with Ctrl-C, and the GPU container stops after five idle minutes,
so a forgotten server costs at most that. The first start downloads about 52 GB of weights into the
`rigged-gate-hf` volume; later starts load them from there. docs/GATE-RUNBOOK.md has the client command.

A trained run: merge it with `modal run tools/modal_train.py::merge --run <run>`, then serve the path that prints with
`GATE_MODEL=<path> modal serve tools/modal_gate_server.py` and pass the same path as the client's --model.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

# The base by default; GATE_MODEL=/vol/merged/<run>-checkpoint-<n> serves a trained run that modal_train.py merged.
MODEL = os.environ.get("GATE_MODEL", "google/gemma-4-26B-A4B-it")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
# The checkout sits beside HaloPostTrain on the launching machine; inside the container the template is already added.
HALO_PRIVATE = Path(os.environ.get("HALO_PRIVATE", Path(__file__).resolve().parent.parent.parent / "halo-private"))

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    # On Image Builder 2025.06 a function on Halo's vLLM image needs the Modal client inside it (human-docs/modal.md).
    # Modal finds the image's Python as `python`, which the vLLM image ships only as `python3`.
    .run_commands(
        "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    # The image turns on vLLM's weight-sync routes; this server only answers requests.
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/hf", "HF_XET_HIGH_PERFORMANCE": "1", "GATE_MODEL": MODEL})
    .add_local_dir(HALO_PRIVATE / "jinja-templates" / "gemma4", "/jinja-templates/gemma4")
)

app = modal.App("rigged-gate", image=image)
hf_cache = modal.Volume.from_name("rigged-gate-hf", create_if_missing=True, version=2)
runs = modal.Volume.from_name("rigged-train", create_if_missing=True, version=2)
# A named secret, so the app holds the same objects on the laptop and in the container.
secrets = [modal.Secret.from_name("rigged-gate-key")]


@app.function(gpu="H100", volumes={"/hf": hf_cache, "/vol": runs}, secrets=secrets, timeout=3 * 3600, scaledown_window=5 * 60)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve() -> None:
    subprocess.Popen([
        # Modal routes to the container's external interface, so the server binds 0.0.0.0, not localhost.
        "vllm", "serve", MODEL, "--host", "0.0.0.0", "--port", str(PORT), "--api-key", os.environ["VLLM_API_KEY"],
        # The episodes are text only: no image, video or audio slots to reserve memory for.
        "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0, "audio": 0}),
        "--gpu-memory-utilization", "0.90", "--max-model-len", "32768",
        "--moe-backend", "triton", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--chat-template", "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ])
