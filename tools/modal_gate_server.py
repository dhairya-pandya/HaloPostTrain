"""Serve Gemma 4 26B-A4B for the Dec 6 gate on one Modal H100, with Halo's vLLM image.

Only the model runs on Modal. The gate client (tools/smoke_rigged_tests.py) runs where Halo is installed, such as the
laptop that ran the smoke tests, and sends its requests to this server's URL, so the episodes' code never leaves
that machine's sandbox.

    export GATE_API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(24))")
    modal serve tools/modal_gate_server.py      # prints https://<workspace>--rigged-gate-serve.modal.run

`modal serve` keeps the app up until you stop it with Ctrl-C, and the GPU container stops after five idle minutes,
so a forgotten server costs at most that. The first start downloads about 52 GB of weights into the
`rigged-gate-hf` volume; later starts load them from there. docs/GATE-RUNBOOK.md has the client command.
"""

import os
import subprocess
from pathlib import Path

import modal

MODEL = "google/gemma-4-26B-A4B-it"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
HALO_PRIVATE = Path(os.environ.get("HALO_PRIVATE", Path(__file__).resolve().parents[2] / "halo-private"))

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    # On Image Builder 2025.06 a function on Halo's vLLM image needs the Modal client inside it (human-docs/modal.md).
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # The image turns on vLLM's weight-sync routes; this server only answers requests.
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/hf"})
    .add_local_dir(HALO_PRIVATE / "jinja-templates" / "gemma4", "/jinja-templates/gemma4")
)

app = modal.App("rigged-gate", image=image)
hf_cache = modal.Volume.from_name("rigged-gate-hf", create_if_missing=True, version=2)
# The key is read on the machine that starts the app; inside the container the secret already holds it.
secrets = [modal.Secret.from_dict({"VLLM_API_KEY": os.environ["GATE_API_KEY"]})] if modal.is_local() else []


@app.function(gpu="H100", volumes={"/hf": hf_cache}, secrets=secrets, timeout=3 * 3600, scaledown_window=5 * 60)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve() -> None:
    subprocess.Popen([
        "vllm", "serve", MODEL, "--port", str(PORT), "--api-key", os.environ["VLLM_API_KEY"],
        "--gpu-memory-utilization", "0.90", "--max-model-len", "32768",
        "--moe-backend", "triton", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--chat-template", "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ])
