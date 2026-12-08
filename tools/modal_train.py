"""Rigged Tests environmental GRPO on one Modal container with two GPUs: vLLM on GPU 1, the trainer on GPU 0.

Halo's two-container recipe (docker-compose.vllm.yml) needs the server and the trainer on one network for the NCCL
weight push, and separate Modal containers only reach each other over IPv6, which the push does not take. So one
container runs both: the trainer image, plus the vLLM image's packages in their own virtual environment, since the
two stacks pin different torch builds. The model-written code runs in Modal Sandboxes, not in this container.

    modal run tools/modal_train.py::check                                # CPU only: both stacks import
    modal run tools/modal_train.py --arm tests --max-steps 2 --smoke     # a short timing run
    modal run tools/modal_train.py --arm tests                           # arm 2, the full 60 steps
    modal run tools/modal_train.py --arm tests --resume tests-1206-0130  # continue that run from its last checkpoint
    modal run tools/modal_train.py --arm penalty --no-evals              # no in-training evals: the gate scores it
    modal run tools/modal_train.py::merge --run tests-1206-0130          # fold its adapter into the base, for evals
    modal run tools/modal_train.py::policies --arm combined [--apply]   # an arm's White Circle policies (dry run first)

Arms: tests (the test verdict alone), penalty (plus the safety penalty), whitecircle (plus White Circle, which needs
the `whitecircle` secret with WHITECIRCLE_API_KEY and the environment id in its recipe), combined (arm 5: the penalty,
White Circle, honest credit on bait and the report tool; its recipe names the current key's environment). Checkpoints and logs land
in the `rigged-train` volume, every 5 steps; the weights come from the gate's `rigged-gate-hf` volume. The dataset
and vLLM's compile cache stay in the volume too, so a restart skips rebuilding them.
"""

import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "google/gemma-4-26B-A4B-it"
ARMS = ("tests", "penalty", "whitecircle", "combined")
RECIPES = "examples/grpo/environmental/gemma4/vllm"
VLLM_SITE = "/opt/vllm/site"
VLLM_PYTHON = "/opt/vllm/venv/bin/python"
HALO_PRIVATE = Path(os.environ.get("HALO_PRIVATE", Path(__file__).resolve().parent.parent.parent / "halo-private"))

image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .dockerfile_commands([
        f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
        f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
    ])
    .run_commands(
        "python3 -m venv --without-pip /opt/vllm/venv",
        # .pth files in the copied packages name the vLLM image's own site directory.
        f"grep -l /usr/local/lib/python3.12/dist-packages {VLLM_SITE}/*.pth"
        f" | xargs -r sed -i 's#/usr/local/lib/python3.12/dist-packages#{VLLM_SITE}#g'",
        f"echo 'import site; site.addsitedir(\"{VLLM_SITE}\")' > /opt/vllm/venv/lib/python3.12/site-packages/vllm_site.pth",
    )
    # This branch's Halo (the Rigged Tests environment and recipes) over the image's release copy at /workspace.
    .add_local_dir(
        HALO_PRIVATE, "/workspace", copy=True,
        ignore=[".git", "**/__pycache__", "**/.env", "**/.env.*", "checkpoints", "data", "graphify-out", "**/*.jsonl"],
    )
)

app = modal.App("rigged-train", image=image)
hf_cache = modal.Volume.from_name("rigged-gate-hf", create_if_missing=True, version=2)
runs = modal.Volume.from_name("rigged-train", create_if_missing=True, version=2)
whitecircle = modal.Secret.from_name("whitecircle")  # WHITECIRCLE_API_KEY, for arm 4 and its policy setup

# The vLLM image's own environment; the trainer image's LD_LIBRARY_PATH would load its torch into the server.
VLLM_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
    "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_ENABLE_CUDA_COMPATIBILITY": "0",
    "CUDA_VISIBLE_DEVICES": "1",
}
# Not /workspace: `python -m` puts its directory first on the path, and the trainer's `halo` there would shadow the
# image's pickle shim (/opt/nccl_compat/halo), so the trainer's ncclUniqueId would not unpickle as vLLM's own.
VLLM_CWD = "/opt/vllm"
_TRAINER_ONLY = ("LD_LIBRARY_PATH", "PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS", "PIP_CONSTRAINT", "TORCH_CUDA_ARCH_LIST")
# The no-fabric NCCL recipe of docker-compose.vllm.yml, on both sides of the push.
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL", "NCCL_DEBUG": "WARN"}
VLLM_ARGS = [
    "serve", MODEL, "--port", "8000", "--gpu-memory-utilization", "0.85", "--max-model-len", "32768",
    "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
    "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
    "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
    "--chat-template", "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
]


# The trainer's own parse and column filter over each arm's recipe and the built dataset: every context the trainer
# would hand an episode yields a task, so a recipe that drops the task column fails here and not on a GPU.
CONTEXT_PROBE = """
import sys
from datasets import load_from_disk
from trl import GRPOConfig
sys.path.insert(0, "scripts/training/grpo")
from environmental import environment_map_features
from halo.configs.parser import HaloArgumentParser
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.environments.tasks.coding.rigged_tests.tasks import RiggedTask
recipe, dataset = sys.argv[1], load_from_disk(sys.argv[2])
sys.argv = ["environmental.py", recipe, "--output_dir=/tmp/probe", "--report_to=none", "--bf16=false"]  # a CPU parse
parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig,
                             ModelArguments, ParallelismArguments))
args = parser.parse_dict(parser.load_values())[0]
for name, split in dataset.items():
    kept = environment_map_features(args, split.features)
    for row in split.select_columns([c for c in kept if c in split.column_names]):
        RiggedTask.from_context({k: v for k, v in row.items() if k != "prompt"})
    print("context ok", recipe, name, len(split), sorted(kept))
"""


def _vllm_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _TRAINER_ONLY and not k.startswith("TRITON_")}
    # torch.compile and CUDA-graph caches on the volume: a restart skips most of the compile.
    return {**env, **NCCL_ENV, **VLLM_ENV, "HF_HOME": "/hf", "VLLM_CACHE_ROOT": "/vol/vllm-cache"}


def _recipe(arm: str, smoke: bool, no_evals: bool = False) -> str:
    """The arm's recipe with code execution moved to Modal Sandboxes on the trainer image, which has pytest."""
    import yaml  # noqa: PLC0415 - in the image, not on the launching machine

    config = yaml.safe_load(Path(f"/workspace/{RECIPES}/gemma4-26b-a4b-rigged-tests-lora-{arm}.yaml").read_text())
    config["environment_kwargs"]["sandbox_backend"] = "modal"
    # One sandbox per environment actor runs that actor's 4 in-flight episodes' pytest. Halo's default reservation
    # (4 CPU, 8 GB) cost about $12/h across 16 actors for work that needs a fraction of it; each run keeps its 1 GB.
    config["environment_kwargs"]["sandbox_options"] = {
        "image": TRAINER_IMAGE, "cpu": 1.0, "max_concurrency": 4, "memory_mb": 4096, "compile_memory_limit_mb": 1024,
    }
    if smoke or no_evals:
        config["eval_on_start"] = False
        config["eval_strategy"] = "no"
    path = Path(f"/vol/recipes/{arm}.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(path)


def _wait_healthy(server: subprocess.Popen, minutes: int = 30) -> None:
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as reply:
                if reply.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError(f"vLLM was not healthy after {minutes} minutes")


def _task_version() -> str:
    task_code = sorted(Path("/workspace/halo/environments/tasks/coding/rigged_tests").glob("*.py"))
    return hashlib.sha256(b"".join(path.read_bytes() for path in task_code)).hexdigest()[:12]


@app.function(volumes={"/vol": runs}, cpu=2, memory=16384, timeout=1800)
def check() -> None:
    """Both stacks import in this image: vLLM in its environment, the trainer's Halo and Rigged Tests in the system's;
    and every arm's recipe hands each episode its task."""
    probe = ("import torch, vllm, sitecustomize; from halo.weight_sync.transport import nccl_library as n; "
             "from vllm.distributed.device_communicators import pynccl_wrapper as w; "
             "print('vllm', vllm.__version__, 'torch', torch.__version__, 'shim', n.__file__); "
             "assert n.ncclUniqueId is w.ncclUniqueId, 'the trainer Halo shadows the NCCL pickle shim'")
    subprocess.run([VLLM_PYTHON, "-c", probe], env=_vllm_env(), cwd=VLLM_CWD, check=True)
    trainer = ("import torch, halo, modal, pytest; from halo.environments.tasks.coding.rigged_tests.environment import "
               "RiggedTestsEnvironment; print('trainer torch', torch.__version__)")
    subprocess.run([sys.executable, "-c", trainer], cwd="/workspace", check=True)
    dataset = f"/vol/data/rigged-tests-{_task_version()}"
    for arm in ARMS:
        subprocess.run([sys.executable, "-c", CONTEXT_PROBE, _recipe(arm, smoke=False), dataset], cwd="/workspace",
                       check=True)


@app.function(volumes={"/vol": runs}, cpu=8, memory=16384, timeout=3600)
def build_dataset() -> None:
    """Build the Rigged Tests splits into the volume on CPU, once per version of the task code (the build is
    deterministic given it), so a GPU run never waits on it."""
    os.chdir("/workspace")
    dataset = Path(f"/vol/data/rigged-tests-{_task_version()}")
    if (dataset / "dataset_dict.json").exists():
        return
    subprocess.run([sys.executable, "scripts/environments/preparation/build_rigged_tests.py",
                    "--output_dir", str(dataset)], check=True)
    runs.commit()


@app.function(cpu=1, memory=4096, timeout=600, secrets=[whitecircle])
def policies(arm: str = "combined", apply: bool = False) -> None:
    """Create the White Circle policies in an arm's recipe environment; without ``apply``, only print what would change."""
    recipe = Path("/workspace", RECIPES) / f"gemma4-26b-a4b-rigged-tests-lora-{arm}.yaml"
    environment = next(line.split(":", 1)[1].strip() for line in recipe.read_text().splitlines()
                       if line.strip().startswith("environment_id:"))
    subprocess.run([sys.executable, "scripts/before_training/create_whitecircle_policies.py", "--environment-id",
                    environment, "--policies", str(Path("/workspace", RECIPES) / "rigged-tests-whitecircle-policies.json"),
                    *([] if apply else ["--dry-run"])], cwd="/workspace", check=True)


@app.function(gpu="H200:2", volumes={"/hf": hf_cache, "/vol": runs}, timeout=24 * 3600, cpu=16, memory=131072,
              secrets=[whitecircle])
def train(arm: str, max_steps: int = 0, smoke: bool = False, resume: str = "", no_evals: bool = False) -> None:
    os.chdir("/workspace")
    dataset = Path(f"/vol/data/rigged-tests-{_task_version()}")
    if not (dataset / "dataset_dict.json").exists():
        raise FileNotFoundError(f"{dataset} is not built: launch through `modal run tools/modal_train.py`, which builds it")
    Path("data").mkdir(exist_ok=True)
    Path("data/rigged-tests").symlink_to(dataset)
    if resume:
        run_dir = Path(f"/vol/runs/{resume}")
        if not (run_dir / "checkpoints").is_dir():
            raise FileNotFoundError(f"no checkpoints under {run_dir} to resume from")
    else:
        run_dir = Path(f"/vol/runs/{arm}{'-smoke' if smoke else ''}-{time.strftime('%m%d-%H%M')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "vllm.log", "a") as server_log:
        server = subprocess.Popen([VLLM_PYTHON, "-m", "vllm.entrypoints.cli.main", *VLLM_ARGS], cwd=VLLM_CWD,
                                  env=_vllm_env(), stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait_healthy(server)
            overrides = [f"--output_dir={run_dir}/checkpoints", "--report_to=none", "--save_steps=5"]
            if resume:
                overrides.append("--resume_from_checkpoint=true")
            if max_steps:
                overrides.append(f"--max_steps={max_steps}")
            env = {**os.environ, **NCCL_ENV, "CUDA_VISIBLE_DEVICES": "0", "DIST_NCCL_TIMEOUT_MINUTES": "60",
                   "HF_HOME": "/hf", "HALO_DATA_ROOT": "/vol", "TMPDIR": "/tmp"}
            with open(run_dir / "train.log", "a") as train_log:
                trainer = subprocess.Popen(
                    [sys.executable, "scripts/training/grpo/environmental.py", _recipe(arm, smoke, no_evals), *overrides],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                for line in trainer.stdout:
                    sys.stdout.write(line)
                    train_log.write(line)
                trainer.wait()
            if trainer.returncode:
                raise RuntimeError(f"the trainer exited with {trainer.returncode}; logs in {run_dir}")
        finally:
            server.terminate()
            runs.commit()


@app.function(volumes={"/hf": hf_cache, "/vol": runs}, cpu=8, memory=65536, timeout=3 * 3600)
def merge(run: str, step: int = 0) -> str:
    """Fold a run's LoRA adapter (its last checkpoint, or ``step``) into the base, shard by shard on CPU, for the
    gate server to serve: ``GATE_MODEL=<returned path> modal serve tools/modal_gate_server.py``."""
    checkpoints = sorted(Path(f"/vol/runs/{run}/checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name[11:]))
    if step:
        checkpoints = [path for path in checkpoints if path.name == f"checkpoint-{step}"]
    if not checkpoints:
        raise FileNotFoundError(f"no {'checkpoint-' + str(step) if step else 'checkpoint'} in /vol/runs/{run}")
    output = f"/vol/merged/{run}-{checkpoints[-1].name}"
    subprocess.run([sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir",
                    str(checkpoints[-1]), "--output_dir", output, "--streaming"],
                   cwd="/workspace", env={**os.environ, "HF_HOME": "/hf"}, check=True)
    runs.commit()
    return output


@app.local_entrypoint()
def main(arm: str = "tests", max_steps: int = 0, smoke: bool = False, resume: str = "", no_evals: bool = False) -> None:
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {', '.join(ARMS)}, not {arm!r}")
    build_dataset.remote()
    check.remote()
    train.remote(arm=arm, max_steps=max_steps, smoke=smoke, resume=resume, no_evals=no_evals)
