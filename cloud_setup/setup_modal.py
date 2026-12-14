"""Track E on Modal (https://modal.com).

Modal rents no machine: each command starts a fresh container, you pay only while it runs,
and whatever must survive goes into a Volume. This file describes the environment and runs
the repository's own commands in it. Run everything below from the repository root (the
commands work in PowerShell and in bash). Accounts are separate: your runs, data and
credits are yours only, so each person does steps 1, 2 and 4 once.

1. Once, on your computer (Python 3.11 or later)
     python -m pip install modal
     python -m modal setup          # opens the browser to log in
   Modal wants a payment method on file to use GPUs, even with the free credits. Keep
   "Spend limit" at $0 in the billing settings to use the free credits only.
   On Windows, if you see encoding errors:  $env:PYTHONUTF8 = "1"

2. Setup: build the image, store the 50B checkpoint in a Volume, run the tests (CPU)
     python -m modal run cloud_setup/setup_modal.py::setup

3. Check the GPU (under a minute once the image exists)
     python -m modal run cloud_setup/setup_modal.py

4. SFT data, once (CPU)
     python -m modal run cloud_setup/setup_modal.py --gpu none --cmd "python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json"

5. GPU jobs. With --detach and --background the command returns at once and the job goes on
   even if you turn the computer off. --detach alone is not enough: a normal shutdown cancels
   the job. Follow it with "modal app logs" (step 6).
     python -m modal run --detach cloud_setup/setup_modal.py --background --cmd "RUN=runs/e0_pilot bash experiments/e0_plain_sft.sh --max-steps 20 --save-every 10 --resume"

   --gpu        A10 (default), L4, A100, ... See https://modal.com/pricing
   --max-hours  time limit, default 6, at most 24. The job is killed when it expires; run the
                same command again to continue.
   --resume     (an option of sft.train) always use it: the trainer saves latest.pt every 100
                steps and the same command continues from there after an interruption.

6. Follow, stop, download ("Stopped" apps are finished jobs and cost nothing)
     python -m modal app list
     python -m modal app logs -f APP_ID
     python -m modal app stop APP_ID
     python -m modal volume ls miniple-runs
     mkdir runs
     python -m modal volume get miniple-runs e0_pilot runs

Good to know
- Modal has no RTX 3090. Timings and GPU-hours are not comparable with other GPUs, runs that
  are compared must use the same GPU type, and the report must disclose it (docs/PROTOCOL.md).
  --gpu A10 may give an A10 or an A10G, about 10% apart in speed; run.json says which.
- Modal may interrupt a GPU job and restart the same command by itself: with --resume it
  continues from the last save. If nothing had been saved yet it stops without overwriting
  anything: note the run in the ledger and start again with a new RUN.
- The repository is uploaded as it is on your computer, including .git and uncommitted
  changes. Commit before a real run, or run.json will record it as dirty.
- Only runs/ and data/ survive (Volumes "miniple-runs" and "miniple-data").
"""
import shutil
import subprocess
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parent.parent
# Paths inside the container, as strings: on Windows, Path would turn "/" into "\\".
UPLOADED = "/src/miniple"   # the uploaded repository
WORK = "/work/miniple"      # working copy on the container disk
CHECKPOINT = f"{WORK}/baselines/50b/final_l3_mix.pt"
SAVED_CHECKPOINT = f"{WORK}/data/checkpoint_50b.pt"

# FlashAttention 2 and BF16 need Ampere or later, so no T4. The Blackwell GPUs (B200, B300,
# RTX-PRO-6000) have not been tried with this FlashAttention wheel.
GPUS = ("A10", "L4", "L40S", "A100", "A100-40GB", "A100-80GB", "H100", "H200")

GPU_CHECK = (
    "nvidia-smi && python -c 'import torch, flash_attn; "
    "from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; "
    "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); "
    "print(torch.__version__, flash_attn.__version__, torch.cuda.get_device_name(0))'"
)

app = modal.App("miniple")
# Modal mounts them as links, so .gitignore must say /runs and /data without a final slash.
volumes = {
    f"{WORK}/runs": modal.Volume.from_name("miniple-runs", create_if_missing=True),
    f"{WORK}/data": modal.Volume.from_name("miniple-data", create_if_missing=True),
}

# Same versions and order as scripts/install.sh: if that changes, update this. The script
# itself cannot be used here because it ends by requiring a GPU, absent during the build.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements.txt"))
    .pip_install("packaging", "ninja", "psutil", "einops==0.8.2")
    .pip_install("liger-kernel==0.8.4", extra_options="--no-deps")
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
        "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
        extra_options="--no-deps",
    )
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements-eval.txt"))
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements-sft.txt"))
    .env({"HF_HOME": f"{WORK}/data/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(
        LOCAL_REPO,
        UPLOADED,
        ignore=[".venv", "data", "runs", "checkpoints", "**/__pycache__", "**/*.pt"],
    )
)
options = dict(image=image, volumes=volumes, cpu=4.0, memory=16384)


def run_in_repo(cmd: str) -> None:
    """Copy the repository to the container disk and run the command from its root."""
    shutil.copytree(UPLOADED, WORK, dirs_exist_ok=True)
    # Copied, not linked: verify_artifacts.py rejects links that leave baselines/.
    if Path(SAVED_CHECKPOINT).exists():
        shutil.copyfile(SAVED_CHECKPOINT, CHECKPOINT)
    # Show in the log which version of the code is running.
    subprocess.run("git log -1 --oneline && git status --short", shell=True, cwd=WORK, check=True)
    print(f"$ {cmd}", flush=True)
    try:
        subprocess.run(["bash", "-c", cmd], cwd=WORK, check=True)
    finally:
        for volume in volumes.values():
            volume.commit()


@app.function(timeout=2 * 3600, **options)
def setup() -> None:
    """Store the 50B checkpoint in the Volume and run the course checks and tests on CPU."""
    run_in_repo(
        "python scripts/download_checkpoints.py --checkpoint 50b"
        " && python scripts/verify_artifacts.py --checkpoints 50b"
        " && python scripts/check_starter.py"
        " && python -m unittest discover -s tests"
        " && mkdir -p runs/env_modal && python -m pip freeze > runs/env_modal/packages.txt"
    )
    if not Path(SAVED_CHECKPOINT).exists():
        partial = Path(f"{SAVED_CHECKPOINT}.part")
        shutil.copyfile(CHECKPOINT, partial)
        partial.replace(SAVED_CHECKPOINT)
        volumes[f"{WORK}/data"].commit()
    print("Setup complete.")


@app.function(timeout=6 * 3600, **options)
def on_cpu(cmd: str) -> None:
    run_in_repo(cmd)


@app.function(gpu="A10", timeout=6 * 3600, **options)
def on_gpu(cmd: str) -> None:
    run_in_repo(cmd)


@app.local_entrypoint()
def main(cmd: str = GPU_CHECK, gpu: str = "A10", max_hours: float = 6.0,
         background: bool = False) -> None:
    if not 0 < max_hours <= 24:
        raise SystemExit("--max-hours must be above 0 and at most 24 (Modal's limit).")
    timeout = int(max_hours * 3600)
    if gpu.lower() == "none":
        function = on_cpu.with_options(timeout=timeout)
    elif gpu.upper() in GPUS:
        function = on_gpu.with_options(gpu=gpu.upper(), timeout=timeout)
    else:
        raise SystemExit(f"Unsupported GPU: {gpu}. Use 'none' or one of: {', '.join(GPUS)}.")
    if background:
        # remote() waits on this computer, and shutting it down cancels the job even with
        # --detach. spawn() leaves nothing waiting here.
        print(f"Started {function.spawn(cmd).object_id}; this computer can be turned off.")
    else:
        function.remote(cmd)
