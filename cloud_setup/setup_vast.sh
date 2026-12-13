#!/usr/bin/env bash
# Track E on a Vast.ai instance (follows the course's Vast.ai quickstart PDF).
# Prepares the environment and stops: it never starts a training run.
# Not yet tried on a real instance.
#
# ---------------------------------------------------------------------------
# A. ON YOUR COMPUTER, BEFORE RENTING
# ---------------------------------------------------------------------------
# 1. Create an SSH key (Enter for the default path, choose a passphrase). If it asks to
#    overwrite an existing key, cancel and use that one.
#       ssh-keygen -t ed25519 -C "vast-ai"
# 2. Show the PUBLIC key (the .pub file; never share the other one):
#       Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"     # Windows PowerShell
#       cat ~/.ssh/id_ed25519.pub                              # macOS or Linux
# 3. Add it at https://cloud.vast.ai/manage-keys/ BEFORE renting: account keys only apply
#    to instances created afterwards.
#
# ---------------------------------------------------------------------------
# B. ON VAST.AI: CHOOSING THE INSTANCE
# ---------------------------------------------------------------------------
# - GPU: 1x RTX 3090, the one the course protocol names (docs/PROTOCOL.md).
# - Max CUDA >= 12.8: scripts/install.sh installs PyTorch 2.8.0 for CUDA 12.8.
# - "PyTorch" template (CUDA already configured), Linux x86_64. Python 3.12 is required;
#   if the image lacks it, this script installs it separately with uv.
# - Disk: 50 GB (our estimate). It is fixed at creation and cannot grow.
# - Prefer on-demand to interruptible. If a run is interrupted, the same command with
#   --resume continues from the last latest.pt (saved every 100 steps).
# - Wait until the blue button says "Connect".
#
# ---------------------------------------------------------------------------
# C. CONNECTING AND STARTING
# ---------------------------------------------------------------------------
# 1. The repository is private and this script does the GitHub login and the clone, so copy
#    the script by hand, with PORT and IP from "SSH Connect" (scp wants a capital -P):
#       scp -P PORT cloud_setup/setup_vast.sh root@IP:/workspace/
# 2. VS Code: "Remote - SSH" extension, Ctrl+Shift+P > "Remote-SSH: Add New SSH Host...",
#    paste Vast's SSH command, connect from Remote Explorer and open /workspace.
# 3. In the remote terminal (Terminal > New Terminal):
#       bash /workspace/setup_vast.sh
#    The first time it asks for the GitHub login (choose HTTPS and browser). If something
#    fails, run it again: it keeps the existing clone.
#
# ---------------------------------------------------------------------------
# D. BEFORE STOPPING OR DESTROYING THE INSTANCE
# ---------------------------------------------------------------------------
# - Stop: files stay, but storage is still charged.
# - Destroy (trash can): deletes everything. Copy the results first, from your computer:
#       scp -P PORT -r root@IP:/workspace/MiniPLE-Challenge-2026-2027/runs ../runs_vast
#   and check the copy is complete (summary.json holds the SHA256 of final.pt).
# - Remove the GitHub token from the rented machine:  gh auth logout
#
# ---------------------------------------------------------------------------
# COMMON PROBLEMS
# ---------------------------------------------------------------------------
# - SSH does not connect: is the instance ready? Copy the current SSH command again, port
#   and IP change.
# - Disk full: df -h. It cannot grow: delete files or create a larger instance.
# - GPU memory full: nvidia-smi, then --grad-checkpointing in sft/train.py. Changing
#   --micro-tokens or --accum changes the experiment and must go in the ledger.
#
# The PDF's parts on vLLM, pip-tools and "hf auth login" are left out: Track E uses neither
# vLLM nor requirements.in, and its models and datasets are public.

set -euo pipefail

REPO="facelessM/MiniPLE-Challenge-2026-2027"
WORKDIR="${WORKDIR:-/workspace}"
PROJECT="$WORKDIR/${REPO##*/}"

step() { printf '\n=== %s\n' "$*"; }

step "GPU and disk"
nvidia-smi
mkdir -p "$WORKDIR"
df -h "$WORKDIR"

step "Basic tools"
touch ~/.no_auto_tmux   # disable Vast's automatic tmux
SUDO=""
if [[ "$(id -u)" != 0 ]]; then SUDO="sudo"; fi
$SUDO apt-get update
$SUDO apt-get install -y git tmux python3-venv ffmpeg gh curl

step "Repository"
gh auth status >/dev/null 2>&1 || gh auth login
gh auth setup-git
if [[ ! -d "$PROJECT/.git" ]]; then
  git clone "https://github.com/$REPO.git" "$PROJECT"
fi
cd "$PROJECT"
git log -1 --oneline

step "Python 3.12"
if python3.12 -c 'import ensurepip, venv' 2>/dev/null; then
  PYTHON_BIN="$(command -v python3.12)"
else
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv python install 3.12
  PYTHON_BIN="$(uv python find --managed-python 3.12)"
fi
export PYTHON_BIN
echo "$PYTHON_BIN"

step "Project environment (.venv)"
# install.sh pins PyTorch, FlashAttention and Liger and checks the GPU.
bash scripts/install.sh
source .venv/bin/activate
python -m pip install -r requirements-eval.txt -r requirements-sft.txt

step "50B checkpoint (1.4 GB) and checks"
python scripts/download_checkpoints.py --checkpoint 50b
python scripts/verify_artifacts.py --checkpoints 50b
python scripts/check_starter.py
python -m unittest discover -s tests

# Under runs/, which git ignores: a new file elsewhere would mark the runs as dirty.
mkdir -p runs/env_vast
python -m pip freeze > runs/env_vast/packages.txt
nvidia-smi -q > runs/env_vast/nvidia-smi.txt

step "Setup complete"
cat <<EOF
Next steps (one tmux session per long job):

  tmux new -s sft
  cd $PROJECT && source .venv/bin/activate    # again in every new terminal
  python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json
  RUN=runs/e0_pilot bash experiments/e0_plain_sft.sh --max-steps 20 --save-every 10 --resume

  Ctrl+B then D          leave tmux, the job keeps running
  tmux attach -t sft     come back          tmux ls     list sessions
  Ctrl+B then [          scroll the output (arrows, PgUp/PgDn; q to quit)
  watch -n 1 nvidia-smi  GPU usage

Before destroying the instance copy runs/ to your computer: see part D at the top of this script.
EOF
