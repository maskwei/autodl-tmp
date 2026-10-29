# Source this file from an interactive Bash shell.
source /root/autodl-tmp/envs/feature-circuits/bin/activate
export UV_CACHE_DIR=/root/autodl-tmp/.cache/uv
export UV_PYTHON_INSTALL_DIR=/root/autodl-tmp/.local/share/uv/python
export UV_PYTHON_INSTALL_MIRROR=https://github.com/astral-sh/python-build-standalone/releases/download
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export HF_HUB_CACHE=/root/autodl-tmp/.cache/huggingface/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/root/autodl-tmp/.cache/torch
cd /root/autodl-tmp/feature-circuits
