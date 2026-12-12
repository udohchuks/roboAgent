#!/usr/bin/env bash
set -euo pipefail

# Idempotent RunPod setup script. Safe to re-run after every pod restart.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export UV_CACHE_DIR="/workspace/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/workspace/.local/python"
export HF_HOME="/workspace/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PATH="$HOME/.local/bin:$PATH"

echo "[1/6] Checking system packages (git, curl, ffmpeg, EGL, OpenGL, OSMesa)..."
if command -v apt-get >/dev/null 2>&1; then
    MISSING_PKGS=()
    for pkg in git curl ffmpeg libegl1 libgl1 libosmesa6; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            MISSING_PKGS+=("$pkg")
        fi
    done
    if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
        echo "  Installing missing packages: ${MISSING_PKGS[*]}"
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
    else
        echo "  All required system packages are already installed."
    fi
fi

echo "[2/6] Checking uv and persistent /workspace caches..."
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$HF_HOME"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "  uv version: $(uv --version)"

echo "[3/6] Updating repository at $REPO_DIR..."
if [ ! -d "$REPO_DIR/.git" ]; then
    echo "  Repository not found at $REPO_DIR."
    echo "  Clone it onto /workspace first with your read-only deploy key, e.g.:"
    echo "    GIT_SSH_COMMAND='ssh -i /workspace/.ssh/deploy_key' git clone <repo-ssh-url> /workspace/robot_agent"
    exit 1
fi
cd "$REPO_DIR"
git config --global --add safe.directory "$REPO_DIR"
git pull --ff-only

echo "[4/6] Syncing Python environment (sim, dev, viz, vla, ral extras; --no-cache to save ~3.4 GB)..."
if [ "${NO_VLA:-0}" = "1" ]; then
    uv sync --no-cache --extra sim --extra dev --extra viz
else
    uv sync --no-cache --extra sim --extra dev --extra viz --extra vla --extra ral
    if ! uv run python -c "from depth_anything_3.api import DepthAnything3" 2>/dev/null; then
        echo "  Installing Depth Anything 3 (DA3METRIC-LARGE) and minimal runtime deps..."
        uv pip install --no-cache omegaconf addict scipy trimesh "moviepy==1.0.3" imageio plyfile matplotlib pycolmap evo e3nn
        uv pip install --no-cache --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
    fi
fi

echo "[5/6] Running GPU render, PyTorch CUDA, and OpenRAL-Lite import checks..."
uv run check-render --gl auto
if [ "${NO_VLA:-0}" != "1" ]; then
    uv run python -c "import cv2, torch, transformers; from depth_anything_3.api import DepthAnything3; ok = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if ok else 'none'; print(f'PyTorch {torch.__version__} | transformers {transformers.__version__} | CUDA: {ok} ({name}) | DA3 & cv2 OK'); assert ok, 'CUDA not available for PyTorch'"
fi

echo "[6/6] Persisting headless GPU rendering and /workspace cache env vars..."
ENV_FILE="/workspace/.env_robot_agent"
cat > "$ENV_FILE" <<'EOF'
export MUJOCO_GL=egl
export UV_CACHE_DIR=/workspace/.cache/uv
export UV_PYTHON_INSTALL_DIR=/workspace/.local/python
export HF_HOME=/workspace/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$HOME/.local/bin:$PATH"
EOF
if ! grep -Fq "$ENV_FILE" "$HOME/.bashrc" 2>/dev/null; then
    echo "source $ENV_FILE" >> "$HOME/.bashrc"
fi
df -h /workspace || true
echo "Pod setup complete. Run 'source $ENV_FILE' in this shell (auto-loaded in new shells)."
