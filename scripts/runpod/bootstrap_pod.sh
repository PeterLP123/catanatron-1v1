#!/usr/bin/env bash
# Idempotent RunPod pod bootstrap for catanatron-1v1 + catan_rs (Rust + CUDA PyTorch).
# Preserves the official RunPod PyTorch image's system CUDA torch via --system-site-packages,
# and persists Rust toolchain, cargo cache, venv, and runs onto /workspace (Network Volume).
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/catanatron-1v1}"
REPO_URL="${REPO_URL:-https://github.com/PeterLP123/catanatron-1v1.git}"
VENV_DIR="${VENV_DIR:-$WORKSPACE/.venv}"

export RUSTUP_HOME="$WORKSPACE/.rustup"
export CARGO_HOME="$WORKSPACE/.cargo"
export PIP_CACHE_DIR="$WORKSPACE/.pip-cache"
export PATH="$CARGO_HOME/bin:$PATH"

mkdir -p "$WORKSPACE" "$PIP_CACHE_DIR"

echo "==> [1/5] System build tools (non-interactive apt)"
if ! command -v gcc >/dev/null 2>&1 || ! command -v tmux >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq build-essential pkg-config git tmux curl ca-certificates
fi

echo "==> [2/5] Rust toolchain (persisted under $RUSTUP_HOME)"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
fi
rustc --version
cargo --version

echo "==> [3/5] Repository checkout ($REPO_DIR)"
if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone "$REPO_URL" "$REPO_DIR"
else
  git -C "$REPO_DIR" pull --ff-only || true
fi

echo "==> [4/5] Python venv inheriting system CUDA PyTorch ($VENV_DIR)"
if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv --system-site-packages "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install -q --upgrade pip maturin numpy

echo "==> [5/5] Build & install catan_rs (--release, target-cpu=native)"
cd "$REPO_DIR/catan_rs"
RUSTFLAGS="-C target-cpu=native" maturin build --release --interpreter "$(which python)" -o "$WORKSPACE/wheels"
WHEEL=$(ls -t "$WORKSPACE/wheels"/catan_rs-*.whl | head -n 1)
python -m pip install -q --force-reinstall "$WHEEL"

cd "$REPO_DIR"
python -m pip install -q --no-deps -e .

echo "==> Verification"
python - <<'PY'
import os, time, torch, catan_rs
print("CPUs:", os.cpu_count())
print("Torch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
t0 = time.time()
r = catan_rs.benchmark_p_vs_p(400, 42)
print(f"catan_rs benchmark_p_vs_p(400): {r['games'] / r['elapsed_sec']:.0f} games/s ({time.time()-t0:.2f}s)")
PY

echo "==> Bootstrap complete! Activate with: source $VENV_DIR/bin/activate"
