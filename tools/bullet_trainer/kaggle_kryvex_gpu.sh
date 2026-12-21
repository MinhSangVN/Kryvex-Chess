#!/usr/bin/env bash
# Kryvex GPU NNUE Training Pipeline (for free Kaggle T4 / Google Colab GPU)
# Generates massive Kryvex-only self-play data, then trains a high-capacity
# Kryvex NNUE with GPU acceleration (100x+ faster than CPU training).
set -euo pipefail

echo "=== 1) Verify GPU & Rust toolchain ==="
nvidia-smi || { echo "No GPU detected — enable T4/P100 GPU accelerator in notebook settings."; exit 1; }
command -v cargo >/dev/null || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"; }

echo "=== 2) Build Kryvex datagen & generate pure self-play data ==="
cargo build --release --bin datagen
# Example: 100,000 depth-7 games (~7M quiet positions) using Kryvex 10.0 weights.
# Adjust game count up to 500,000+ (~35-50M positions) for deeper multi-hour runs.
GAMES="${GAMES:-100000}"
DEPTH="${DEPTH:-7}"
THREADS="$(nproc)"
DATA_OUT="${DATA_OUT:-kryvex_gpu_data.bin}"
./target/release/datagen "$DATA_OUT" "$GAMES" "$DEPTH" "$THREADS" true assets/kryvex.nnue

echo "=== 3) Clone Bullet GPU trainer (CUDA) ==="
if [ ! -d bullet ]; then
  git clone --depth=1 https://github.com/jw1912/bullet.git
fi
echo "Ready! Follow tools/bullet_trainer/README.md to convert $DATA_OUT and export KRVN v3 weights to assets/kryvex.nnue."
