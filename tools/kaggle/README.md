# Kryvex on Kaggle (Mobile-Friendly Guide)

Two simple Kaggle notebooks — both run in the background (`Save Version -> Save & Run All`) so you can lock your phone while Kaggle works:

## Notebook 1: Pure Self-Play Datagen (Accelerator: `None` — uses 4 CPUs, saves GPU quota!)

- Turn **Internet: On** in Settings.
- Paste into the cell and click **Save Version -> Save & Run All (Commit)**:

```python
import os, subprocess

def run(cmd):
    print(f">>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("rm -rf /tmp/Kryvex-Chess && git clone --depth=1 --branch v10.0.0 https://github.com/MinhSangVN/Kryvex-Chess.git /tmp/Kryvex-Chess")
if not os.path.exists("/root/.cargo/bin/cargo"):
    run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y")
os.environ["PATH"] = "/root/.cargo/bin:" + os.environ["PATH"]
run("cd /tmp/Kryvex-Chess && RUSTFLAGS='-C target-cpu=native' cargo build --release --bin datagen")
run("cd /tmp/Kryvex-Chess && ./target/release/datagen /kaggle/working/kryvex_chunk.bin 50000 7 $(nproc) true assets/kryvex.nnue")

sz = os.path.getsize("/kaggle/working/kryvex_chunk.bin")
print(f"DONE! {sz/1024/1024:.1f} MB | {sz//32:,} samples")
```

## Notebook 2: GPU Training (Accelerator: `GPU T4 x2`)

- Turn **Internet: On** and attach your Notebook 1 output via **Add Input -> Your Work -> (Notebook 1)**.
- Paste into the cell and click **Save Version -> Save & Run All (Commit)**:

```python
import subprocess

def run(cmd):
    print(f">>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("rm -rf /tmp/Kryvex-Chess && git clone --depth=1 --branch arena/952294da-kryvex-chess https://github.com/MinhSangVN/Kryvex-Chess.git /tmp/Kryvex-Chess")
run(
    "python3 /tmp/Kryvex-Chess/tools/kaggle/train_kryvex_gpu.py "
    "--data '/kaggle/input/**/*.bin' "
    "--init /tmp/Kryvex-Chess/assets/kryvex.nnue "
    "--out /kaggle/working/kryvex_gpu.nnue "
    "--epochs 24 --batch 16384 --lr 0.0008 --wd-ft 0.50 --wd-out 0.10 "
    "--lambda-mid 0.00 --lambda-end 0.12 --ema 0.995"
)
```

Download `/kaggle/working/kryvex_gpu.nnue` (803,880 bytes, exact `KRVN v3`), then head-to-head test against `Kryvex 10.0` with `scripts/eval_v5.py` before promoting!
