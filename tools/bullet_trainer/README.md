# Training Kryvex on GPU with Bullet (Reckless-style)

Top Rust chess engines such as **Reckless** (~3833 SPCC) train their NNUE networks using **[Bullet](https://github.com/jw1912/bullet)** on GPUs across **50M–1B+ self-play positions**.

Kryvex's current CPU trainer (`src/bin/train_nnue.rs`) trains a `(768 -> 512) x 2 -> 8` SCReLU network on ~1.7M positions in ~6 minutes on 2 vCPUs. To push past **3300–3500+ Elo**, GPU training with Bullet gives **50–200× higher throughput** and unlocks:

1. **King-Bucketed Input Features (`10` horizontal-mirrored buckets)** — matching Reckless's exact bucket symmetry (`a-d` mirrored with `e-h`):
   ```
   [0, 1, 2, 3, 3, 2, 1, 0,
    4, 5, 6, 7, 7, 6, 5, 4,
    8, 8, 8, 8, 8, 8, 8, 8,
    9, 9, 9, 9, 9, 9, 9, 9, ...]
   ```
2. **Wider Layer 1 (`512 -> 768` or `1024`) + Optional `L2 (16) -> L3 (32)` head** per output bucket (8 piece-count buckets).
3. **Threat Inputs** (piece-attacking-piece sparse features) for another `+50–80 Elo` once data exceeds ~50M positions.
4. **Pure Binary Cross-Entropy / WDL-blended loss** (`wdl_lambda` `0.15 -> 0.50` across superbatches, cosine LR, decoupled AdamW weight decay!).

## How Kryvex Uses Bullet Format

Kryvex's `assets/kryvex.nnue` (Format v3) stores quantized `i16` weights matching Bullet's standard SCReLU quantization (`QA = 255`, `QB = 64`, `EVAL_SCALE = 400`, `OUTPUT_BUCKETS = 8`):

| Offset | Field | Type | Count |
|---:|---|---|---:|
| 0 | Magic | `[u8; 4]` | `b"KRVN"` |
| 4 | Version | `u32` LE | `3` |
| 8 | Hidden size | `u32` LE | `512` |
| 12 | `QA` | `u32` LE | `255` |
| 16 | `QB` | `u32` LE | `64` |
| 20 | `EVAL_SCALE` | `u32` LE | `400` |
| 24 | `ft_weights` | `i16` LE | `768 * 512` |
| — | `ft_bias` | `i16` LE | `512` |
| — | `out_weights` | `i16` LE | `8 * 1024` (clamped `[-127, 127]`) |
| — | `out_bias` | `i16` LE | `8` (in `QA * QB` units) |

## Free GPU Workflow (Kaggle T4 / Google Colab)

1. Generate self-play data on your own CPU machine (100% original Kryvex positions, zero external engine labels):
   ```bash
   cargo build --release --bin datagen
   ./target/release/datagen kryvex_data.bin 200000 7 $(nproc) true assets/kryvex.nnue
   ```
2. Convert Kryvex's 32-byte sample format (`occ: u64`, `pieces: [u8; 16]`, `score: i16`, `stm: u8`, `result: u8`, `pad: [u8; 4]`) into Bullet's `ChessBoard` binary format using a small converter or Bullet's `DirectSequentialDataLoader`.
3. Clone Bullet (`https://github.com/jw1912/bullet`), add `train_kryvex.rs` using `bullet_lib::value::ValueTrainerBuilder` (`Chess768` + `OutputBuckets<8>` + `SCReLU`, `superbatches = 40..100`, `lr = 0.001 -> 1e-5`, `wdl_lambda = 0.25..0.50`).
4. Run on Kaggle T4 / Colab GPU (`cargo run --release --features cuda`).
5. Wrap the exported quantized `.bin` with the 24-byte `KRVN v3` header above, save to `assets/kryvex.nnue`, and verify head-to-head against the previous net with `scripts/eval_v5.py`!
