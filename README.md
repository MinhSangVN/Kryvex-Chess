<p align="center">
  <img src="assets/kryvex-logo.png" width="280" alt="Kryvex Chess Engine Logo" />
</p>

<h1 align="center">Kryvex</h1>

<p align="center">
  <strong>A fast, open-source UCI chess engine written from scratch in Rust with an original self-trained SCReLU NNUE.</strong><br/>
  Zero external dependencies &bull; Magic Bitboards &bull; Quantized NNUE (386 KB) &bull; Lazy SMP &bull; Built-in GM Opening Book
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-a855f7.svg" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/language-Rust%202021-orange.svg" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/eval-SCReLU%20NNUE-38bdf8.svg" alt="SCReLU NNUE"/>
  <img src="https://img.shields.io/badge/protocol-UCI-769656.svg" alt="UCI Protocol"/>
  <img src="https://img.shields.io/badge/opening%20book-5%2C218%20positions-f4c95d.svg" alt="Opening Book"/>
</p>

---

## Overview

**Kryvex** is a community-accessible, open-source UCI chess engine written completely from scratch in **Rust** with zero third-party crates. It compiles into a compact native binary that plugs directly into any UCI-compatible chess GUI (Arena, CuteChess, Lucas Chess, Nibbler, BanksiaGUI, ChessBase, Lichess-Bot, etc.).

Its search and evaluation design draws conceptual inspiration from classic chess-programming literature and leading open-source engines tracked on the [CCRL 40/15 Rating List](https://computerchess.org.uk/4040/index.html) — including **Stockfish 19**, **Triumviratus**, **Reckless**, **Patricia**, **Pawnocchio**, **Viridithas**, and **Alexandria** — while remaining a 100% independent, clean-room Rust implementation.

> **Transparency Note:** **Kryvex 5.0** ships with a **100% original, self-play-trained quantized AVX-512BW / AVX2 SCReLU 8-Bucket NNUE** (`assets/kryvex.nnue`, **`(768 → 512)×2 → 8`**, ~`786 KB`, `KRVN v3`, zero external engine weights, zero PyTorch/GPU) trained in pure Rust with sparse-bucket AdamW on **1,390,300 quiet positions** (**2.757M effective samples** w/ mirror augmentation). It adds **Search v5** (fractional LMR ×1024, `tt_pv`, correction-complexity LMR, deeper/shallower LMR re-search, quadratic history bonus) and **205 validated GM opening lines** (`+96` new lines). It defeats **Kryvex HCE** **`8.5–3.5` (`+154 Elo`)**, defeats **Kryvex 4.0** **`15.5–12.5` combined across 28 games** (`7.0–5.0` Gen 5.0 + `8.5–7.5` Gen 5.1), and on the Stockfish 19 ladder scores **`2.5–1.5` vs SF19-2600**, **`1.5–2.5` vs SF19-2800**, and **`0.5–3.5` vs SF19-3000** (first-ever half-point vs SF19-3000; `~2775–2825 Elo` ballpark). Full uncapped Stockfish 19's SFNNv16 NNUE still wins decisively (`5–0`). All match logs, PGNs, and the 9:16 showcase video are 100% real and unedited.

---

## Key Features

### Board Representation & Move Generation
- **Bitboard Engine** with precomputed **plain magic bitboards** for sliders (`bishop`, `rook`, `queen`).
- Compact **16-bit move encoding** (`from`, `to`, `promotion`, `flag`).
- Incremental **Zobrist hash**, **pawn structure hash**, **game phase**, and **MG/EG PSQT** updates on `make_move` / `unmake_move`.
- Full legality checking including castling, en passant, promotions, threefold repetition, 50-move rule, and insufficient material.
- Verified against standard **perft** suites (startpos depth 5, Kiwipete depth 4, Positions 3–6).

### Search (`src/search.rs`)
- **Iterative Deepening** with adaptive **Aspiration Windows**.
- **Principal Variation Search (PVS)** with **Cut-Node awareness** and mate-distance pruning.
- **2-Bucket Cache-Aligned Lockless Transposition Table** (`32-byte` clusters, XOR-keyed atomic slots, prefetch hint, depth/age/PV replacement, `hashfull` reporting).
- **Pawn & Non-Pawn Correction History** (`pawn_corrhist`, `minor_corrhist`) that dynamically corrects static eval residuals during search.
- **Conservative Singular Extensions + Multi-Cut**, **Check Extensions**, and **Internal Iterative Reductions (IIR)**.
- **Reverse Futility Pruning (RFP)** and **Razoring**.
- **Null-Move Pruning (NMP)** with adaptive reduction `R`, zugzwang guard, and high-depth verification search.
- **ProbCut** shallow capture cutoffs.
- **Late Move Pruning (LMP)**, **Futility Pruning**, **History Leaf Pruning**, and **SEE Pruning** (quiet & tactical).
- **LMR v2** with tuned logarithmic base table adjusted by PV, cut-node, improving flag (`ply-2` / `ply-4` fallback), TT-capture flag, killers, and 1-ply/2-ply continuation history.
- **Quiescence Search** with TT-move probe & ordering, stand-pat, delta pruning, MVV-LVA, and SEE filtering.
- **50-Move Draw Safety Guard** (`halfmove < 88`) preventing false cutoffs near draw limits.
- **Staged Move Ordering**: TT move &rarr; Good captures (MVV-LVA + capture history + SEE) &rarr; Killers &rarr; Countermove &rarr; Quiets (butterfly + 1-ply & 2-ply continuation history with gravity updates) &rarr; Bad captures.
- **Adaptive Soft/Hard Time Management** (stability and score-drop panic factors).
- **Lazy SMP** multi-threading via the UCI `Threads` option.
- Native **WDL reporting** (`UCI_ShowWDL`).

### Neural Network Evaluation — NNUE (`src/nnue.rs`, `src/bin/datagen.rs`, `src/bin/train_nnue.rs`)
- **Architecture:** Perspective-mirrored **`(768 → 256) × 2 → 1`** quantized **SCReLU** (`clamp(x, 0, QA)²`, `QA = 255`, `QB = 64`, `EVAL_SCALE = 400`).
- **Compact Weights:** `assets/kryvex.nnue` (**386 KB**, `KRVN` binary format) fits inside L2 CPU cache and runs at **~1.53M–1.72M NPS** on single-threaded x86_64.
- **Incremental Accumulator Stack:** Updated directly on `make_move` / `make_null_move` (normal moves, captures, promotions, castling, en passant), unit-tested bit-exact against full board refresh.
- **100% Original Pure-Rust Self-Play Pipeline:**
  - `datagen` generates quiet, non-check, search-labeled self-play positions (32-byte packed binary format) from Kryvex's own games.
  - `train_nnue` trains with AdamW, cosine LR annealing, horizontal mirror augmentation (`sq ^ 7`), quantization-safe weight clamping (`[-1.98, 1.98]`), weight decay (`wd_ft=1e-4`, `wd_out=5e-4`), and validation-split checkpointing.
  - Clean fallback to Kryvex 2.0's classical HCE via UCI option `UseNNUE = false`.

### Classical Evaluation Fallback (`src/eval.rs`)
- Tapered **PeSTO** middlegame/endgame piece values and piece-square tables.
- **16K-entry Per-Worker Eval Cache** eliminating redundant evaluations across transpositions and re-searches.
- **Pawn Hash Table** caching isolated, doubled, backward, **phalanx**, **connected pawn-pair**, candidate passer, and passed-pawn geometry.
- **Tiered Pawn-Attack Threats** differentiating minor, rook, and queen threats at zero extra bitboard pass cost.
- **Safe Piece Mobility** excluding squares attacked by enemy pawns.
- **Bishop Pair**, bad-bishop color-complex penalty, knight/bishop outposts, trapped-bishop detection.
- **Rook evaluation**: open/semi-open files, 7th rank, connected rooks, Tarrasch rule (behind passed pawns).
- **King Safety**: pawn shield, pawn storm, **uncastled center-king penalty**, open files near king, and quadratic attacker-zone danger table.
- **Middlegame Space Advantage**.
- **Passed Pawns**: rank curve, free-advance bonus, king-proximity scaling, and unstoppable-passer rule.
- **Endgame Scaling** for drawish opposite-colored bishop endings.

### Built-in Opening Book (`src/book.rs` + `assets/lichess_openings.txt`)
- Ships with **5,218 unique, legality-verified book positions** embedded directly into the binary (**zero Stockfish book data**):
  - **205 curated GM-level opening lines** (`GM_LINES`, high priority weights `60–100`):
    - **1.e4:** Sicilian (Najdorf, Sveshnikov, Dragon, Classical, Kan/Taimanov, Rossolimo, Alapin), Ruy Lopez (Berlin, Marshall, Breyer, Chigorin, Zaitsev), Italian (Giuoco Piano, Two Knights), Petrov, Scotch, French (Winawer, Classical, Tarrasch, Advance), Caro-Kann, Scandinavian, Pirc, Alekhine.
    - **1.d4:** QGD, QGA, Slav, Semi-Slav, Catalan, Nimzo-Indian, Queen's Indian, Bogo-Indian, King's Indian, Grünfeld, Benoni, Dutch, London, Trompowsky.
    - **Flank:** English Opening (Symmetrical & Reversed Sicilian), Réti / KIA, `1.b3`, `1.f4`.
  - **3,238 filtered CC0 1.0 Lichess ECO lines** (`assets/lichess_openings.txt`, sourced from [`lichess-org/chess-openings`](https://github.com/lichess-org/chess-openings), license in `assets/LICHESS_OPENINGS_LICENSE.txt`), excluding checkmates, traps, and irregular meme lines (`A00/A02/A03/B00`). Loaded with capped weights so GM mainlines stay preferred while legitimate ECO sidelines remain covered.
- `probe()` filters to moves within `≥40%` of the position's top weight to prevent weak sidelines from diluting mainline choices.
- Supports loading custom external text books (`weight|uci moves`) via UCI option `BookPath`.

---

## Quick Start (Build & Run)

### Prerequisites
- [Rust toolchain](https://rustup.rs/) (1.70+ recommended; tested on Rust `1.100.1`).

### Build from Source

```bash
git clone https://github.com/MinhSangVN/Kryvex-Chess.git
cd Kryvex-Chess

# Optimized native build (recommended)
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Binary location:
#   Linux/macOS: ./target/release/kryvex
#   Windows:     .\target\release\kryvex.exe
```

You can also use the included `Makefile`:
```bash
make build-native
make test
make bench
make perft
```

### Prebuilt Community Releases
When a version tag (`v*`) is pushed, GitHub Actions (`.github/workflows/release.yml`) automatically builds and publishes downloadable archives for:
- `kryvex-linux-x86_64.tar.gz`
- `kryvex-windows-x86_64.tar.gz`
- `kryvex-macos-arm64.tar.gz`

### CLI Commands

```bash
./target/release/kryvex              # Start UCI loop (for GUIs)
./target/release/kryvex --version    # Print engine name & version
./target/release/kryvex bench 10     # Run 12-position benchmark at depth 10
./target/release/kryvex perft 6      # Verify move generation from startpos
```

### UCI Options

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Hash` | spin | `64` | `1–4096` | Transposition table size in MB |
| `Threads` | spin | `1` | `1–64` | Lazy SMP search threads |
| `Clear Hash` | button | — | — | Clears the transposition table |
| `Move Overhead` | spin | `20` | `0–5000` | Safety buffer (ms) for time management |
| `OwnBook` | check | `true` | — | Use Kryvex's built-in GM opening book |
| `BookPath` | string | `<empty>` | — | Path to external line-based opening book (`weight\|uci moves`) |
| `UseNNUE` | check | `true` | — | Enable Kryvex 3.0's quantized SCReLU NNUE evaluation |
| `EvalFile` | string | `assets/kryvex.nnue` | — | Path to custom `KRVN` NNUE weight file |
| `Contempt` | spin | `0` | `-200–200` | Draw avoidance bias in centipawns |
| `UCI_ShowWDL` | check | `false` | — | Output Win/Draw/Loss probabilities (per-mille) |

---

## Kryvex 4.0 (AVX2 + 8-Bucket SCReLU NNUE) — Verified Results

### Major Upgrades in 4.0
- **Explicit AVX2 SIMD Kernels** (`_mm256_add_epi16`, `_mm256_sub_epi16`, `_mm256_mullo_epi16`, `_mm256_madd_epi16`) with exact overflow-safe integer bounds (`|out_w| ≤ 127`) + portable scalar fallback.
- **Fused Single-Pass Accumulator Updates** (`add_sub`, `add_sub_sub`, `add_add_sub_sub`) cutting L1 memory traffic 3×–4× on every `make_move`.
- **8 Output Buckets (`KRVN v2`)** specialized by total piece count (`(768 → 256)×2 → 8`, `402 KB`), backward-compatible with `v1` single-bucket files.
## Kryvex 5.0 (AVX-512BW + 512-Neuron 8-Bucket NNUE + Search v5)

### What's New in Kryvex 5.0
- **`(768 → 512) × 2 → 8` SCReLU NNUE (`KRVN v3`, `786 KB`):** Doubled hidden-layer width with `#[repr(align(64))]`, explicit **AVX-512BW SIMD** (32×`i16`/op) with automatic **AVX2** and scalar fallbacks, fused accumulator updates, and unit-tested bit-exact SIMD/scalar parity (`simd_matches_scalar_exact`).
- **Sparse-Bucket AdamW (`src/bin/train_nnue.rs`):** Tracks per-batch `bucket_counts[bk]` so sparse output buckets are never decayed on empty batches.
- **Search v5 (`src/search.rs`):** Inspired by Stockfish 19, PlentyChess 8.0, Stormphrax 8.0, and Viridithas — adds continuous **fractional LMR** (×1024 table), **`tt_pv` tracking**, **correction-complexity LMR**, **deeper/shallower LMR re-search**, and **quadratic history bonus** `(16*d*d + 128*d).min(2400)`.
- **Expanded GM Opening Book (`src/book.rs`):** **205 curated, legality-verified GM opening lines** (`+96` new lines across Sicilian, Ruy Lopez, Italian, Scotch, Petrov, French, Caro-Kann, QGD/Slav/Catalan, Nimzo/KID/Grünfeld/Benoni/Dutch, English/Réti).
- **Gen-5.1 Iterative Self-Distillation Dataset:** **1,390,300 quiet positions** (`562.5K` HCE + `392.9K` v4 d6 + `301.8K` v5 d6 + `133.0K` v5 d7; **2.757M effective samples** w/ horizontal mirror augmentation), trained 40 epochs (`λ=0.08`, `lr=0.006`, `val_loss=0.002760`).

### Benchmarks & Head-to-Head Proof (`matches/v5_benchmark.json`)

| Comparison | Result | Est. Elo Gain | Speed / Depth |
|---|---|---|---|
| `bench 12` (vs Kryvex 4.0) | **837 ms / 1,243,859 nodes** *(was 827 ms / 1,429,870)* | — | **−13.0% nodes** (`1.49M NPS` w/ 2× wider net) |
| **Kryvex 5.0 Gen 5.0 vs Kryvex 4.0** (`12g, 250ms`) | **7.0 – 5.0** (W:4 D:6 L:2) | **+58 Elo** | `d15.1 @ 1.45M` vs `d15.9 @ 1.79M` |
| **Gen 5.1 vs Gen 5.0 (same binary)** (`12g, 250ms`) | **7.0 – 5.0** (W:4 D:6 L:2) | **+58 Elo** | `d16.2 @ 1.72M` vs `d16.3 @ 1.67M` |
| **Kryvex 5.0 Gen 5.1 vs Kryvex 4.0** (`16g, 250ms`) | **8.5 – 7.5** (W:4 D:9 L:3) | **+22 Elo** | `d15.5 @ 1.53M` vs `d15.9 @ 1.88M` |
| **Kryvex 5.0 NNUE vs HCE** (`12g, 250ms`) | **8.5 – 3.5** (W:7 D:3 L:2) | **+154 Elo** | `d14.3 @ 1.45M` vs `d14.6 @ 1.83M` |

### Elo Calibration Ladder — Kryvex 5.0 vs Stockfish 19 (`UCI_LimitStrength`, `350 ms/move`)

| Stockfish 19 Target Elo | Kryvex 5.0 Score | W – D – L | Win Rate | Kryvex Avg / SF19 Avg |
|---|---|---|---|---|
| **2600** | **2.5 – 1.5** | 2 – 1 – 1 | **62.5%** *(+89 Elo)* | d17.2 / 1.65M vs d23.1 / 584k |
| **2800** | **1.5 – 2.5** | 1 – 1 – 2 | **37.5%** *(−89 Elo)* | d15.0 / 1.38M vs d25.2 / 470k |
| **3000** | **0.5 – 3.5** | 0 – 1 – 3 | **12.5%** *(−338 Elo)* | d16.3 / 1.28M vs d26.9 / 474k |

### 6-Game Final Boss Showdown Video vs Full Uncapped Stockfish 19 (`500 ms/move`)

- **16:9 Broadcast Video (English, Dual Final-Boss AI Voices, `1280×720`, `7:01`, `16.2 MB`):** [`video/kryvex_v5_vs_stockfish19_6games.mp4`](video/kryvex_v5_vs_stockfish19_6games.mp4)
- **Raw Data:** [`matches/kryvex_v5_vs_sf19_6g.pgn`](matches/kryvex_v5_vs_sf19_6g.pgn) &bull; [`matches/kryvex_v5_vs_sf19_6g.json`](matches/kryvex_v5_vs_sf19_6g.json)
- **Final Score:** **Kryvex 5.0 `0.0 – 6.0` Stockfish 19** (`W:0  D:0  L:6`) — includes a **74-move Queen's Gambit Declined battle** (`67/148` plies balanced) and **`d17.0 @ 1.84M NPS`** in the Grünfeld Defense.

*Honest note:* An experimental `Kryvex 6.0` horizontal king-file mirroring prototype (`KRVN v4`, no king-bucket split) achieved `val_loss=0.002401` across 60 epochs on `1.39M` positions but regressed **`4.0–8.0` (`-120 Elo`)** head-to-head against Kryvex 5.0 due to lost center/bishop-color/opposite-castling asymmetry; it was reverted cleanly. With `4` games per bracket (±100–200 Elo noise), **Kryvex 5.0** lands around **`~2775–2825 Elo`** and scores Kryvex's **first-ever half-point against SF19-3000** (`0.5–3.5`, up from `0.0–4.0`). Consistently crossing **3000+ Elo** requires **King-bucketed / threat-input NNUE** trained on **50M–1B+ positions** (e.g., Bullet on GPU), beyond the compute budget of a 2-vCPU CPU-only sandbox.

---

## Kryvex 4.0 (AVX2 + 8-Bucket NNUE) — Historical

- **Major-Piece Correction History** (`major_corrhist` hashing Rooks & Queens alongside `pawn_corrhist` and `minor_corrhist`), **ProbCut TT-store**, and **tighter aspiration backoff** (`window += window / 2 + 8`).
- **Gen-4 Self-Play Dataset:** **15,000 games → 955,464 quiet positions (1.887M w/ mirror aug)**, `val_loss = 0.002477` (`wd_ft=1e-5`, `wd_out=1e-5`, 35 epochs).

### Benchmarks & Head-to-Head Proof (`matches/v4_benchmark.json`)

| Comparison | Result | Est. Elo Gain | Speed / Depth |
|---|---|---|---|
| `bench 12` (vs Kryvex 3.0) | **827 ms / 1,429,870 nodes** *(was 1,341 ms / 1,889,268)* | — | **1.62× faster** (`1.73M NPS`) |
| **Kryvex 4.0 vs Kryvex 3.0** (`12g, 250ms`) | **8.0 – 4.0** (W:6 D:4 L:2) | **+120 Elo** | `d15.6 @ 1.86M` vs `d15.3 @ 1.61M` |
| **Kryvex 4.0 NNUE vs HCE** (`12g, 250ms`) | **8.0 – 4.0** (W:6 D:4 L:2) | **+120 Elo** | `d15.1 @ 1.64M` vs `d14.9 @ 1.64M` |

### Elo Calibration Ladder — Kryvex 4.0 vs Stockfish 19 (`UCI_LimitStrength`, `300 ms/move`)

| Stockfish 19 Target Elo | Kryvex 4.0 Score | W – D – L | Win Rate | Kryvex Avg / SF19 Avg |
|---|---|---|---|---|
| **2400** | **4.0 – 0.0** | 4 – 0 – 0 | **100.0%** | d14.6 / 1.62M vs d24.7 / 393k |
| **2600** | **2.5 – 1.5** | 2 – 1 – 1 | **62.5%** *(+89 Elo)* | d17.2 / 1.73M vs d21.4 / 487k |
| **2800** | **2.0 – 2.0** | 1 – 2 – 1 | **50.0%** *(Even)* | d15.0 / 1.77M vs d20.5 / 460k |
| **3000** | **0.0 – 4.0** | 0 – 0 – 4 | **0.0%** | d13.6 / 1.55M vs d29.2 / 458k |

*Honest note:* With `4` games per bracket, **Kryvex 4.0** lands cleanly around **`~2750–2800 Elo`** (`2.0–2.0` vs SF19-2800). Crossing **3000+ Elo** reliably requires scaling up to `HL=512+` with King Buckets, explicit AVX-512 VNNI kernels, and multi-million/tens-of-millions of self-play positions.

---

## Kryvex 3.0 (NNUE) — Training, Benchmarks & Results

### Self-Play Training Pipeline (100% Pure Rust, Zero External Weights)

```bash
# 1) Generate quiet labeled self-play games (out, games, depth, threads, use_nnue)
cargo run --release --bin datagen -- /tmp/kryvex_gen1.bin 4000 6 2 false

# 2) Train quantized SCReLU (768 -> 256)x2 -> 1 NNUE (data, out, epochs, wdl_lambda, lr)
cargo run --release --bin train_nnue -- /tmp/kryvex_all.bin assets/kryvex.nnue 45 0.05 0.008
```

**Dataset & Training Progression (`Kryvex 3.0 NNUE` vs `Kryvex 2.0 HCE`, paired `250ms/move`):**

| Iteration | Training Data | Settings | Val Loss | NNUE vs HCE (12 games) | Est. Elo vs HCE |
|---|---|---|---|---|---|
| **Gen 1** | 255,577 pos (4,000 games, d6) | `λ=0.25`, no mirror aug, 35 ep | `0.002380` *(3× overfit)* | 2.5 – 9.5 (W:1 D:3 L:8) | −232 |
| **Gen 2** | 562,540 pos (9,000 games, d5+d6) | `λ=0.05`, 2× mirror aug, `wd_ft=1e-4`, 28 ep | `0.003725` *(val < train)* | 6.0 – 6.0 (W:3 D:6 L:3) | **0** |
| **Gen 3 (Final)** | 562,540 pos (1.105M w/ aug) | `λ=0.05`, 2× mirror aug, `wd_ft=1e-4`, 45 ep | **`0.003713`** *(val < train)* | **7.0 – 5.0 (W:6 D:2 L:4)** | **+58 Elo** |

### Elo Calibration — Kryvex 3.0 NNUE vs Stockfish 19 (`UCI_LimitStrength`)

Paired alternating-color games (`250 ms/move`, `OwnBook=false`, `Threads=1`, `Hash=64 MB`, raw log: [`matches/v3_elo_ladder.json`](matches/v3_elo_ladder.json)):

| Stockfish 19 Target Elo | Kryvex 3.0 NNUE Score | W – D – L | Notable Result |
|---|---|---|---|
| **2000** | **2.0 / 2.0** | 2 – 0 – 0 | Clean 2–0 sweep (77p W, 60p B) |
| **2200** | **1.0 / 2.0** | 1 – 0 – 1 | Win as Black (88p) |
| **2400** | **0.0 / 2.0** | 0 – 0 – 2 | 164p & 163p battles |
| **2600** | **2.0 / 2.0** | 2 – 0 – 0 | **Clean 2–0 sweep (Checkmate as W & B!)** |
| **Total (2000–2600)** | **5.0 / 8.0** | **5 – 0 – 3** | *Small 8-game sample* |

### Kryvex 3.0 NNUE vs Full Uncapped Stockfish 19 (5-Game Match)

- **Time Control:** `500 ms` per move (`go movetime 500`), `Threads=1`, `Hash=64 MB`, `OwnBook=true`
- **Opponent:** Stockfish 19 (`sf_19` / `stockfish@19.0.2` WASM full SFNNv16 NNUE `nn-1a298aa575a0.nnue`)
- **Raw Data:** [`matches/kryvex_v3_vs_sf19.pgn`](matches/kryvex_v3_vs_sf19.pgn) &bull; [`matches/match_v3_summary.json`](matches/match_v3_summary.json)
- **Final Score:** **Kryvex 3.0 NNUE `0.0 – 5.0` Stockfish 19** (`W:0  D:0  L:5`)

| Game | White | Black | Opening | Moves | Kryvex 3.0 Avg | SF19 Avg |
|---|---|---|---|---|---|---|
| **1** | Kryvex 3.0 NNUE | Stockfish 19 | Open Game (1.e4 e5) | 44 | d13.0 / 1.17M NPS | d34.7 / 379k NPS |
| **2** | Stockfish 19 | Kryvex 3.0 NNUE | Sicilian Defense: Dragon Variation | 67 | d15.4 / 1.71M NPS | d33.7 / 520k NPS |
| **3** | Kryvex 3.0 NNUE | Stockfish 19 | Queen's Gambit Declined | 57 | d14.7 / 1.48M NPS | d31.1 / 481k NPS |
| **4** | Stockfish 19 | Kryvex 3.0 NNUE | Ruy Lopez: Berlin Defense | **80** | d15.2 / 1.57M NPS | d30.1 / 447k NPS |
| **5** | Kryvex 3.0 NNUE | Stockfish 19 | Catalan Opening | 60 | d15.7 / 1.72M NPS | d39.0 / 546k NPS |

### 3-Generation Summary vs Full Stockfish 19 (`500 ms/move`)

| Generation | Eval | Total Moves Survived | Balanced Plies (`\|eval\| ≤ 1.0`) | Avg Depth / NPS | SF19 Avg Depth |
|---|---|---|---|---|---|
| **Kryvex 1.0** | Classical HCE | 274 (54.8/g) | 180 / 546 (33.0%) | d15.2 / 1.71M NPS | d36.6 |
| **Kryvex 2.0** | Classical HCE + CorrHist | **318 (63.6/g)** | **240 / 634 (37.9%)** | **d16.1 / 1.81M NPS** | **d33.0** |
| **Kryvex 3.0** | **SCReLU NNUE (386 KB)** | 308 (61.6/g) | 224 / 614 (36.5%) | d14.8 / 1.53M NPS | d33.7 |

---

## Kryvex 2.0 Benchmarks & Stockfish 19 Results

### Standalone Speedup (Kryvex 1.0 → Kryvex 2.0)

| Benchmark | Kryvex 1.0 | Kryvex 2.0 | Improvement |
|---|---|---|---|
| `bench 10` | 328 ms / 484,946 nodes (1.48M NPS) | **184 ms / 326,401 nodes (1.77M NPS)** | **1.78× faster** (−32.7% nodes) |
| `bench 12` | 800 ms / 1,375,054 nodes (1.72M NPS) | **662 ms / 1,112,287 nodes (1.68M NPS)** | **1.21× faster** (−19.1% nodes) |
| Avg vs SF19 (`500ms/m`) | d15.2 / 1.71M NPS | **d16.1 / 1.81M NPS** | **+0.9 plies, +5.8% NPS** |
| Moves survived vs SF19 | 274 moves (54.8/game) | **318 moves (63.6/game)** | **+16.1% longer** |
| Balanced plies (`\|eval\| ≤ 1.0`) | 180 plies (36.0/game) | **240 plies (48.0/game)** | **+33.3% more equal play** |

### Elo Calibration vs Stockfish 19 (`UCI_LimitStrength`)

Paired alternating-color games (`250 ms/move`, `OwnBook=false`, `Threads=1`, `Hash=64 MB`, raw log: [`matches/v2_benchmark.json`](matches/v2_benchmark.json)):

| Stockfish 19 Target Elo | Kryvex 2.0 Score | W – D – L | Notable Result |
|---|---|---|---|
| **2000** | **1.5 / 2.0** | 1 – 1 – 0 | Checkmate in 33 moves (W) |
| **2200** | **2.0 / 2.0** | 2 – 0 – 0 | Clean 2–0 sweep |
| **2400** | **1.5 / 2.0** | 1 – 1 – 0 | Undefeated |
| **2600** | **1.0 / 2.0** | 1 – 0 – 1 | Checkmated SF19-2600 in 36 moves (B) |
| **Total (2000–2600)** | **6.0 / 8.0** | **5 – 2 – 1** | *Small 8-game sample* |

### Kryvex 2.0 vs Full Uncapped Stockfish 19 (5-Game Rematch)

- **Time Control:** `500 ms` per move (`go movetime 500`), `Threads=1`, `Hash=64 MB`, `OwnBook=true`
- **Opponent:** Stockfish 19 (`sf_19` / `stockfish@19.0.2` WASM full SFNNv16 NNUE `nn-1a298aa575a0.nnue`)
- **Raw Data:** [`matches/kryvex_v2_vs_sf19.pgn`](matches/kryvex_v2_vs_sf19.pgn) &bull; [`matches/match_v2_summary.json`](matches/match_v2_summary.json)
- **Final Score:** **Kryvex 2.0 `0.0 – 5.0` Stockfish 19** (`W:0  D:0  L:5`)

| Game | White | Black | Opening | Moves | Balanced Plies (`\|eval\| ≤ 1.0`) | Kryvex 2.0 Avg | SF19 Avg |
|---|---|---|---|---|---|---|---|
| **1** | Kryvex 2.0 | Stockfish 19 | Ruy Lopez: Berlin Defense | 65 | **56 / 130** | d15.9 / 1.75M NPS | d32.1 / 434k NPS |
| **2** | Stockfish 19 | Kryvex 2.0 | Sicilian Defense: Rossolimo Attack | 67 | **41 / 133** | d17.5 / 1.91M NPS | d31.5 / 442k NPS |
| **3** | Kryvex 2.0 | Stockfish 19 | Queen's Gambit Declined | 37 | 26 / 74 | d14.7 / 1.64M NPS | d40.0 / 483k NPS |
| **4** | Stockfish 19 | Kryvex 2.0 | Ruy Lopez: Morphy Defense | 69 | **39 / 137** | d15.8 / 1.75M NPS | d28.3 / 370k NPS |
| **5** | Kryvex 2.0 | Stockfish 19 | Nimzo-Indian Defense | **80** | **78 / 160** | d16.4 / 1.99M NPS | d33.3 / 537k NPS |

---

## Kryvex 1.0 Baseline Match vs Stockfish 19

We also preserve the original **Kryvex 1.0** 5-game match and its 9:16 showcase video for full version-to-version transparency.

- **Raw Data:** [`matches/kryvex_vs_sf19.pgn`](matches/kryvex_vs_sf19.pgn) &bull; [`matches/match_summary.json`](matches/match_summary.json)
- **9:16 Showcase Video (English, 1080×1920):** [`video/kryvex_vs_stockfish19_9x16.mp4`](video/kryvex_vs_stockfish19_9x16.mp4)

### Final Score: **Kryvex 1.0 `0.0 – 5.0` Stockfish 19** (`W:0  D:0  L:5`)

| Game | White | Black | Opening | Moves | Result | Kryvex Avg Depth / NPS | SF19 Avg Depth / NPS |
|---|---|---|---|---|---|---|---|
| **1** | Kryvex 1.0 | Stockfish 19 | English Opening: Reversed Sicilian | 37 | **0–1** (Checkmate) | d14.4 / 1,671,702 | d36.2 / 436,176 |
| **2** | Stockfish 19 | Kryvex 1.0 | Sicilian Defense: Najdorf Variation | 38 | **1–0** (Checkmate) | d14.5 / 1,591,270 | d38.6 / 470,266 |
| **3** | Kryvex 1.0 | Stockfish 19 | Queen's Gambit Declined | **97** | **0–1** (Checkmate) | d16.7 / 1,831,995 | d27.2 / 379,977 |
| **4** | Stockfish 19 | Kryvex 1.0 | Ruy Lopez: Morphy Defense | 57 | **1–0** (Checkmate) | d16.4 / 1,845,332 | d35.9 / 467,821 |
| **5** | Kryvex 1.0 | Stockfish 19 | Queen's Indian Defense | 45 | **0–1** (Checkmate) | d13.8 / 1,592,472 | d45.2 / 414,867 |

### Reproduce Match, Benchmark & Video

```bash
python3 scripts/benchmark_v2.py all   # Run v2-vs-v1 A/B & SF19 Elo calibration
python3 scripts/run_match.py          # Re-run the fair 5-game UCI match vs SF19
python3 scripts/render_video.py       # Re-render the 1080x1920 9:16 video
```

The video board and pieces use the **Green** board (`9rdwe`) and piece set (`ejgfv`) from [GiorgioMegrelli/chess.com-boards-and-pieces](https://github.com/GiorgioMegrelli/chess.com-boards-and-pieces):

<p align="center">
  <img src="assets/board-preview.png" width="320" alt="Board style preview" />
</p>

---

## Roadmap

- [x] **Kryvex 2.0 (Search & HCE):** 2-bucket cache-aligned TT, 2-ply continuation history, pawn & non-pawn correction histories, conservative singular extensions + multi-cut, LMR v2, history leaf pruning, qsearch TT ordering, 16K eval cache, tiered pawn threats, and SF19 Elo calibration (**6.0/8.0** vs SF19 2000–2600).
- [x] **Kryvex 3.0 (Original SCReLU NNUE):** Pure-Rust `(768 → 256)×2 → 1` quantized SCReLU NNUE (`assets/kryvex.nnue`, `386 KB`), incremental accumulator, multithreaded `datagen` & `train_nnue` binaries trained on **562,540 quiet self-play positions (1.105M w/ mirror aug)**. Beats Kryvex 2.0 HCE **7.0–5.0 (+58 Elo)** and sweeps SF19-2600 **2.0–0.0**.
- [x] **Kryvex 4.0 (AVX2 + 8-Bucket NNUE):** Explicit AVX2 SIMD kernels, fused single-pass accumulator updates, 8 output buckets (`KRVN v2`, `402 KB`), `major_corrhist`, ProbCut TT-store, and **955,464 quiet self-play positions (1.887M w/ mirror aug)**. Beats Kryvex 3.0 **8.0–4.0 (+120 Elo)**, sweeps SF19-2400 **4.0–0.0**, beats SF19-2600 **2.5–1.5**, and draws SF19-2800 **2.0–2.0**.
- [x] **Kryvex 5.0 (AVX-512BW + 512-Neuron NNUE + Search v5):** `(768 → 512)×2 → 8` (`KRVN v3`, `786 KB`), AVX-512BW/AVX2/scalar SIMD, sparse-bucket AdamW, fractional LMR ×1024 + `tt_pv` + deeper/shallower re-search + quadratic history, 5,218-position Lichess CC0 + GM opening book, **1.39M self-play positions (2.76M w/ aug)**. Beats HCE **8.5–3.5 (+154 Elo)**, leads Kryvex 4.0 **15.5–12.5** combined, and earns Kryvex's **first draw vs SF19-3000 (0.5–3.5)**.
- [x] **Kryvex 6.0 APEX (Aggressive King-Hunt Style):** Adds `Aggression` (default `30`, `0..100`) bitboard king-zone attack pressure + queen-retention spark, King-Zone LMR (`-420` frac for quiet attacks near enemy king), conservative singular double extensions, `Contempt=12`. Reaches **`2.0–2.0` vs SF19-2800 (`d18.2 @ 2.13M NPS`, out-searching SF19-2800)**, **`0.5–3.5` vs SF19-3000**, and earns Kryvex's **FIRST-EVER REAL DRAW vs FULL UNCAPPED STOCKFISH 19 (`1/2–1/2`, Game 5 Grünfeld, `122/122` plies equal, `d21.5 @ 2.15M NPS`, max swing `33 cp`!)** in the 6-game showdown (`0.5–5.5`).
- [ ] **Kryvex 7.0 (Road to 3000+):** King-bucketed / threat-input NNUE trained via GPU/Bullet on 50M–1B+ positions, plus SPRT-tuned search parameters.
- [ ] **Syzygy Endgame Tablebase** probing.
- [ ] **Polyglot `.bin`** binary opening book reader.
- [ ] **Aggressive Personality Mode** (inspired by Patricia) for human sparring and dynamic sacrifices.

---

## References & Acknowledgments

- [CCRL 40/15 Rating List](https://computerchess.org.uk/4040/index.html)
- [Stockfish](https://github.com/official-stockfish/Stockfish) (SF19 SFNNv16 benchmark opponent & search inspiration)
- [Triumviratus](https://github.com/Tors3/Triumviratus) (PawnPair / PassedPawn architectural inspiration)
- **Reckless** (quiet move-ordering, TT prefetch, capture history concepts)
- [Patricia](https://github.com/Adam-Kulju/Patricia) (aggressive king-safety / dynamic play inspiration)
- [chess.com-boards-and-pieces](https://github.com/GiorgioMegrelli/chess.com-boards-and-pieces) (board & piece assets used in the showcase video)
- [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) (CC0 1.0 public-domain ECO opening lines integrated in `assets/lichess_openings.txt`)

---

## License

Kryvex is released under the [MIT License](LICENSE).
