<p align="center">
  <img src="assets/kryvex-logo.png" width="240" alt="Kryvex Chess Engine" />
</p>

<h1 align="center">Kryvex</h1>

<p align="center">
  <strong>Open-source UCI chess engine written from scratch in pure Rust with an original self-trained 512-neuron SCReLU NNUE.</strong><br/>
  Zero external crates &bull; Magic Bitboards &bull; AVX-512BW / AVX2 SIMD &bull; Lazy SMP &bull; 5,218-position Lichess CC0 Opening Book
</p>

<p align="center">
  <a href="https://github.com/MinhSangVN/Kryvex-Chess/releases/latest"><img src="https://img.shields.io/github/v/release/MinhSangVN/Kryvex-Chess?color=a855f7&label=release" alt="Latest Release"/></a>
  <a href="https://github.com/MinhSangVN/Kryvex-Chess/releases"><img src="https://img.shields.io/github/downloads/MinhSangVN/Kryvex-Chess/total?color=38bdf8&label=downloads" alt="Downloads"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e.svg" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/language-Rust%202021-orange.svg" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/eval-SCReLU%20NNUE%20(512)-38bdf8.svg" alt="SCReLU NNUE"/>
  <img src="https://img.shields.io/badge/protocol-UCI-769656.svg" alt="UCI Protocol"/>
</p>

<p align="center">
  <a href="https://github.com/MinhSangVN/Kryvex-Chess/releases/latest"><strong>⬇ Download Latest Release (v7.1.0)</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;&bull;&nbsp;
  <a href="#benchmarks--verified-results">Benchmarks</a>
  &nbsp;&bull;&nbsp;
  <a href="#uci-options">UCI Options</a>
  &nbsp;&bull;&nbsp;
  <a href="#build-from-source">Build</a>
</p>

---

## Download (Prebuilt Binaries)

Download the latest ready-to-play release from the **[GitHub Releases](https://github.com/MinhSangVN/Kryvex-Chess/releases/latest)** page — just like Stockfish. Every archive includes the `kryvex` engine binary, `assets/kryvex.nnue`, `assets/lichess_openings.txt`, `LICENSE`, and `README.md`.

| Platform | CPU Build | Archive | Recommended For |
|---|---|---|---|
| **Windows x86_64** | **AVX2** (`v3`) | `kryvex-windows-x86_64-avx2.zip` | Windows 10/11 PCs (most users) |
| **Windows x86_64** | **Portable** | `kryvex-windows-x86_64-portable.zip` | Older Windows PCs |
| **Linux x86_64** | **AVX-512BW** (`v4`) | `kryvex-linux-x86_64-avx512.tar.gz` | Modern Intel/AMD CPUs (fastest) |
| **Linux x86_64** | **AVX2** (`v3`) | `kryvex-linux-x86_64-avx2.tar.gz` | Most Linux desktops/laptops |
| **Linux x86_64** | **Portable** | `kryvex-linux-x86_64-portable.tar.gz` | Older CPUs / max compatibility |
| **macOS ARM64** | **Apple Silicon** | `kryvex-macos-arm64.tar.gz` | M1/M2/M3/M4 Macs |

> **Setup in any GUI** (Arena, CuteChess, Lucas Chess, Nibbler, BanksiaGUI, ChessBase, Lichess-Bot): extract the archive into a folder and register the `kryvex` (or `kryvex.exe`) executable as a **UCI engine**. Keep `assets/kryvex.nnue` in the same folder hierarchy for automatic NNUE loading.

---

## Highlights — Kryvex 7.1 AEGIS (Gen 7.0 NNUE)

**Kryvex 7.1 AEGIS** pairs the hardened `AEGIS` search with **Gen 7.0**, a brand-new pure-NNUE self-distilled `(768 → 512)×2 → 8` network (`786 KB`) trained on **1,859,442 unique quiet positions** (**3.69M effective training samples** with horizontal mirror augmentation; dropped all old classical HCE positions so every label comes from NNUE self-play!):

- **Gen 7.0 NNUE (`+44 Elo` vs Gen 5.1):** Scores **`13.5 – 10.5`** (`W:9 D:9 L:6`) in 24 paired games vs Gen 5.1, cuts `bench 12` nodes by **`−24.6%`**, and achieves Kryvex's **best-ever score vs `SF19-3000` (`1.0 – 3.0`, 2 draws, `−191 Elo`)**.
- **Strictly Zero-Sum King-Pressure Evaluation:** Eliminates non-antisymmetric phantom tempo bias from `raw_eval()` and removes the asymmetric queen-bias term so `NMP`, `RFP`, and `Razoring` evaluate king safety symmetrically and accurately.
- **AEGIS King-Danger Pruning Guards:** Tracks incoming danger around our own king to skip reckless `RFP`, `Razoring`, and unverified `NMP` during heavy mating attacks — cutting blunder swings in half against full Stockfish 19.
- **PV Singular Extensions (`depth >= 10`):** Activates singular extensions on Principal Variation nodes (previously skipped) to find forced tactical defenses and deep mating shots.
- **Aggressive Personality Control:** Tune `Aggression` (`0–100`, default `25`) and `Contempt` (`-200..200`, default `8`) directly via UCI.
- **Independent Opening Book (`5,218` positions):** Combines **205 curated GM lines** with **3,238 CC0 1.0 Lichess ECO lines** (`assets/lichess_openings.txt`, license in `assets/LICHESS_OPENINGS_LICENSE.txt`) — **zero Stockfish book data**.

---

## Benchmarks & Verified Results

All matches are real, unedited games played on a single CPU thread (`Hash=64 MB`). Raw PGNs and JSON logs live in [`matches/`](matches/).

### Head-to-Head (`matches/gen7_nnue_benchmark.json` & `matches/v7_aegis_benchmark.json`)

| Matchup | Score | W – D – L | Est. Elo | Avg Depth / NPS |
|---|---|---|---|---|
| **Gen 7.0 (`1.86M` pure-NNUE) vs Gen 5.1** (`24g, 250ms`) | **13.5 – 10.5** | **9 – 9 – 6** | **+44 Elo** | `d14.5 @ 1.81M` vs `d14.3 @ 1.79M` |
| **Kryvex 7.0 AEGIS (`Aggr=25`) vs 6.0 APEX** (`12g, 250ms`) | **7.0 – 5.0** | **5 – 4 – 3** | **+58 Elo** | `d13.8 @ 1.71M` vs `d14.9 @ 1.71M` |
| Kryvex 7.0 Pure (`Aggr=0`) vs 6.0 APEX (`12g, 250ms`) | 6.5 – 5.5 | 3 – 7 – 2 | +29 Elo | `d16.4 @ 2.06M` vs `d17.5 @ 2.06M` |

### Stockfish 19 Calibration Ladder (`UCI_LimitStrength`, `350 ms/move`)

| Opponent | Kryvex 7.1 (Gen 7.0) | Kryvex 7.0 (Gen 5.1) | Best Depth / NPS |
|---|---|---|---|
| **SF19-2800** | 1.0 – 3.0 (`W:0 D:2 L:2`) | 1.0 – 3.0 (`W:1 D:0 L:3`) | `d14.8 @ 1.72M NPS` |
| **SF19-3000** | **1.0 – 3.0 (`W:0 D:2 L:2`, −191 Elo)** | 0.5 – 3.5 (`W:0 D:1 L:3`) | **`d19.2 @ 1.93M NPS`** (v7.0) |

### 6-Game Showdown vs Full Uncapped Stockfish 19 (`500 ms/move`)

- **9:16 Vertical Showcase Video (`1080×1920`, `6:49`, `19.1 MB`):** [`video/kryvex_v7_aegis_vs_stockfish19_9x16.mp4`](video/kryvex_v7_aegis_vs_stockfish19_9x16.mp4)
- **Raw Match Data:** [`matches/kryvex_v7_vs_sf19_6g.pgn`](matches/kryvex_v7_vs_sf19_6g.pgn) &bull; [`matches/kryvex_v7_vs_sf19_6g.json`](matches/kryvex_v7_vs_sf19_6g.json)

| Game | White | Black | Opening | Moves | Balanced Plies | Max Swing | Result |
|---|---|---|---|---|---|---|---|
| **G1** | Kryvex 7.0 | SF19 | Sicilian Dragon: Yugoslav | 44 | 41/88 | 384 cp | `0-1` |
| **G2** | SF19 | Kryvex 7.0 | King's Indian: Classical | 53 | 28/105 | 528 cp | `1-0` |
| **G3** | Kryvex 7.0 | SF19 | Italian: Two Knights Attack | 79 | 51/158 | **120 cp** | `0-1` |
| **G4** | SF19 | Kryvex 7.0 | Queen's Gambit Declined | 71 | 52/141 | **124 cp** | `1-0` |
| **G5** | **Kryvex 7.0** | **SF19** | **Grünfeld: Exchange Attack** | **35** | **58/70** | **103 cp** | **`½–½`** |
| **G6** | SF19 | Kryvex 7.0 | Ruy Lopez: Marshall Style | 68 | 32/135 | **134 cp** | `1-0` |

> **Final Score:** `Kryvex 7.0 AEGIS 0.5 – 5.5 Stockfish 19` — **second consecutive draw against full uncapped Stockfish 19** (peaking at **`+1.30`** on move `30. Kg2` in Game 5 before repeating!). Tactical blunder swings in G3–G6 dropped by more than half vs `6.0 APEX` (`210–279 cp` → `103–134 cp`).
>
> **Honest Strength Note:** On 1–2 CPU threads with a 786 KB pure-Rust self-play network, Kryvex plays around **~2775–2850 Elo** (trading blows with SF19-2800 and drawing SF19-3000 & full SF19 occasionally). Consistently defeating full uncapped Stockfish 19 (~3600+ Elo) requires a larger king-bucketed / threat-input NNUE trained on GPU across 50M–1B+ positions.

---

## Architecture Overview

| Component | Details |
|---|---|
| **Board & Movegen** | Plain magic bitboards, 16-bit moves, incremental Zobrist & pawn hashes, perft-verified |
| **Search** | PVS, Iterative Deepening, Aspiration Windows, 2-bucket lockless TT, Correction History (`pawn`/`minor`/`major`), Fractional LMR (×1024), `tt_pv`, PV Singular Extensions + Multi-Cut, AEGIS King-Danger RFP/NMP/Razoring guards, ProbCut, LMP, SEE Pruning, Lazy SMP |
| **NNUE Eval** | `(768 → 512)×2 → 8` quantized SCReLU (`KRVN v3`, `786 KB`), AVX-512BW / AVX2 / scalar SIMD |
| **HCE Fallback** | PeSTO tapered eval, pawn hash table, safe mobility, king safety, unstoppable passers (`UseNNUE=false`) |
| **Opening Book** | 205 GM lines + 3,238 Lichess CC0 1.0 lines = **5,218 unique positions** + external `BookPath` support |
| **Self-Play Pipeline** | Pure-Rust `datagen` + `train_nnue` (sparse-bucket AdamW, mirror aug, cosine LR) |

---

## Quick Start

```bash
# Run UCI mode (for chess GUIs)
./kryvex

# Print engine version
./kryvex --version

# Run 12-position benchmark at depth 12
./kryvex bench 12

# Verify move generation from startpos
./kryvex perft 6
```

### UCI Options

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Hash` | spin | `64` | `1–4096` | Transposition table size (MB) |
| `Threads` | spin | `1` | `1–64` | Lazy SMP search threads |
| `Clear Hash` | button | — | — | Clear the transposition table |
| `Move Overhead` | spin | `20` | `0–5000` | Time management safety buffer (ms) |
| `OwnBook` | check | `true` | — | Use built-in 5,218-position opening book |
| `BookPath` | string | `<empty>` | — | Load custom book (`weight\|uci moves`) |
| `UseNNUE` | check | `true` | — | Enable quantized SCReLU NNUE evaluation |
| `EvalFile` | string | `assets/kryvex.nnue` | — | Path to custom `KRVN` NNUE file |
| `Contempt` | spin | `8` | `-200–200` | Draw avoidance bias (cp) |
| `Aggression` | spin | `25` | `0–100` | King-zone attack flair (`0` calm – `100` wild) |
| `UCI_ShowWDL` | check | `false` | — | Report Win/Draw/Loss probabilities |

---

## Build from Source

Requires Rust `1.70+` (tested on `1.100.1`).

```bash
git clone https://github.com/MinhSangVN/Kryvex-Chess.git
cd Kryvex-Chess

# Native optimized build (fastest for your machine)
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Run tests & benchmark
cargo test --release
./target/release/kryvex bench 12
```

### Version History

| Version | Key Milestone |
|---|---|
| **7.1 AEGIS** | Gen 7.0 pure-NNUE network (`1.86M` pos / `3.69M` aug, 45 ep, `val=0.002859`): **`+44 Elo` vs Gen 5.1**, **`1.0–3.0` vs SF19-3000**, `−24.6%` bench nodes |
| **7.0 AEGIS** | Zero-sum king-pressure fix, AEGIS king-danger pruning guards, PV singular extensions (**`+58 Elo` vs 6.0**, 2nd draw vs full SF19) |
| **6.0 APEX** | `Aggression` & king-hunt LMR style (**`2.0–2.0` vs SF19-2800**, **1st-ever draw vs full SF19**) |
| **5.0** | `(768→512)×2→8` AVX-512BW NNUE, Search v5, 5,218-pos Lichess CC0 book (**1.39M positions**) |
| **4.0** | AVX2 SIMD + 8-bucket NNUE + `major_corrhist` (**`+120 Elo` vs 3.0**) |
| **3.0** | First pure-Rust self-play SCReLU NNUE (`(768→256)×2→1`, **`2.0–0.0` vs SF19-2600**) |
| **2.0** | Modern PVS search + classical HCE + Lazy SMP |
| **1.0** | Initial magic-bitboard UCI engine in pure Rust |

---

## Repository Structure

```text
Kryvex-Chess/
├── src/                  # Core Rust engine (bitboards, movegen, search, NNUE, UCI, book)
│   └── bin/              # Self-play datagen & pure-Rust NNUE trainer
├── assets/               # Logo, kryvex.nnue weights, Lichess CC0 opening book & license
├── matches/              # Verified PGNs & JSON benchmark results
├── scripts/              # Benchmark, match-runner & video rendering scripts
├── tests/                # Unit, legality & perft test suites
├── video/                # Unedited match showcase videos
└── .github/workflows/    # Automated CI tests & multi-platform GitHub Releases
```

---

## License

Licensed under the [MIT License](LICENSE). Opening book lines from [`lichess-org/chess-openings`](https://github.com/lichess-org/chess-openings) are dedicated to the public domain under CC0 1.0 (see [`assets/LICHESS_OPENINGS_LICENSE.txt`](assets/LICHESS_OPENINGS_LICENSE.txt)).
