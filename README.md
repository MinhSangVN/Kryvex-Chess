<p align="center">
  <img src="assets/kryvex-logo.png" width="280" alt="Kryvex Chess Engine Logo" />
</p>

<h1 align="center">Kryvex</h1>

<p align="center">
  <strong>A fast, open-source UCI chess engine written from scratch in Rust.</strong><br/>
  Zero external dependencies &bull; Magic Bitboards &bull; Tapered Evaluation &bull; Lazy SMP &bull; Built-in GM Opening Book
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-a855f7.svg" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/language-Rust%202021-orange.svg" alt="Rust 2021"/>
  <img src="https://img.shields.io/badge/protocol-UCI-769656.svg" alt="UCI Protocol"/>
  <img src="https://img.shields.io/badge/opening%20book-808%20positions-f4c95d.svg" alt="Opening Book"/>
</p>

---

## Overview

**Kryvex** is a community-accessible, open-source UCI chess engine written completely from scratch in **Rust** with zero third-party crates. It compiles into a compact native binary that plugs directly into any UCI-compatible chess GUI (Arena, CuteChess, Lucas Chess, Nibbler, BanksiaGUI, ChessBase, Lichess-Bot, etc.).

Its search and evaluation design draws conceptual inspiration from classic chess-programming literature and leading open-source engines tracked on the [CCRL 40/15 Rating List](https://computerchess.org.uk/4040/index.html) — including **Stockfish 19**, **Triumviratus**, **Reckless**, **Patricia**, **Pawnocchio**, **Viridithas**, and **Alexandria** — while remaining a 100% independent, clean-room Rust implementation.

> **Transparency Note:** Kryvex 1.0 uses a fast classical tapered evaluation (PeSTO + pawn hash + positional terms) rather than a pre-trained neural network downloaded from another engine. As shown in our [5-Game Match vs Stockfish 19](#5-game-match-vs-stockfish-19) below, Stockfish 19's SFNNv16 NNUE still wins decisively (`5–0`). All match logs, PGNs, and the 9:16 showcase video are 100% real and unedited.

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
- **Principal Variation Search (PVS)** with mate-distance pruning.
- **Lockless Generation-Aware Transposition Table** (XOR-keyed atomic 16-byte slots, prefetch hint, `hashfull` reporting).
- **Check Extensions** and **Internal Iterative Reductions (IIR)**.
- **Reverse Futility Pruning (RFP)** and **Razoring**.
- **Null-Move Pruning (NMP)** with adaptive reduction `R`, zugzwang guard, and high-depth verification search.
- **ProbCut** shallow capture cutoffs.
- **Late Move Pruning (LMP)**, **Futility Pruning**, and **SEE Pruning** (quiet & tactical).
- **Late Move Reductions (LMR)** with logarithmic base table adjusted by PV, improving flag, killers, and history score.
- **Quiescence Search** with stand-pat, delta pruning, MVV-LVA, and SEE filtering.
- **Staged Move Ordering**: TT move &rarr; Good captures (MVV-LVA + capture history + SEE) &rarr; Killers &rarr; Countermove &rarr; Quiets (butterfly + 1-ply continuation history with gravity updates) &rarr; Bad captures.
- **Adaptive Soft/Hard Time Management** (stability and score-drop panic factors).
- **Lazy SMP** multi-threading via the UCI `Threads` option.
- Native **WDL reporting** (`UCI_ShowWDL`).

### Evaluation (`src/eval.rs`)
- Tapered **PeSTO** middlegame/endgame piece values and piece-square tables.
- **Pawn Hash Table** caching isolated, doubled, backward, **phalanx**, **connected pawn-pair**, candidate passer, and passed-pawn geometry.
- **Safe Piece Mobility** excluding squares attacked by enemy pawns.
- **Bishop Pair**, bad-bishop color-complex penalty, knight/bishop outposts, trapped-bishop detection.
- **Rook evaluation**: open/semi-open files, 7th rank, connected rooks, Tarrasch rule (behind passed pawns).
- **King Safety**: pawn shield, pawn storm, open files near king, and quadratic attacker-zone danger table.
- **Middlegame Space Advantage**.
- **Passed Pawns**: rank curve, free-advance bonus, king-proximity scaling, and unstoppable-passer rule.
- **Endgame Scaling** for drawish opposite-colored bishop endings.

### Built-in Grandmaster Opening Book (`src/book.rs`)
- Ships with **109 curated GM-level opening lines** yielding **808 unique book positions**, all verified for strict legality by `cargo test`:
  - **1.e4:** Sicilian (Najdorf, Sveshnikov, Dragon, Classical, Kan/Taimanov, Rossolimo, Alapin), Ruy Lopez (Berlin, Marshall, Breyer, Chigorin, Zaitsev), Italian (Giuoco Piano, Two Knights), Petrov, Scotch, French (Winawer, Classical, Tarrasch, Advance), Caro-Kann, Scandinavian, Pirc, Alekhine.
  - **1.d4:** QGD, QGA, Slav, Semi-Slav, Catalan, Nimzo-Indian, Queen's Indian, Bogo-Indian, King's Indian, Grünfeld, Benoni, Dutch, London, Trompowsky.
  - **Flank:** English Opening (Symmetrical & Reversed Sicilian), Réti / KIA.
- Supports loading custom external text books via UCI option `BookPath`.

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
| `Contempt` | spin | `0` | `-200–200` | Draw avoidance bias in centipawns |
| `UCI_ShowWDL` | check | `false` | — | Output Win/Draw/Loss probabilities (per-mille) |

---

## 5-Game Match vs Stockfish 19

We ran a **real, fair, unedited 5-game match** between **Kryvex 1.0** (native Rust release, classical HCE + built-in GM book) and **Stockfish 19** (`sf_19` / `stockfish@19.0.2` WASM full SFNNv16 NNUE `nn-1a298aa575a0.nnue`).

- **Time Control:** `500 ms` per move (`go movetime 500`)
- **Hardware / Settings:** `Threads=1`, `Hash=64 MB` per engine, alternating colors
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

### Highlights
- **~3.9× Raw Speed Advantage vs SF19 WASM:** Kryvex 1.0 averaged **1.71M NPS** (peaking past **2.79M NPS** in endgames) compared to Stockfish 19 WASM's **434k NPS**.
- **97-Move Queen's Gambit Battle (Game 3):** Kryvex held Stockfish 19 within ±1.0 pawn for ~26 moves out of the opening before Stockfish's neural evaluation gradually squeezed out the endgame.
- **Standalone Bench:** `kryvex bench 12` completes in **800 ms** (**1,718,817 NPS**, 1,375,054 nodes).

### Reproduce Match & Video

```bash
python3 scripts/run_match.py      # Re-run the fair 5-game UCI match
python3 scripts/render_video.py   # Re-render the 1080x1920 9:16 video
```

The video board and pieces use the **Green** board (`9rdwe`) and piece set (`ejgfv`) from [GiorgioMegrelli/chess.com-boards-and-pieces](https://github.com/GiorgioMegrelli/chess.com-boards-and-pieces):

<p align="center">
  <img src="assets/board-preview.png" width="320" alt="Board style preview" />
</p>

---

## Roadmap

- [ ] **Kryvex 1.1:** Texel tuning of all evaluation parameters via self-play games, 2-ply continuation history, singular extensions, correction history.
- [ ] **Kryvex 2.0 (NNUE):** Original self-trained HalfKA / PawnPair + PassedPawn NNUE network (inspired by Stockfish, Triumviratus, Viridithas, and Pawnocchio) trained on Kryvex's own self-play dataset.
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

---

## License

Kryvex is released under the [MIT License](LICENSE).
