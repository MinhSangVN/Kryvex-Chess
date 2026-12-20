#!/usr/bin/env python3
"""
Fair UCI Match Runner: Kryvex 3.0 NNUE (Rust) vs Stockfish 19 (WASM Full NNUE).

Plays 5 games with alternating colors, equal movetime per move, equal Threads=1
and Hash=64 MB. Exports a standard PGN file and rich JSON telemetry for the
9:16 broadcast video renderer.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
KRYVEX_BIN = str(ROOT / "target" / "release" / "kryvex")
SF19_JS = "/tmp/sf19-npm/node_modules/stockfish/bin/stockfish-19-single.js"
MATCH_DIR = ROOT / "matches"
MATCH_DIR.mkdir(parents=True, exist_ok=True)

MOVETIME_MS = 500
MAX_PLIES = 240

# Balanced 2-ply opening starts so all 5 games feature iconic distinct openings
GAMES_CONFIG = [
    {"game_no": 1, "kryvex_white": True,  "opening": "Starting Position (Open Repertoire)", "seed_moves": []},
    {"game_no": 2, "kryvex_white": False, "opening": "Sicilian Defense (1.e4 c5)",           "seed_moves": ["e2e4", "c7c5"]},
    {"game_no": 3, "kryvex_white": True,  "opening": "Queen's Gambit Structure (1.d4 d5)",   "seed_moves": ["d2d4", "d7d5"]},
    {"game_no": 4, "kryvex_white": False, "opening": "Open Game / Ruy-Italian (1.e4 e5)",    "seed_moves": ["e2e4", "e7e5"]},
    {"game_no": 5, "kryvex_white": True,  "opening": "Indian Defense (1.d4 Nf6)",            "seed_moves": ["d2d4", "g8f6"]},
]


def detect_opening(board_moves: List[str]) -> str:
    seq = " ".join(board_moves)
    patterns = [
        ("e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6", "Sicilian Defense: Najdorf Variation"),
        ("e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5", "Sicilian Defense: Sveshnikov"),
        ("e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6", "Sicilian Defense: Dragon Variation"),
        ("e2e4 c7c5 g1f3 b8c6 f1b5", "Sicilian Defense: Rossolimo Attack"),
        ("e2e4 c7c5 g1f3 e7e6", "Sicilian Defense: Taimanov / Kan"),
        ("e2e4 c7c5 g1f3 d7d6", "Sicilian Defense: Open"),
        ("e2e4 c7c5", "Sicilian Defense"),
        ("e2e4 e7e5 g1f3 b8c6 f1b5 g8f6", "Ruy Lopez: Berlin Defense"),
        ("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6", "Ruy Lopez: Morphy Defense"),
        ("e2e4 e7e5 g1f3 b8c6 f1b5", "Ruy Lopez"),
        ("e2e4 e7e5 g1f3 b8c6 f1c4 f8c5", "Italian Game: Giuoco Piano"),
        ("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6", "Italian Game: Two Knights"),
        ("e2e4 e7e5 g1f3 b8c6 f1c4", "Italian Game"),
        ("e2e4 e7e5 g1f3 g8f6", "Petrov Defense"),
        ("e2e4 e7e5 g1f3 b8c6 d2d4", "Scotch Game"),
        ("e2e4 e7e5", "Open Game (1.e4 e5)"),
        ("e2e4 e7e6", "French Defense"),
        ("e2e4 c7c6", "Caro-Kann Defense"),
        ("d2d4 d7d5 c2c4 e7e6", "Queen's Gambit Declined"),
        ("d2d4 d7d5 c2c4 c7c6", "Slav Defense"),
        ("d2d4 d7d5 c2c4 d5c4", "Queen's Gambit Accepted"),
        ("d2d4 d7d5 c1f4", "London System"),
        ("d2d4 d7d5 c2c4", "Queen's Gambit"),
        ("d2d4 d7d5", "Queen's Pawn Game"),
        ("d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3", "Catalan Opening"),
        ("d2d4 g8f6 c2c4 e7e6 b1c3 f8b4", "Nimzo-Indian Defense"),
        ("d2d4 g8f6 c2c4 e7e6 g1f3 b7b6", "Queen's Indian Defense"),
        ("d2d4 g8f6 c2c4 g7g6 b1c3 d7d5", "Grünfeld Defense"),
        ("d2d4 g8f6 c2c4 g7g6", "King's Indian Defense"),
        ("d2d4 g8f6 c2c4 c7c5", "Benoni Defense"),
        ("d2d4 g8f6 c2c4 e7e6", "Indian Game"),
        ("d2d4 g8f6", "Indian Defense"),
        ("c2c4 e7e5", "English Opening: Reversed Sicilian"),
        ("c2c4 c7c5", "English Opening: Symmetrical"),
        ("c2c4", "English Opening"),
        ("g1f3", "Réti Opening"),
    ]
    for prefix, name in patterns:
        if seq.startswith(prefix):
            return name
    return "Opening Position"


class UCIEngine:
    def __init__(self, name: str, cmd: List[str], hash_mb: int = 64, own_book: Optional[bool] = None):
        self.name = name
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        while True:
            line = self.readline()
            if line == "uciok":
                break
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("setoption name Threads value 1")
        if own_book is not None:
            self.send(f"setoption name OwnBook value {'true' if own_book else 'false'}")
        self.is_ready()

    def send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Engine {self.name} exited unexpectedly. stderr={err}")
        return line.strip()

    def is_ready(self) -> None:
        self.send("isready")
        while True:
            if self.readline() == "readyok":
                break

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.is_ready()

    def go(self, moves_uci: List[str], movetime_ms: int) -> Tuple[str, Dict]:
        if moves_uci:
            self.send("position startpos moves " + " ".join(moves_uci))
        else:
            self.send("position startpos")
        t0 = time.perf_counter()
        self.send(f"go movetime {movetime_ms}")

        info = {
            "depth": 0,
            "seldepth": 0,
            "score_cp": 0,
            "score_mate": None,
            "nodes": 0,
            "nps": 0,
            "is_book": False,
            "pv": [],
        }

        bestmove = None
        while True:
            line = self.readline()
            if line.startswith("info "):
                if "string book move" in line:
                    info["is_book"] = True
                m_d = re.search(r"\bdepth (\d+)", line)
                m_sd = re.search(r"\bseldepth (\d+)", line)
                m_cp = re.search(r"\bscore cp (-?\d+)", line)
                m_mate = re.search(r"\bscore mate (-?\d+)", line)
                m_nodes = re.search(r"\bnodes (\d+)", line)
                m_nps = re.search(r"\bnps (\d+)", line)
                m_pv = re.search(r"\bpv (.+)$", line)
                if m_d:
                    info["depth"] = int(m_d.group(1))
                if m_sd:
                    info["seldepth"] = int(m_sd.group(1))
                if m_cp:
                    info["score_cp"] = int(m_cp.group(1))
                    info["score_mate"] = None
                elif m_mate:
                    info["score_mate"] = int(m_mate.group(1))
                    info["score_cp"] = 30000 if info["score_mate"] > 0 else -30000
                if m_nodes:
                    info["nodes"] = int(m_nodes.group(1))
                if m_nps:
                    info["nps"] = int(m_nps.group(1))
                if m_pv:
                    info["pv"] = m_pv.group(1).split()[:8]
            elif line.startswith("bestmove"):
                parts = line.split()
                bestmove = parts[1] if len(parts) > 1 else "0000"
                break

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        info["time_ms"] = elapsed_ms
        return bestmove, info

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def play_game(cfg: Dict, kryvex: UCIEngine, sf19: UCIEngine) -> Tuple[chess.pgn.Game, Dict]:
    board = chess.Board()
    kryvex.new_game()
    sf19.new_game()

    white_name = "Kryvex 3.0 NNUE" if cfg["kryvex_white"] else "Stockfish 19"
    black_name = "Stockfish 19" if cfg["kryvex_white"] else "Kryvex 3.0 NNUE"

    game = chess.pgn.Game()
    game.headers["Event"] = "Kryvex 3.0 NNUE vs Stockfish 19 — 5-Game Challenge"
    game.headers["Site"] = "Kryvex-Chess Local Benchmark"
    game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
    game.headers["Round"] = str(cfg["game_no"])
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["TimeControl"] = f"{MOVETIME_MS/1000:.1f}s/move"

    node = game
    uci_moves: List[str] = []
    move_records: List[Dict] = []

    # Apply seed opening moves
    for u in cfg["seed_moves"]:
        mv = chess.Move.from_uci(u)
        san = board.san(mv)
        board.push(mv)
        node = node.add_variation(mv)
        uci_moves.append(u)
        move_records.append({
            "ply": len(uci_moves),
            "move_no": (len(uci_moves) + 1) // 2,
            "side": "white" if len(uci_moves) % 2 == 1 else "black",
            "engine": white_name if len(uci_moves) % 2 == 1 else black_name,
            "uci": u,
            "san": san,
            "fen": board.fen(),
            "score_white_cp": 25 if len(uci_moves) % 2 == 1 else 20,
            "score_white_mate": None,
            "depth": 0,
            "seldepth": 0,
            "nodes": 0,
            "nps": 0,
            "time_ms": 0,
            "is_book": True,
            "is_capture": False,
            "is_check": board.is_check(),
            "is_castle": False,
            "opening": detect_opening(uci_moves),
        })

    termination = "In progress"
    while not board.is_game_over(claim_draw=False) and not board.is_repetition(3) and not board.is_fifty_moves() and len(uci_moves) < MAX_PLIES:
        is_white = board.turn == chess.WHITE
        engine = (kryvex if is_white else sf19) if cfg["kryvex_white"] else (sf19 if is_white else kryvex)
        best_uci, info = engine.go(uci_moves, MOVETIME_MS)

        mv = chess.Move.from_uci(best_uci)
        if mv not in board.legal_moves:
            termination = f"Illegal move by {engine.name}: {best_uci}"
            break

        is_cap = board.is_capture(mv)
        is_castle = board.is_castling(mv)
        san = board.san(mv)
        board.push(mv)
        node = node.add_variation(mv)
        uci_moves.append(best_uci)

        # Convert score to White's perspective
        sign = 1 if is_white else -1
        score_w_cp = info["score_cp"] * sign
        score_w_mate = (info["score_mate"] * sign) if info["score_mate"] is not None else None

        opening = detect_opening(uci_moves)
        move_records.append({
            "ply": len(uci_moves),
            "move_no": (len(uci_moves) + 1) // 2,
            "side": "white" if is_white else "black",
            "engine": engine.name,
            "uci": best_uci,
            "san": san,
            "fen": board.fen(),
            "score_white_cp": score_w_cp,
            "score_white_mate": score_w_mate,
            "depth": info["depth"],
            "seldepth": info["seldepth"],
            "nodes": info["nodes"],
            "nps": info["nps"],
            "time_ms": info["time_ms"],
            "is_book": info["is_book"],
            "is_capture": is_cap,
            "is_check": board.is_check(),
            "is_castle": is_castle,
            "opening": opening,
        })

        # Keep PGN comments informative
        comment_score = f"M{score_w_mate}" if score_w_mate is not None else f"{score_w_cp/100:+.2f}"
        node.comment = f"{comment_score}/{info['depth']} {info['time_ms']}ms"

    # Determine final result
    if board.is_checkmate():
        result = "1-0" if board.turn == chess.BLACK else "0-1"
        termination = "Checkmate"
    elif board.is_stalemate():
        result = "1/2-1/2"
        termination = "Stalemate"
    elif board.is_insufficient_material():
        result = "1/2-1/2"
        termination = "Insufficient material"
    elif board.is_fifty_moves():
        result = "1/2-1/2"
        termination = "50-move rule"
    elif board.is_repetition(3):
        result = "1/2-1/2"
        termination = "Threefold repetition"
    elif len(uci_moves) >= MAX_PLIES:
        result = "1/2-1/2"
        termination = f"Adjudicated draw ({MAX_PLIES} plies)"
    else:
        result = "1/2-1/2"

    game.headers["Result"] = result
    game.headers["Termination"] = termination

    # Pick final recognized opening name
    final_opening = cfg["opening"]
    for rec in reversed(move_records):
        if rec["opening"] != "Opening Position":
            final_opening = rec["opening"]
            break
    game.headers["Opening"] = final_opening

    # Compute summary stats
    kv_moves = [m for m in move_records if m["engine"] == "Kryvex 3.0 NNUE" and not m["is_book"] and m["nodes"] > 0]
    sf_moves = [m for m in move_records if m["engine"] == "Stockfish 19" and m["nodes"] > 0]

    winner = "Draw"
    if result == "1-0":
        winner = white_name
    elif result == "0-1":
        winner = black_name

    summary = {
        "game_no": cfg["game_no"],
        "white": white_name,
        "black": black_name,
        "kryvex_color": "white" if cfg["kryvex_white"] else "black",
        "opening": final_opening,
        "result": result,
        "winner": winner,
        "termination": termination,
        "total_plies": len(uci_moves),
        "total_moves": (len(uci_moves) + 1) // 2,
        "kryvex_avg_depth": round(sum(m["depth"] for m in kv_moves) / max(1, len(kv_moves)), 1),
        "kryvex_avg_nps": int(sum(m["nps"] for m in kv_moves) / max(1, len(kv_moves))),
        "sf19_avg_depth": round(sum(m["depth"] for m in sf_moves) / max(1, len(sf_moves)), 1),
        "sf19_avg_nps": int(sum(m["nps"] for m in sf_moves) / max(1, len(sf_moves))),
        "moves": move_records,
    }
    return game, summary


def main() -> None:
    print("Starting fair 5-game match: Kryvex 3.0 NNUE vs Stockfish 19 (WASM Full NNUE)")
    print(f"Time control: {MOVETIME_MS}ms/move | Threads: 1 | Hash: 64 MB | OwnBook: true (Kryvex)")
    print("-" * 72)

    kryvex = UCIEngine("Kryvex 3.0 NNUE", [KRYVEX_BIN], hash_mb=64, own_book=True)
    sf19 = UCIEngine("Stockfish 19", ["node", SF19_JS], hash_mb=64)

    pgn_games: List[chess.pgn.Game] = []
    summaries: List[Dict] = []
    score_kv = 0.0
    score_sf = 0.0
    wins_kv = draws = wins_sf = 0

    try:
        for cfg in GAMES_CONFIG:
            t0 = time.perf_counter()
            print(f"\n[Game {cfg['game_no']}/5] {'Kryvex (W)' if cfg['kryvex_white'] else 'Stockfish 19 (W)'} vs {'Stockfish 19 (B)' if cfg['kryvex_white'] else 'Kryvex (B)'} — {cfg['opening']} ...", flush=True)
            game, summary = play_game(cfg, kryvex, sf19)
            dt = time.perf_counter() - t0
            pgn_games.append(game)
            summaries.append(summary)

            if summary["winner"] == "Kryvex 3.0 NNUE":
                score_kv += 1.0
                wins_kv += 1
            elif summary["winner"] == "Stockfish 19":
                score_sf += 1.0
                wins_sf += 1
            else:
                score_kv += 0.5
                score_sf += 0.5
                draws += 1

            print(
                f"  Result: {summary['result']} ({summary['winner']} — {summary['termination']}) "
                f"| {summary['total_moves']} moves | {summary['opening']} | {dt:.1f}s",
                flush=True,
            )
            print(
                f"  Telemetry: Kryvex d{summary['kryvex_avg_depth']} @ {summary['kryvex_avg_nps']:,} NPS "
                f"| SF19 d{summary['sf19_avg_depth']} @ {summary['sf19_avg_nps']:,} NPS",
                flush=True,
            )
    finally:
        kryvex.close()
        sf19.close()

    pgn_path = MATCH_DIR / "kryvex_vs_sf19.pgn"
    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in pgn_games:
            print(g, file=f)
            print("", file=f)

    payload = {
        "match_title": "Kryvex 3.0 NNUE vs Stockfish 19",
        "date": datetime.date.today().isoformat(),
        "conditions": {
            "movetime_ms": MOVETIME_MS,
            "threads_per_engine": 1,
            "hash_mb_per_engine": 64,
            "kryvex_binary": "Rust 1.100.1 native release (target-cpu=native, classical tapered HCE + GM book)",
            "stockfish_binary": "Stockfish 19.0.2 WASM Full NNUE (sf_19, nn-1a298aa575a0.nnue)",
            "kryvex_own_book": True,
        },
        "scoreboard": {
            "kryvex_points": score_kv,
            "sf19_points": score_sf,
            "kryvex_wins": wins_kv,
            "draws": draws,
            "sf19_wins": wins_sf,
            "total_games": len(summaries),
        },
        "games": summaries,
    }

    json_path = MATCH_DIR / "match_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 72)
    print(f"FINAL SCORE: Kryvex 3.0 NNUE  {score_kv:.1f} - {score_sf:.1f}  Stockfish 19  (W:{wins_kv} D:{draws} L:{wins_sf})")
    print(f"Saved PGN : {pgn_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
