#!/usr/bin/env python3
"""
Scientific Strength Suite for Kryvex 2.0:
  1) Head-to-head paired match: Kryvex 2.0 vs Kryvex 1.0 (10 games, equal time)
  2) Elo Calibration vs Stockfish 19 (UCI_LimitStrength at 2000, 2200, 2400, 2600)
  3) Rematch vs Full Uncapped Stockfish 19 (5 games, 500ms/move, saved to matches/)
"""

from __future__ import annotations

import datetime
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
KRYVEX_V2 = str(ROOT / "target" / "release" / "kryvex")
KRYVEX_V1 = "/tmp/kryvex_v1"
SF19_JS = "/tmp/sf19-npm/node_modules/stockfish/bin/stockfish-19-single.js"
MATCH_DIR = ROOT / "matches"
MATCH_DIR.mkdir(parents=True, exist_ok=True)


class UCIEngine:
    def __init__(self, name: str, cmd: List[str], options: Optional[Dict[str, str]] = None):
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
        while self.readline() != "uciok":
            pass
        self.send("setoption name Hash value 64")
        self.send("setoption name Threads value 1")
        if options:
            for k, v in options.items():
                self.send(f"setoption name {k} value {v}")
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
        while self.readline() != "readyok":
            pass

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.is_ready()

    def go(self, moves_uci: List[str], movetime_ms: int) -> Tuple[str, Dict]:
        if moves_uci:
            self.send("position startpos moves " + " ".join(moves_uci))
        else:
            self.send("position startpos")
        self.send(f"go movetime {movetime_ms}")
        info = {"depth": 0, "score_cp": 0, "score_mate": None, "nodes": 0, "nps": 0, "is_book": False}
        best = "0000"
        while True:
            line = self.readline()
            if line.startswith("info "):
                if "string book move" in line:
                    info["is_book"] = True
                m_d = re.search(r"\bdepth (\d+)", line)
                m_cp = re.search(r"\bscore cp (-?\d+)", line)
                m_m = re.search(r"\bscore mate (-?\d+)", line)
                m_n = re.search(r"\bnodes (\d+)", line)
                m_nps = re.search(r"\bnps (\d+)", line)
                if m_d: info["depth"] = int(m_d.group(1))
                if m_cp: info["score_cp"] = int(m_cp.group(1)); info["score_mate"] = None
                elif m_m:
                    info["score_mate"] = int(m_m.group(1))
                    info["score_cp"] = 30000 if info["score_mate"] > 0 else -30000
                if m_n: info["nodes"] = int(m_n.group(1))
                if m_nps: info["nps"] = int(m_nps.group(1))
            elif line.startswith("bestmove"):
                best = line.split()[1]
                break
        return best, info

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def play_one(white: UCIEngine, black: UCIEngine, seed: List[str], movetime_ms: int, max_plies: int = 200) -> Tuple[str, str, int, Dict]:
    board = chess.Board()
    white.new_game()
    black.new_game()
    moves = list(seed)
    for u in moves:
        board.push_uci(u)
    stats = {white.name: {"d": [], "nps": []}, black.name: {"d": [], "nps": []}}

    while not board.is_game_over(claim_draw=False) and not board.is_repetition(3) and not board.is_fifty_moves() and len(moves) < max_plies:
        eng = white if board.turn == chess.WHITE else black
        u, info = eng.go(moves, movetime_ms)
        mv = chess.Move.from_uci(u)
        if mv not in board.legal_moves:
            return ("0-1" if board.turn == chess.WHITE else "1-0"), f"Illegal move by {eng.name}: {u}", len(moves), stats
        board.push(mv)
        moves.append(u)
        if not info["is_book"] and info["nodes"] > 0:
            stats[eng.name]["d"].append(info["depth"])
            stats[eng.name]["nps"].append(info["nps"])

    if board.is_checkmate():
        return ("1-0" if board.turn == chess.BLACK else "0-1"), "Checkmate", len(moves), stats
    if board.is_stalemate():
        return "1/2-1/2", "Stalemate", len(moves), stats
    if board.is_insufficient_material():
        return "1/2-1/2", "Insufficient material", len(moves), stats
    if board.is_repetition(3):
        return "1/2-1/2", "Threefold repetition", len(moves), stats
    if board.is_fifty_moves():
        return "1/2-1/2", "50-move rule", len(moves), stats
    return "1/2-1/2", f"Adjudicated draw ({max_plies} plies)", len(moves), stats


def estimate_elo_diff(score: float, total: int) -> str:
    p = score / max(1, total)
    if p <= 0.0:
        return "<-400"
    if p >= 1.0:
        return ">+400"
    diff = -400.0 * math.log10(1.0 / p - 1.0)
    return f"{diff:+.0f}"


OPENING_SEEDS = [
    ("Ruy Lopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    ("Sicilian Najdorf", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("Nimzo-Indian", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
]


def run_v2_vs_v1() -> Dict:
    print("=== [1/2] Head-to-Head A/B: Kryvex 2.0 vs Kryvex 1.0 (10 games, 200ms/move) ===", flush=True)
    v2 = UCIEngine("Kryvex 2.0", [KRYVEX_V2], {"OwnBook": "false"})
    v1 = UCIEngine("Kryvex 1.0", [KRYVEX_V1], {"OwnBook": "false"})
    pts_v2 = pts_v1 = 0.0
    w = d = l = 0
    v2_d, v2_nps, v1_d, v1_nps = [], [], [], []
    games = []
    try:
        for i, (name, seed) in enumerate(OPENING_SEEDS):
            for flip in (False, True):
                white, black = (v1, v2) if flip else (v2, v1)
                res, term, plies, st = play_one(white, black, seed, 200)
                if res == "1-0":
                    if white is v2: pts_v2 += 1; w += 1
                    else: pts_v1 += 1; l += 1
                elif res == "0-1":
                    if black is v2: pts_v2 += 1; w += 1
                    else: pts_v1 += 1; l += 1
                else:
                    pts_v2 += 0.5; pts_v1 += 0.5; d += 1
                v2_d.extend(st["Kryvex 2.0"]["d"])
                v2_nps.extend(st["Kryvex 2.0"]["nps"])
                v1_d.extend(st["Kryvex 1.0"]["d"])
                v1_nps.extend(st["Kryvex 1.0"]["nps"])
                tag = "V2(B)" if flip else "V2(W)"
                print(f"  G{len(games)+1:2d} [{name:16s} {tag}] {res:7s} ({term}, {plies}p)", flush=True)
                games.append({"opening": name, "v2_white": not flip, "result": res, "termination": term, "plies": plies})
    finally:
        v2.close()
        v1.close()

    elo = estimate_elo_diff(pts_v2, 10)
    summary = {
        "v2_points": pts_v2,
        "v1_points": pts_v1,
        "wins": w,
        "draws": d,
        "losses": l,
        "estimated_elo_gain": elo,
        "v2_avg_depth": round(sum(v2_d) / max(1, len(v2_d)), 1),
        "v2_avg_nps": int(sum(v2_nps) / max(1, len(v2_nps))),
        "v1_avg_depth": round(sum(v1_d) / max(1, len(v1_d)), 1),
        "v1_avg_nps": int(sum(v1_nps) / max(1, len(v1_nps))),
        "games": games,
    }
    print(f"--> V2 vs V1 SCORE: {pts_v2:.1f} - {pts_v1:.1f} (W:{w} D:{d} L:{l}) | Est. Elo Gain: {elo}", flush=True)
    print(f"    V2: d{summary['v2_avg_depth']} @ {summary['v2_avg_nps']:,} NPS | V1: d{summary['v1_avg_depth']} @ {summary['v1_avg_nps']:,} NPS\n", flush=True)
    return summary


def run_elo_ladder() -> List[Dict]:
    print("=== [2/2] Elo Calibration: Kryvex 2.0 vs Stockfish 19 (UCI_LimitStrength) ===", flush=True)
    elos = [2000, 2200, 2400, 2600]
    results = []
    v2 = UCIEngine("Kryvex 2.0", [KRYVEX_V2], {"OwnBook": "false"})
    try:
        for target_elo in elos:
            sf = UCIEngine(f"SF19-{target_elo}", ["node", SF19_JS], {
                "UCI_LimitStrength": "true",
                "UCI_Elo": str(target_elo),
            })
            pts_v2 = 0.0
            w = d = l = 0
            pair_seeds = [OPENING_SEEDS[0], OPENING_SEEDS[2]]
            try:
                for idx, (oname, seed) in enumerate(pair_seeds):
                    flip = idx == 1
                    white, black = (sf, v2) if flip else (v2, sf)
                    res, term, plies, _ = play_one(white, black, seed, 250)
                    if res == "1-0":
                        if white is v2: pts_v2 += 1; w += 1
                        else: l += 1
                    elif res == "0-1":
                        if black is v2: pts_v2 += 1; w += 1
                        else: l += 1
                    else:
                        pts_v2 += 0.5; d += 1
                    print(f"  vs SF19-{target_elo} [{oname:12s} {'B' if flip else 'W'}] {res:7s} ({term}, {plies}p)", flush=True)
            finally:
                sf.close()
            results.append({"sf_elo": target_elo, "v2_points": pts_v2, "total": 2, "w": w, "d": d, "l": l})
            print(f"  --> vs SF19 {target_elo}: {pts_v2:.1f}/2.0 (W:{w} D:{d} L:{l})", flush=True)
    finally:
        v2.close()
    return results


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if mode in ("all", "v1"):
        out["v2_vs_v1"] = run_v2_vs_v1()
    if mode in ("all", "ladder"):
        out["elo_ladder"] = run_elo_ladder()
    out_path = MATCH_DIR / "v2_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved benchmark report: {out_path}")


if __name__ == "__main__":
    main()
