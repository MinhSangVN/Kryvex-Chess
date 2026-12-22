#!/usr/bin/env python3
"""
Scientific Strength Evaluation for Kryvex 4.0 (AVX2 + 8-Bucket SCReLU NNUE):
  1) Kryvex 4.0 vs Kryvex 3.0 (12 paired games, 250ms/move)
  2) Kryvex 4.0 NNUE vs HCE (12 paired games, 250ms/move)
  3) Elo Ladder vs Stockfish 19 (UCI_LimitStrength 2400, 2600, 2800, 3000 — 4 games each, 300ms/move)
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess

ROOT = Path(__file__).resolve().parent.parent
BIN_V4 = str(ROOT / "target" / "release" / "kryvex")
BIN_V3 = "/tmp/kryvex_v3"
NET_V3 = "/tmp/kryvex_v3.nnue"
SF19_JS = "/tmp/sf19-npm/node_modules/stockfish/bin/stockfish-19-single.js"
OUT_JSON = ROOT / "matches" / "v4_benchmark.json"

SEEDS = [
    ("Ruy Lopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    ("Sicilian Najdorf", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("QGD", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("Nimzo-Indian", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("French", ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"]),
]


class UCIEngine:
    def __init__(self, name: str, cmd: List[str], options: Optional[Dict[str, str]] = None):
        self.name = name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.send("uci")
        while self.readline() != "uciok":
            pass
        self.send("setoption name Hash value 64")
        self.send("setoption name Threads value 1")
        if options:
            for k, v in options.items():
                self.send(f"setoption name {k} value {v}")
        self.ready()

    def send(self, s: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(s + "\n")
        self.proc.stdin.flush()

    def readline(self) -> str:
        assert self.proc.stdout is not None
        return self.proc.stdout.readline().strip()

    def ready(self) -> None:
        self.send("isready")
        while self.readline() != "readyok":
            pass

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.ready()

    def go(self, moves: List[str], ms: int) -> Tuple[str, int, int]:
        if moves:
            self.send("position startpos moves " + " ".join(moves))
        else:
            self.send("position startpos")
        self.send(f"go movetime {ms}")
        d = nps = 0
        while True:
            l = self.readline()
            if l.startswith("info "):
                md = re.search(r"\bdepth (\d+)", l)
                mn = re.search(r"\bnps (\d+)", l)
                if md:
                    d = int(md.group(1))
                if mn:
                    nps = int(mn.group(1))
            elif l.startswith("bestmove"):
                return l.split()[1], d, nps

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def elo_str(score: float, total: int) -> str:
    p = score / max(1, total)
    if p <= 0.0:
        return "<-400"
    if p >= 1.0:
        return ">+400"
    return f"{-400.0 * math.log10(1.0 / p - 1.0):+.0f}"


def play_match(a: UCIEngine, b: UCIEngine, seeds: List[Tuple[str, List[str]]], ms: int, title: str) -> Dict:
    print(f"=== {title} ({len(seeds)*2} games, {ms}ms/move) ===", flush=True)
    pts_a = pts_b = 0.0
    w = d = l = 0
    ad, an, bd, bn = [], [], [], []
    games = []
    for oname, seed in seeds:
        for flip in (False, True):
            W, B = (b, a) if flip else (a, b)
            board = chess.Board()
            W.new_game()
            B.new_game()
            moves = list(seed)
            for u in moves:
                board.push_uci(u)
            while (
                not board.is_game_over(claim_draw=False)
                and not board.is_repetition(3)
                and not board.is_fifty_moves()
                and len(moves) < 190
            ):
                eng = W if board.turn == chess.WHITE else B
                u, dp, nps = eng.go(moves, ms)
                board.push(chess.Move.from_uci(u))
                moves.append(u)
                if dp > 0 and nps > 0:
                    if eng is a:
                        ad.append(dp); an.append(nps)
                    else:
                        bd.append(dp); bn.append(nps)
            if board.is_checkmate():
                res = "1-0" if board.turn == chess.BLACK else "0-1"
            else:
                res = "1/2-1/2"
            if res == "1-0":
                if W is a: pts_a += 1; w += 1
                else: pts_b += 1; l += 1
            elif res == "0-1":
                if B is a: pts_a += 1; w += 1
                else: pts_b += 1; l += 1
            else:
                pts_a += 0.5; pts_b += 0.5; d += 1
            print(f"  [{oname:16s} {a.name}({'B' if flip else 'W'})] {res:7s} ({len(moves)}p)", flush=True)
            games.append({"opening": oname, "a_white": not flip, "result": res, "plies": len(moves)})
    est = elo_str(pts_a, len(games))
    summary = {
        "a_name": a.name, "b_name": b.name,
        "a_points": pts_a, "b_points": pts_b,
        "w": w, "d": d, "l": l, "est_elo": est,
        "a_avg_depth": round(sum(ad) / max(1, len(ad)), 1),
        "a_avg_nps": int(sum(an) / max(1, len(an))),
        "b_avg_depth": round(sum(bd) / max(1, len(bd)), 1),
        "b_avg_nps": int(sum(bn) / max(1, len(bn))),
        "games": games,
    }
    print(f"--> {a.name} vs {b.name}: {pts_a:.1f} - {pts_b:.1f} (W:{w} D:{d} L:{l}) | Est. Elo: {est}", flush=True)
    print(f"    {a.name}: d{summary['a_avg_depth']} @ {summary['a_avg_nps']:,} NPS | {b.name}: d{summary['b_avg_depth']} @ {summary['b_avg_nps']:,} NPS\n", flush=True)
    return summary


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out: Dict = {}
    if mode in ("all", "v3"):
        a = UCIEngine("V4", [BIN_V4], {"OwnBook": "false", "UseNNUE": "true"})
        b = UCIEngine("V3", [BIN_V3], {"OwnBook": "false", "UseNNUE": "true", "EvalFile": NET_V3})
        try:
            out["v4_vs_v3"] = play_match(a, b, SEEDS, 250, "Kryvex 4.0 (AVX2 8-bkt) vs Kryvex 3.0 (Scalar 1-bkt)")
        finally:
            a.close(); b.close()

    if mode in ("all", "hce"):
        a = UCIEngine("V4-NNUE", [BIN_V4], {"OwnBook": "false", "UseNNUE": "true"})
        b = UCIEngine("V4-HCE", [BIN_V4], {"OwnBook": "false", "UseNNUE": "false"})
        try:
            out["v4_vs_hce"] = play_match(a, b, SEEDS, 250, "Kryvex 4.0 NNUE vs Classical HCE")
        finally:
            a.close(); b.close()

    if mode in ("all", "ladder"):
        ladder = []
        a = UCIEngine("V4-NNUE", [BIN_V4], {"OwnBook": "false", "UseNNUE": "true"})
        try:
            for target_elo in [2400, 2600, 2800, 3000]:
                sf = UCIEngine(f"SF19-{target_elo}", ["node", SF19_JS], {
                    "UCI_LimitStrength": "true",
                    "UCI_Elo": str(target_elo),
                })
                try:
                    res = play_match(a, sf, SEEDS[:2], 300, f"Kryvex 4.0 vs Stockfish 19 ({target_elo} Elo)")
                    ladder.append({"sf_elo": target_elo, **res})
                finally:
                    sf.close()
        finally:
            a.close()
        out["elo_ladder"] = ladder

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
