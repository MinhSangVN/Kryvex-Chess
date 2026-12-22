#!/usr/bin/env python3
"""Kryvex 5.0 benchmark suite:
  1) Kryvex 5.0 vs Kryvex 4.0 (12 games, 250ms/move)
  2) Kryvex 5.0 (NNUE) vs Kryvex 5.0 (HCE) (12 games, 250ms/move)
  3) Kryvex 5.0 vs Stockfish 19 UCI_LimitStrength ladder (2600/2800/3000/3200, 4g each, 350ms/move)
"""
import json
import math
import os
import re
import subprocess
import sys
import chess
import chess.pgn

V5_BIN = "./target/release/kryvex"
V5_NET = "assets/kryvex.nnue"
V4_BIN = "/tmp/kryvex_v4"
V4_NET = "/tmp/kryvex_v4.nnue"
SF_CMD = ["node", "/tmp/sf19-npm/node_modules/stockfish/bin/stockfish-19-single.js"]

# Diverse GM opening suite spanning Classical, Sicilian, French, Caro-Kann, Queen's Gambit,
# Nimzo-Indian, KID, Grunfeld, Catalan, Slav, English, Reti.
OPENINGS = [
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"],  # Najdorf
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1"],          # Ruy Lopez
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5"],                          # QGD
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],                                  # Nimzo-Indian
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"],                  # Caro-Kann
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"],                  # KID
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "f8b4"],                                  # French Winawer
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"],                                  # Grunfeld
    ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"],                                  # English
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "e7e6"],                  # Semi-Slav
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c5", "e1g1"],                          # Reti / KIA
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6"],                  # Italian Giuoco
]


def elo_diff(score: float, games: int) -> str:
    if games == 0:
        return "n/a"
    p = score / games
    if p >= 0.999:
        return ">+400"
    if p <= 0.001:
        return "<-400"
    return f"{round(-400.0 * math.log10(1.0 / p - 1.0)):+d}"


class UciEngine:
    def __init__(self, cmd, options=None, name="engine"):
        self.name = name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self.send("uci")
        self._wait("uciok")
        for k, v in (options or {}).items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self._wait("readyok")

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait(self, token):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} exited waiting for {token}")
            if token in line:
                return line

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self._wait("readyok")

    def go(self, moves, movetime_ms):
        if moves:
            self.send("position startpos moves " + " ".join(moves))
        else:
            self.send("position startpos")
        self.send(f"go movetime {movetime_ms}")
        depth = 0
        nps = 0
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} exited during search")
            if line.startswith("info ") and "depth " in line:
                m = re.search(r"\bdepth (\d+)", line)
                if m:
                    depth = int(m.group(1))
                m = re.search(r"\bnps (\d+)", line)
                if m:
                    nps = int(m.group(1))
            elif line.startswith("bestmove "):
                bm = line.split()[1]
                return bm, depth, nps

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def play_match(label, eng_a_spec, eng_b_spec, num_games, movetime_ms, openings):
    ea = UciEngine(*eng_a_spec)
    eb = UciEngine(*eng_b_spec)
    w = d = l = 0
    da_sum = na_sum = ca = 0
    db_sum = nb_sum = cb = 0
    print(f"\n=== {label} ({num_games} games, {movetime_ms}ms/move) ===", flush=True)
    for g in range(num_games):
        op = openings[(g // 2) % len(openings)]
        a_is_white = (g % 2 == 0)
        board = chess.Board()
        moves = []
        for u in op:
            mv = chess.Move.from_uci(u)
            if mv not in board.legal_moves:
                break
            board.push(mv)
            moves.append(u)

        ea.new_game()
        eb.new_game()
        ply_cap = 220
        while not board.is_game_over(claim_draw=True) and len(moves) < ply_cap:
            is_a_turn = (board.turn == chess.WHITE) == a_is_white
            eng = ea if is_a_turn else eb
            bm, dep, nps = eng.go(moves, movetime_ms)
            if is_a_turn:
                if dep: da_sum += dep; ca += 1
                if nps: na_sum += nps
            else:
                if dep: db_sum += dep; cb += 1
                if nps: nb_sum += nps
            try:
                mv = chess.Move.from_uci(bm)
                if mv not in board.legal_moves:
                    raise ValueError("illegal")
            except Exception:
                res = "0-1" if board.turn == chess.WHITE else "1-0"
                break
            board.push(mv)
            moves.append(bm)
        else:
            res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"

        if res == "1/2-1/2":
            d += 1
            tag = "D"
        elif (res == "1-0" and a_is_white) or (res == "0-1" and not a_is_white):
            w += 1
            tag = "W"
        else:
            l += 1
            tag = "L"
        side_str = "W" if a_is_white else "B"
        print(f"  G{g+1:02d} (A={side_str}) {res:7s} [{tag}] {len(moves):3d}p | A:{w+0.5*d:.1f}-{l+0.5*d:.1f}", flush=True)

    ea.close()
    eb.close()
    score = w + 0.5 * d
    res_obj = {
        "label": label,
        "games": num_games,
        "w": w, "d": d, "l": l,
        "score_a": score,
        "score_b": num_games - score,
        "elo_diff": elo_diff(score, num_games),
        "avg_depth_a": round(da_sum / max(ca, 1), 1),
        "avg_nps_a": round(na_sum / max(ca, 1)),
        "avg_depth_b": round(db_sum / max(cb, 1), 1),
        "avg_nps_b": round(nb_sum / max(cb, 1)),
    }
    print(
        f"--> {label}: {score:.1f}-{num_games - score:.1f} (W:{w} D:{d} L:{l}, Elo {res_obj['elo_diff']}) "
        f"| A d{res_obj['avg_depth_a']} @ {res_obj['avg_nps_a']:,} NPS "
        f"| B d{res_obj['avg_depth_b']} @ {res_obj['avg_nps_b']:,} NPS",
        flush=True,
    )
    return res_obj


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "h2h"
    out_path = "matches/v5_benchmark.json"
    data = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            data = json.load(f)

    v5_spec = ([V5_BIN], {"Hash": 64, "OwnBook": "false", "UseNNUE": "true", "EvalFile": V5_NET}, "Kryvex5.0")
    v4_spec = ([V4_BIN], {"Hash": 64, "OwnBook": "false", "UseNNUE": "true", "EvalFile": V4_NET}, "Kryvex4.0")
    hce_spec = ([V5_BIN], {"Hash": 64, "OwnBook": "false", "UseNNUE": "false"}, "Kryvex5.0-HCE")

    if mode in ("h2h", "all"):
        data["v5_vs_v4"] = play_match("Kryvex 5.0 vs Kryvex 4.0", v5_spec, v4_spec, 12, 250, OPENINGS)
        data["v5_nnue_vs_hce"] = play_match("Kryvex 5.0 NNUE vs HCE", v5_spec, hce_spec, 12, 250, OPENINGS)

    if mode in ("ladder", "all"):
        ladder = data.get("sf19_ladder", {})
        for elo in [2600, 2800, 3000, 3200]:
            sf_spec = (
                SF_CMD,
                {"Hash": 64, "Threads": 1, "UCI_LimitStrength": "true", "UCI_Elo": elo},
                f"SF19-{elo}",
            )
            ladder[str(elo)] = play_match(f"Kryvex 5.0 vs SF19-{elo}", v5_spec, sf_spec, 4, 350, OPENINGS[:2])
        data["sf19_ladder"] = ladder

    if mode == "ladder_extra":
        ladder = data.get("sf19_ladder", {})
        for elo in [2800, 3000, 3200]:
            sf_spec = (
                SF_CMD,
                {"Hash": 64, "Threads": 1, "UCI_LimitStrength": "true", "UCI_Elo": elo},
                f"SF19-{elo}",
            )
            ladder[str(elo)] = play_match(f"Kryvex 5.0 vs SF19-{elo}", v5_spec, sf_spec, 6, 350, OPENINGS[:3])
        data["sf19_ladder"] = ladder

    os.makedirs("matches", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
