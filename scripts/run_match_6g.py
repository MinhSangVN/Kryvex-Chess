#!/usr/bin/env python3
"""Play a 6-game exhibition match: Kryvex 5.0 (5,218-pos Lichess CC0 + GM book)
vs Full Uncapped Stockfish 19 (SFNNv16 NNUE), recording full per-move eval,
depth, NPS, SAN, UCI, FEN, and classification for professional video rendering.
"""
import datetime
import json
import os
import re
import subprocess
import time
import chess
import chess.pgn

KRYVEX_BIN = "./target/release/kryvex"
KRYVEX_NET = "assets/kryvex.nnue"
SF_CMD = ["node", "/tmp/sf19-npm/node_modules/stockfish/bin/stockfish-19-single.js"]
MOVETIME_MS = 500

# 6 iconic, distinct GM opening starters (alternating colors)
GAMES_SPEC = [
    (1, True,  "Sicilian Defense: Najdorf",       ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    (2, False, "Ruy Lopez: Berlin Defense",       ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4"]),
    (3, True,  "Queen's Gambit Declined",         ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5"]),
    (4, False, "Nimzo-Indian Defense",            ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    (5, True,  "Grunfeld Defense: Exchange",      ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"]),
    (6, False, "Caro-Kann Defense: Classical",    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"]),
]

OUT_JSON = "matches/kryvex_v5_vs_sf19_6g.json"
OUT_PGN = "matches/kryvex_v5_vs_sf19_6g.pgn"


class UciEngine:
    def __init__(self, cmd, options, name):
        self.name = name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self.send("uci")
        self._wait("uciok")
        for k, v in options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self._wait("readyok")

    def send(self, c):
        self.proc.stdin.write(c + "\n")
        self.proc.stdin.flush()

    def _wait(self, token):
        while True:
            l = self.proc.stdout.readline()
            if not l:
                raise RuntimeError(f"{self.name} exited waiting for {token}")
            if token in l:
                return l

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
        nodes = 0
        cp = 0
        mate = None
        is_book = False
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} exited mid-search")
            if line.startswith("info "):
                if "book move" in line.lower():
                    is_book = True
                m = re.search(r"\bdepth (\d+)", line)
                if m: depth = int(m.group(1))
                m = re.search(r"\bnps (\d+)", line)
                if m: nps = int(m.group(1))
                m = re.search(r"\bnodes (\d+)", line)
                if m: nodes = int(m.group(1))
                m = re.search(r"\bscore cp (-?\d+)", line)
                if m:
                    cp = int(m.group(1))
                    mate = None
                m = re.search(r"\bscore mate (-?\d+)", line)
                if m:
                    mate = int(m.group(1))
                    cp = 10000 if mate > 0 else -10000
            elif line.startswith("bestmove "):
                bm = line.split()[1]
                return bm, {
                    "depth": depth, "nps": nps, "nodes": nodes,
                    "cp_stm": cp, "mate_stm": mate, "book": is_book,
                }

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def white_eval_cp(board_turn_white: bool, cp_stm: int, mate_stm):
    if mate_stm is not None:
        m = mate_stm if board_turn_white else -mate_stm
        return (10000 - abs(m) * 10) if m > 0 else (-10000 + abs(m) * 10), m
    return (cp_stm if board_turn_white else -cp_stm), None


def main():
    kv = UciEngine(
        [KRYVEX_BIN],
        {"Hash": 64, "Threads": 1, "OwnBook": "true", "UseNNUE": "true", "EvalFile": KRYVEX_NET},
        "Kryvex 5.0",
    )
    sf = UciEngine(
        SF_CMD,
        {"Hash": 64, "Threads": 1},
        "Stockfish 19",
    )

    games_out = []
    pgn_games = []
    kv_w = kv_d = kv_l = 0

    for gnum, kv_white, opening, seed_uci in GAMES_SPEC:
        board = chess.Board()
        moves_uci = []
        move_records = []
        kv.new_game()
        sf.new_game()
        t0 = time.time()

        # Record opening seed moves cleanly (theory)
        for u in seed_uci:
            mv = chess.Move.from_uci(u)
            if mv not in board.legal_moves:
                break
            san = board.san(mv)
            fen_before = board.fen()
            board.push(mv)
            moves_uci.append(u)
            move_records.append({
                "ply": len(moves_uci),
                "mover": "Kryvex" if ((len(moves_uci) % 2 == 1) == kv_white) else "Stockfish",
                "uci": u, "san": san, "fen_before": fen_before, "fen_after": board.fen(),
                "depth": 0, "nps": 0, "nodes": 0, "eval_w": 20, "mate_w": None,
                "book": True, "seed": True,
                "capture": board.is_zeroing(mv) and ("x" in san),
                "check": board.is_check(),
                "castle": ("O-O" in san),
                "mate": False,
            })

        kv_depths, kv_nps, sf_depths, sf_nps = [], [], [], []
        last_sf_eval = 20
        last_sf_mate = None
        ply_cap = 220

        while not board.is_game_over(claim_draw=True) and len(moves_uci) < ply_cap:
            turn_white = (board.turn == chess.WHITE)
            is_kv = (turn_white == kv_white)
            eng = kv if is_kv else sf
            bm, info = eng.go(moves_uci, MOVETIME_MS)
            ev_w, mt_w = white_eval_cp(turn_white, info["cp_stm"], info["mate_stm"])
            if not is_kv:
                last_sf_eval = ev_w
                last_sf_mate = mt_w
                if info["depth"]: sf_depths.append(info["depth"])
                if info["nps"]: sf_nps.append(info["nps"])
            else:
                if info["depth"] and not info["book"]: kv_depths.append(info["depth"])
                if info["nps"] and not info["book"]: kv_nps.append(info["nps"])

            mv = chess.Move.from_uci(bm)
            if mv not in board.legal_moves:
                res = "0-1" if turn_white else "1-0"
                break
            san = board.san(mv)
            fen_before = board.fen()
            is_cap = board.is_capture(mv)
            is_castle = board.is_castling(mv)
            board.push(mv)
            moves_uci.append(bm)
            # Use SF19's eval bar whenever SF moved, or keep Kryvex eval if book=False
            display_ev = last_sf_eval if is_kv else ev_w
            display_mt = last_sf_mate if is_kv else mt_w
            move_records.append({
                "ply": len(moves_uci),
                "mover": "Kryvex" if is_kv else "Stockfish",
                "uci": bm, "san": san, "fen_before": fen_before, "fen_after": board.fen(),
                "depth": info["depth"], "nps": info["nps"], "nodes": info["nodes"],
                "eval_w": ev_w if not is_kv else display_ev,
                "engine_eval_w": ev_w,
                "mate_w": display_mt,
                "book": info["book"], "seed": False,
                "capture": is_cap,
                "check": board.is_check(),
                "castle": is_castle,
                "mate": board.is_checkmate(),
            })
        else:
            res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"

        if res == "1/2-1/2":
            kv_d += 1; tag = "DRAW"
        elif (res == "1-0" and kv_white) or (res == "0-1" and not kv_white):
            kv_w += 1; tag = "KRYVEX WIN"
        else:
            kv_l += 1; tag = "SF19 WIN"

        # Termination reason
        if board.is_checkmate(): term = "Checkmate"
        elif board.is_stalemate(): term = "Stalemate"
        elif board.is_insufficient_material(): term = "Insufficient material"
        elif board.can_claim_threefold_repetition(): term = "Threefold repetition"
        elif board.can_claim_fifty_moves(): term = "50-move rule"
        else: term = "Move limit"

        # Find biggest eval swing for commentary highlights
        max_swing = 0
        swing_ply = 0
        for i in range(1, len(move_records)):
            p0 = move_records[i - 1]["eval_w"]
            p1 = move_records[i]["eval_w"]
            if abs(p0) < 3000 and abs(p1) < 3000:
                sw = abs(p1 - p0)
                if sw > max_swing and not move_records[i]["seed"]:
                    max_swing = sw
                    swing_ply = move_records[i]["ply"]

        g_obj = {
            "game": gnum,
            "opening": opening,
            "kryvex_color": "White" if kv_white else "Black",
            "white": "Kryvex 5.0" if kv_white else "Stockfish 19",
            "black": "Stockfish 19" if kv_white else "Kryvex 5.0",
            "result": res,
            "outcome": tag,
            "termination": term,
            "plies": len(moves_uci),
            "moves_count": (len(moves_uci) + 1) // 2,
            "duration_s": round(time.time() - t0, 1),
            "kv_avg_depth": round(sum(kv_depths) / max(len(kv_depths), 1), 1),
            "kv_avg_nps": round(sum(kv_nps) / max(len(kv_nps), 1)),
            "sf_avg_depth": round(sum(sf_depths) / max(len(sf_depths), 1), 1),
            "sf_avg_nps": round(sum(sf_nps) / max(len(sf_nps), 1)),
            "balanced_plies": sum(1 for m in move_records if abs(m["eval_w"]) <= 120),
            "biggest_swing_cp": max_swing,
            "biggest_swing_ply": swing_ply,
            "moves": move_records,
        }
        games_out.append(g_obj)

        pg = chess.pgn.Game()
        pg.headers["Event"] = "Kryvex 5.0 vs Stockfish 19 (6-Game Boss Showdown)"
        pg.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
        pg.headers["Round"] = str(gnum)
        pg.headers["White"] = g_obj["white"]
        pg.headers["Black"] = g_obj["black"]
        pg.headers["Opening"] = opening
        pg.headers["Result"] = res
        node = pg
        b_tmp = chess.Board()
        for m in move_records:
            mv = chess.Move.from_uci(m["uci"])
            node = node.add_variation(mv)
            b_tmp.push(mv)
        pgn_games.append(pg)

        print(
            f"G{gnum} | {g_obj['white']} vs {g_obj['black']} | {opening} | "
            f"{res} ({term}, {g_obj['moves_count']}m) | KV d{g_obj['kv_avg_depth']} @ {g_obj['kv_avg_nps']:,} | "
            f"SF d{g_obj['sf_avg_depth']} @ {g_obj['sf_avg_nps']:,} | balanced={g_obj['balanced_plies']}/{len(moves_uci)} | "
            f"swing={max_swing}cp @p{swing_ply}",
            flush=True,
        )

    kv.close()
    sf.close()

    os.makedirs("matches", exist_ok=True)
    summary = {
        "event": "Kryvex 5.0 vs Stockfish 19 (6-Game Boss Showdown)",
        "movetime_ms": MOVETIME_MS,
        "date": datetime.date.today().isoformat(),
        "kryvex_engine": "Kryvex 5.0 (AVX-512BW HL=512 8-bucket NNUE + 5,218-pos Lichess CC0 & GM Book)",
        "stockfish_engine": "Stockfish 19 (stockfish@19.0.2 WASM, full SFNNv16 NNUE)",
        "score": {"kryvex_w": kv_w, "draws": kv_d, "sf19_w": kv_l, "kryvex_pts": kv_w + 0.5 * kv_d, "sf19_pts": kv_l + 0.5 * kv_d},
        "games": games_out,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_PGN, "w") as f:
        for i, pg in enumerate(pgn_games):
            if i: f.write("\n\n")
            print(pg, file=f)
    print(f"\nDONE! Final: Kryvex {kv_w+0.5*kv_d:.1f} - {kv_l+0.5*kv_d:.1f} SF19 -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
