#!/usr/bin/env python3
"""Play 6 fresh, unedited games: Kryvex 8.1 RECKLESS (Aggression=25, Contempt=8, zero-sum king safety,
PV singular extensions, 5,218-pos Lichess CC0 + GM book) vs Full Uncapped Stockfish 19 (SFNNv16 NNUE)."""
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

GAMES_SPEC = [
    (1, True,  "Sicilian Dragon: Yugoslav",     ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6", "c1e3", "f8g7", "f2f3"]),
    (2, False, "King's Indian: Classical",      ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8"]),
    (3, True,  "Italian: Two Knights Attack",   ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5"]),
    (4, False, "Queen's Gambit Declined",       ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8"]),
    (5, True,  "Grunfeld: Exchange Attack",     ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3", "b2c3", "f8g7"]),
    (6, False, "Ruy Lopez: Marshall Style",     ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"]),
]

OUT_JSON = "matches/kryvex_v81_vs_sf19_6g.json"
OUT_PGN = "matches/kryvex_v81_vs_sf19_6g.pgn"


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
        self.send("position startpos moves " + " ".join(moves) if moves else "position startpos")
        self.send(f"go movetime {movetime_ms}")
        depth = nps = nodes = cp = 0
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
                if m: cp = int(m.group(1)); mate = None
                m = re.search(r"\bscore mate (-?\d+)", line)
                if m:
                    mate = int(m.group(1))
                    cp = 10000 if mate > 0 else -10000
            elif line.startswith("bestmove "):
                return line.split()[1], {
                    "depth": depth, "nps": nps, "nodes": nodes,
                    "cp_stm": cp, "mate_stm": mate, "book": is_book,
                }

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def white_eval_cp(turn_white: bool, cp_stm: int, mate_stm):
    if mate_stm is not None:
        m = mate_stm if turn_white else -mate_stm
        return (10000 - abs(m) * 10) if m > 0 else (-10000 + abs(m) * 10), m
    return (cp_stm if turn_white else -cp_stm), None


def main():
    kv = UciEngine(
        [KRYVEX_BIN],
        {"Hash": 64, "Threads": 1, "OwnBook": "true", "UseNNUE": "true", "EvalFile": KRYVEX_NET, "Aggression": 25, "Contempt": 8},
        "Kryvex 8.1 RECKLESS",
    )
    sf = UciEngine(SF_CMD, {"Hash": 64, "Threads": 1}, "Stockfish 19")

    games_out, pgn_games = [], []
    kv_w = kv_d = kv_l = 0

    for gnum, kv_white, opening, seed_uci in GAMES_SPEC:
        board = chess.Board()
        moves_uci, move_records = [], []
        kv.new_game(); sf.new_game()
        t0 = time.time()

        for u in seed_uci:
            mv = chess.Move.from_uci(u)
            if mv not in board.legal_moves:
                break
            san = board.san(mv)
            fen_before = board.fen()
            is_cap = board.is_capture(mv)
            board.push(mv)
            moves_uci.append(u)
            move_records.append({
                "ply": len(moves_uci),
                "mover": "Kryvex" if ((len(moves_uci) % 2 == 1) == kv_white) else "Stockfish",
                "uci": u, "san": san, "fen_before": fen_before, "fen_after": board.fen(),
                "depth": 0, "nps": 0, "nodes": 0, "eval_w": 20, "mate_w": None,
                "book": True, "seed": True,
                "capture": is_cap, "check": board.is_check(), "castle": ("O-O" in san), "mate": False,
            })

        kv_depths, kv_nps, sf_depths, sf_nps = [], [], [], []
        last_sf_eval, last_sf_mate = 20, None

        while not board.is_game_over(claim_draw=True) and len(moves_uci) < 220:
            turn_white = (board.turn == chess.WHITE)
            is_kv = (turn_white == kv_white)
            bm, info = (kv if is_kv else sf).go(moves_uci, MOVETIME_MS)
            ev_w, mt_w = white_eval_cp(turn_white, info["cp_stm"], info["mate_stm"])
            if not is_kv:
                last_sf_eval, last_sf_mate = ev_w, mt_w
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
            move_records.append({
                "ply": len(moves_uci),
                "mover": "Kryvex" if is_kv else "Stockfish",
                "uci": bm, "san": san, "fen_before": fen_before, "fen_after": board.fen(),
                "depth": info["depth"], "nps": info["nps"], "nodes": info["nodes"],
                "eval_w": last_sf_eval if is_kv else ev_w,
                "engine_eval_w": ev_w,
                "mate_w": last_sf_mate if is_kv else mt_w,
                "book": info["book"], "seed": False,
                "capture": is_cap, "check": board.is_check(), "castle": is_castle, "mate": board.is_checkmate(),
            })
        else:
            res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"

        if res == "1/2-1/2": kv_d += 1; tag = "DRAW"
        elif (res == "1-0" and kv_white) or (res == "0-1" and not kv_white): kv_w += 1; tag = "KRYVEX WIN"
        else: kv_l += 1; tag = "SF19 WIN"

        if board.is_checkmate(): term = "Checkmate"
        elif board.is_stalemate(): term = "Stalemate"
        elif board.is_insufficient_material(): term = "Insufficient material"
        elif board.can_claim_threefold_repetition(): term = "Threefold repetition"
        elif board.can_claim_fifty_moves(): term = "50-move rule"
        else: term = "Move limit"

        max_swing, swing_ply = 0, 0
        for i in range(1, len(move_records)):
            p0, p1 = move_records[i - 1]["eval_w"], move_records[i]["eval_w"]
            if abs(p0) < 3000 and abs(p1) < 3000 and not move_records[i]["seed"]:
                sw = abs(p1 - p0)
                if sw > max_swing:
                    max_swing, swing_ply = sw, move_records[i]["ply"]

        g_obj = {
            "game": gnum, "opening": opening,
            "kryvex_color": "White" if kv_white else "Black",
            "white": "Kryvex 8.1 RECKLESS" if kv_white else "Stockfish 19",
            "black": "Stockfish 19" if kv_white else "Kryvex 8.1 RECKLESS",
            "result": res, "outcome": tag, "termination": term,
            "plies": len(moves_uci), "moves_count": (len(moves_uci) + 1) // 2,
            "duration_s": round(time.time() - t0, 1),
            "kv_avg_depth": round(sum(kv_depths) / max(len(kv_depths), 1), 1),
            "kv_avg_nps": round(sum(kv_nps) / max(len(kv_nps), 1)),
            "sf_avg_depth": round(sum(sf_depths) / max(len(sf_depths), 1), 1),
            "sf_avg_nps": round(sum(sf_nps) / max(len(sf_nps), 1)),
            "balanced_plies": sum(1 for m in move_records if abs(m["eval_w"]) <= 120),
            "biggest_swing_cp": max_swing, "biggest_swing_ply": swing_ply,
            "moves": move_records,
        }
        games_out.append(g_obj)

        pg = chess.pgn.Game()
        pg.headers["Event"] = "Kryvex 8.1 RECKLESS vs Stockfish 19 (6-Game Showdown)"
        pg.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
        pg.headers["Round"] = str(gnum)
        pg.headers["White"] = g_obj["white"]
        pg.headers["Black"] = g_obj["black"]
        pg.headers["Opening"] = opening
        pg.headers["Result"] = res
        node = pg
        for m in move_records:
            node = node.add_variation(chess.Move.from_uci(m["uci"]))
        pgn_games.append(pg)

        print(
            f"G{gnum} | {g_obj['white']} vs {g_obj['black']} | {opening} | {res} ({term}, {g_obj['moves_count']}m) "
            f"| KV d{g_obj['kv_avg_depth']} @ {g_obj['kv_avg_nps']:,} | SF d{g_obj['sf_avg_depth']} @ {g_obj['sf_avg_nps']:,} "
            f"| bal={g_obj['balanced_plies']}/{len(moves_uci)} | sw={max_swing}cp@{swing_ply}",
            flush=True,
        )

    kv.close(); sf.close()
    os.makedirs("matches", exist_ok=True)
    summary = {
        "event": "Kryvex 8.1 RECKLESS vs Stockfish 19 (6-Game Vertical Showdown)",
        "movetime_ms": MOVETIME_MS,
        "date": datetime.date.today().isoformat(),
        "kryvex_engine": "Kryvex 8.1 RECKLESS (Aggression=25, Contempt=8, Zero-Sum King Safety, PawnHistory, CorrHist±160+Cont, Smooth50, NegSE, 512/512 BCE NNUE)",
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
