#!/usr/bin/env python3
"""
Professional 9:16 Vertical Broadcast Video Renderer (TikTok / Reels / Shorts)
Kryvex 7.0 AEGIS vs Stockfish 19 — 6-Game Showdown (with real board SFX!)

Voices: ZERO pitch shift, ZERO reverb mud — 100% pure user-selected voices
  - Kryvex 7.0 AEGIS: voice-08
  - Stockfish 19:    voice-09
  (Only clean broadcast loudness normalization -15 LUFS!)
"""
from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MATCH_JSON = ROOT / "matches" / "kryvex_v7_vs_sf19_6g.json"
LOGO_PATH = ROOT / "assets" / "kryvex-logo.png"
BOARD_PATH = Path("/tmp/chess-assets/boards/green.png")
PIECES_DIR = Path("/tmp/chess-assets/pieces/neo")
VO_DIR = Path("/tmp/vo_v7_clean")
OUT_MP4 = ROOT / "video" / "kryvex_v7_aegis_vs_stockfish19_9x16.mp4"
TEMP_WAV = Path("/tmp/kryvex_v7_aegis_9x16.wav")

OUT_MP4.parent.mkdir(parents=True, exist_ok=True)

W, H = 1080, 1920
FPS = 24
SR = 48000

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG_DARK = (10, 12, 20)
CARD_BG = (18, 22, 34, 236)
CARD_BORDER = (58, 68, 96, 205)
KV_MAIN = (168, 85, 247)     # electric violet
KV_ACC = (56, 189, 248)      # cyan
SF_MAIN = (239, 68, 68)      # crimson
SF_ACC = (251, 191, 36)      # gold
GOLD = (250, 204, 21)
TEXT_HI = (246, 248, 255)
TEXT_MID = (184, 196, 220)
TEXT_LO = (122, 134, 160)

# 9:16 Vertical Geometry (1080 x 1920)
BOARD_SIZE = 944             # 118 px / square!
SQ = BOARD_SIZE // 8
BOARD_X = 44
BOARD_Y = 398
EVAL_X = BOARD_X + BOARD_SIZE + 16
EVAL_W = 32

DIALOGUE_META = {
    "01_intro_kv": ("Kryvex", "I am Kryvex 7.0 AEGIS. Zero-sum king safety, PV singular extensions, and pure Rust speed. Six unedited games vs full Stockfish 19."),
    "02_intro_sf": ("Stockfish", "You drew me once before, Kryvex. Now you say you closed every gap. Show me over six full games."),
    "03_g1_open_kv": ("Kryvex", "Game 1 — Sicilian Dragon, Yugoslav Attack. Sharpest battleground in chess. I'm coming straight for your king."),
    "04_g1_end_sf": ("Stockfish", "You stayed sharp for forty-one plies, then the dragon cracked on move forty-four. One zero Stockfish."),
    "05_g2_end_sf": ("Stockfish", "Game 2, King's Indian. Solid defense early, but my central pressure broke through in fifty-three moves. Two zero."),
    "06_g3_kv": ("Kryvex", "Game 3 — Italian Two Knights. Seventy-nine moves. Zero blunder swings past 120 centipawns! Try harder next time."),
    "07_g4_kv": ("Kryvex", "Game 4 — Queen's Gambit Declined. Seventy-one moves of iron defense, zero collapse! Fifty-two plies balanced vs full SF19."),
    "08_g5_draw_kv": ("Kryvex", "Game 5 — Grunfeld Exchange. DRAW! 58 of 70 plies equal! Threefold repetition in 35 moves! I drew full Stockfish 19 AGAIN!"),
    "09_g5_draw_sf": ("Stockfish", "Two straight Grunfeld draws against full strength. Your AEGIS patch is real, Kryvex. Zero openings left to exploit."),
    "10_outro_kv": ("Kryvex", "Final game went 68 moves, closing at 0.5–5.5. Download Kryvex 7.0 AEGIS free on GitHub Releases now. Thanks for watching!"),
}

def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def eval_to_white_ratio(cp: int, mate: Optional[int]) -> float:
    if mate is not None:
        return 0.98 if mate > 0 else 0.02
    x = max(-900, min(900, cp))
    return 1.0 / (1.0 + math.exp(-x / 230.0))


def format_eval(cp: int, mate: Optional[int]) -> str:
    if mate is not None:
        return f"{'+' if mate > 0 else '-'}M{abs(mate)}"
    v = cp / 100.0
    if abs(v) < 0.05:
        return "0.00"
    return f"{v:+.2f}"


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def load_audio_pcm(ff: str, path: Path) -> Tuple[np.ndarray, np.ndarray]:
    cmd = [ff, "-loglevel", "error", "-i", str(path), "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SR), "-ac", "2", "-"]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    arr = arr.reshape(-1, 2)
    hop = SR // FPS
    n_frames = max(1, (len(arr) + hop - 1) // hop)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = arr[i * hop : (i + 1) * hop]
        if len(seg):
            rms[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.max(rms)) if np.max(rms) > 1e-4 else 1.0
    return arr, np.clip(rms / peak, 0.0, 1.0)


def synth_sfx(kind: str) -> np.ndarray:
    if kind == "move":
        dur = 0.085
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        sig = 0.55 * np.sin(2 * np.pi * 240 * t * np.exp(-t * 8)) + 0.25 * np.sin(2 * np.pi * 520 * t)
        rng = np.random.default_rng(7)
        mono = (sig * np.exp(-t * 58.0) + rng.normal(0, 0.14, len(t)) * np.exp(-t * 95.0)) * 0.40
    elif kind == "capture":
        dur = 0.14
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        sig = 0.65 * np.sin(2 * np.pi * 170 * t * np.exp(-t * 6)) + 0.35 * np.sin(2 * np.pi * 430 * t)
        rng = np.random.default_rng(13)
        mono = (sig * np.exp(-t * 36.0) + rng.normal(0, 0.30, len(t)) * np.exp(-t * 65.0)) * 0.52
    elif kind == "check":
        dur = 0.26
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        mono = (0.5 * np.sin(2 * np.pi * 660 * t) + 0.3 * np.sin(2 * np.pi * 990 * t)) * np.exp(-t * 14.0) * 0.28
    elif kind == "draw_fanfare":
        dur = 1.4
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        chord = (
            np.sin(2 * np.pi * 261.6 * t) + 0.7 * np.sin(2 * np.pi * 329.6 * t)
            + 0.7 * np.sin(2 * np.pi * 392.0 * t) + 0.45 * np.sin(2 * np.pi * 523.2 * t)
        ) * np.exp(-t * 2.0) * 0.22
        mono = chord * 0.85
    elif kind == "mate":
        dur = 1.25
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        boom = np.sin(2 * np.pi * (88 * np.exp(-t * 2.2) + 34) * t) * np.exp(-t * 2.6)
        chord = (np.sin(2 * np.pi * 146.8 * t) + 0.6 * np.sin(2 * np.pi * 220 * t)) * np.exp(-t * 2.1) * 0.24
        mono = (boom * 0.55 + chord) * 0.68
    elif kind == "boom":
        dur = 0.85
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        mono = np.sin(2 * np.pi * (78 * np.exp(-t * 3.0) + 32) * t) * np.exp(-t * 3.4) * 0.42
    else:
        mono = np.zeros(1, dtype=np.float32)
    return np.stack([mono, mono], axis=1).astype(np.float32)


def build_background_bed(total_samples: int) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / SR
    drone = 0.32 * np.sin(2 * np.pi * 36.71 * t) + 0.20 * np.sin(2 * np.pi * 55.0 * t) + 0.12 * np.sin(2 * np.pi * 73.42 * t)
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * t)
    pulse = np.maximum(0.0, np.sin(2 * np.pi * (110.0 / 60.0) * t)) ** 6
    bass = np.sin(2 * np.pi * 55.0 * t) * pulse * 0.12
    mono = (drone * lfo * 0.12 + bass) * 0.30
    return np.stack([mono, mono], axis=1).astype(np.float32)


def make_sf_avatar(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (10, 8, 12, 255))
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = size / 2.0, size / 2.0
    s = size / 200.0
    for r in range(int(size // 2), 0, -2):
        ratio = r / (size / 2)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(
            int(135 * (1 - ratio) ** 1.6 + 10),
            int(20 * (1 - ratio) ** 2.0 + 8),
            int(26 * (1 - ratio) ** 1.8 + 12), 255,
        ))
    for rad, alpha in [(86 * s, 95), (74 * s, 55)]:
        d.arc((cx - rad, cy - rad, cx + rad, cy + rad), 205, 335, fill=(251, 191, 36, alpha), width=max(1, int(2 * s)))
        d.arc((cx - rad, cy - rad, cx + rad, cy + rad), 25, 155, fill=(239, 68, 68, alpha), width=max(1, int(2 * s)))
    shield = [
        (cx, cy - 68 * s), (cx + 50 * s, cy - 42 * s), (cx + 58 * s, cy + 8 * s),
        (cx + 28 * s, cy + 54 * s), (cx, cy + 72 * s), (cx - 28 * s, cy + 54 * s),
        (cx - 58 * s, cy + 8 * s), (cx - 50 * s, cy - 42 * s),
    ]
    d.polygon(shield, fill=(26, 22, 28, 255), outline=(251, 191, 36, 235))
    d.polygon([(cx, cy - 58 * s), (cx - 42 * s, cy - 35 * s), (cx - 48 * s, cy + 6 * s), (cx - 22 * s, cy + 46 * s), (cx, cy + 60 * s)], fill=(38, 18, 24, 255))
    d.polygon([(cx, cy - 58 * s), (cx + 42 * s, cy - 35 * s), (cx + 48 * s, cy + 6 * s), (cx + 22 * s, cy + 46 * s), (cx, cy + 60 * s)], fill=(78, 22, 28, 255))
    d.polygon([(cx, cy - 52 * s), (cx + 16 * s, cy - 16 * s), (cx + 38 * s, cy - 30 * s), (cx + 30 * s, cy + 4 * s), (cx - 30 * s, cy + 4 * s), (cx - 38 * s, cy - 30 * s), (cx - 16 * s, cy - 16 * s)], fill=(195, 34, 42, 255), outline=(251, 191, 36, 245))
    d.line((cx, cy - 50 * s, cx, cy + 40 * s), fill=(251, 191, 36, 200), width=max(1, int(2 * s)))
    d.polygon([(cx - 32 * s, cy + 8 * s), (cx - 8 * s, cy + 16 * s), (cx - 12 * s, cy + 23 * s), (cx - 29 * s, cy + 16 * s)], fill=(255, 228, 130, 255))
    d.polygon([(cx + 32 * s, cy + 8 * s), (cx + 8 * s, cy + 16 * s), (cx + 12 * s, cy + 23 * s), (cx + 29 * s, cy + 16 * s)], fill=(255, 228, 130, 255))
    d.polygon([(cx - 24 * s, cy + 32 * s), (cx, cy + 44 * s), (cx + 24 * s, cy + 32 * s), (cx + 18 * s, cy + 28 * s), (cx, cy + 36 * s), (cx - 18 * s, cy + 28 * s)], fill=(251, 191, 36, 245))
    d.ellipse((3, 3, size - 4, size - 4), outline=(239, 68, 68, 220), width=max(2, int(4 * s)))
    return img


def make_circle_avatar(img: Image.Image, size: int) -> Image.Image:
    im = img.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    return out


class VerticalRenderer:
    def __init__(self, match_data: dict):
        self.match = match_data
        self.board_img = Image.open(BOARD_PATH).convert("RGBA").resize((BOARD_SIZE, BOARD_SIZE), Image.Resampling.LANCZOS)
        map_p = {"P": "wp", "N": "wn", "B": "wb", "R": "wr", "Q": "wq", "K": "wk",
                 "p": "bp", "n": "bn", "b": "bb", "r": "br", "q": "bq", "k": "bk"}
        self.pieces = {s: Image.open(PIECES_DIR / f"{f}.png").convert("RGBA").resize((SQ, SQ), Image.Resampling.LANCZOS) for s, f in map_p.items()}
        self.kv_av = make_circle_avatar(Image.open(LOGO_PATH), 108)
        self.sf_av = make_circle_avatar(make_sf_avatar(220), 108)
        self.kv_av_lg = make_circle_avatar(Image.open(LOGO_PATH), 250)
        self.sf_av_lg = make_circle_avatar(make_sf_avatar(320), 250)

        self.f_hero = load_font(FONT_BOLD, 56)
        self.f_title = load_font(FONT_BOLD, 42)
        self.f_sub = load_font(FONT_BOLD, 28)
        self.f_h1 = load_font(FONT_BOLD, 26)
        self.f_h2 = load_font(FONT_BOLD, 22)
        self.f_body = load_font(FONT_REG, 22)
        self.f_body_b = load_font(FONT_BOLD, 24)
        self.f_sm = load_font(FONT_REG, 19)
        self.f_sm_b = load_font(FONT_BOLD, 19)
        self.f_mono = load_font(FONT_MONO, 22)
        self.f_mono_lg = load_font(FONT_MONO, 34)
        self.f_coord = load_font(FONT_BOLD, 15)

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        g1 = np.exp(-((np.sqrt((xx - 180) ** 2 + (yy - 360) ** 2)) / 650.0) ** 2)
        g2 = np.exp(-((np.sqrt((xx - 920) ** 2 + (yy - 1650) ** 2)) / 620.0) ** 2)
        arr = np.stack([
            np.clip(BG_DARK[0] + g1 * 34 + g2 * 56, 0, 255),
            np.clip(BG_DARK[1] + g1 * 18 + g2 * 12, 0, 255),
            np.clip(BG_DARK[2] + g1 * 62 + g2 * 22, 0, 255),
        ], axis=-1).astype(np.uint8)
        bg = Image.fromarray(arr, "RGB").convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for gx in range(0, W, 90):
            d.line((gx, 0, gx, H), fill=(255, 255, 255, 7), width=1)
        for gy in range(0, H, 90):
            d.line((0, gy, W, gy), fill=(255, 255, 255, 7), width=1)
        self.bg = Image.alpha_composite(bg, ov)

    def _sq_xy(self, sq: int, flip: bool) -> Tuple[int, int]:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col, row = (7 - f, r) if flip else (f, 7 - r)
        return BOARD_X + col * SQ, BOARD_Y + row * SQ

    def draw_eq_bars(self, d: ImageDraw.ImageDraw, x: int, y: int, level: float, color: Tuple[int, int, int], active: bool):
        weights = [0.55, 0.9, 0.72, 1.0, 0.85, 0.65, 0.45]
        for i, w in enumerate(weights):
            h = 6 + int((level * 30 * w) if active else 3)
            bx = x + i * 9
            d.rounded_rectangle((bx, y + 36 - h, bx + 6, y + 36), radius=3, fill=(*color, 245 if active else 85))

    def draw_board(self, frame: Image.Image, mv: dict, anim_t: float, flip: bool):
        d = ImageDraw.Draw(frame, "RGBA")
        d.rounded_rectangle((BOARD_X - 10, BOARD_Y - 10, BOARD_X + BOARD_SIZE + 10, BOARD_Y + BOARD_SIZE + 10), radius=16, fill=(0, 0, 0, 150), outline=(78, 92, 124, 210), width=3)
        frame.alpha_composite(self.board_img, (BOARD_X, BOARD_Y))

        uci = mv.get("uci")
        from_sq = to_sq = None
        if uci and len(uci) >= 4:
            cmv = chess.Move.from_uci(uci)
            from_sq, to_sq = cmv.from_square, cmv.to_square
            for s, a in ((from_sq, 105), (to_sq, 145)):
                x, y = self._sq_xy(s, flip)
                d.rectangle((x, y, x + SQ, y + SQ), fill=(250, 204, 21, a))

        b_after = chess.Board(mv["fen_after"])
        if mv.get("check") or mv.get("mate"):
            ksq = b_after.king(b_after.turn)
            if ksq is not None:
                x, y = self._sq_xy(ksq, flip)
                d.rectangle((x, y, x + SQ, y + SQ), fill=(239, 68, 68, 205 if mv.get("mate") else 160))

        files = "hgfedcba" if flip else "abcdefgh"
        ranks = "12345678" if flip else "87654321"
        for i in range(8):
            d.text((BOARD_X + i * SQ + SQ - 16, BOARD_Y + BOARD_SIZE - 22), files[i], font=self.f_coord, fill=(235, 240, 224, 215) if i % 2 == 0 else (85, 115, 70, 225))
            d.text((BOARD_X + 6, BOARD_Y + i * SQ + 5), ranks[i], font=self.f_coord, fill=(85, 115, 70, 225) if i % 2 == 0 else (235, 240, 224, 215))

        if uci and anim_t < 1.0 and from_sq is not None and to_sq is not None:
            b0 = chess.Board(mv["fen_before"])
            t = ease_out_cubic(anim_t)
            moving_sym = None
            for sq in chess.SQUARES:
                p = b0.piece_at(sq)
                if not p: continue
                if sq == from_sq:
                    moving_sym = p.symbol(); continue
                if sq == to_sq and t > 0.72:
                    continue
                x, y = self._sq_xy(sq, flip)
                frame.alpha_composite(self.pieces[p.symbol()], (x, y))
            if moving_sym:
                x0, y0 = self._sq_xy(from_sq, flip)
                x1, y1 = self._sq_xy(to_sq, flip)
                frame.alpha_composite(self.pieces[moving_sym], (int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)))
        else:
            for sq in chess.SQUARES:
                p = b_after.piece_at(sq)
                if p:
                    x, y = self._sq_xy(sq, flip)
                    frame.alpha_composite(self.pieces[p.symbol()], (x, y))

    def draw_eval_bar(self, frame: Image.Image, ratio: float, cp: int, mate: Optional[int], flip: bool):
        d = ImageDraw.Draw(frame, "RGBA")
        y0, y1 = BOARD_Y, BOARD_Y + BOARD_SIZE
        d.rounded_rectangle((EVAL_X - 2, y0 - 2, EVAL_X + EVAL_W + 2, y1 + 2), radius=8, fill=(24, 28, 40, 255), outline=(78, 92, 124, 210), width=2)
        wh = int(round(BOARD_SIZE * max(0.02, min(0.98, ratio))))
        if not flip:
            d.rectangle((EVAL_X, y0, EVAL_X + EVAL_W, y1 - wh), fill=(26, 28, 36, 255))
            d.rectangle((EVAL_X, y1 - wh, EVAL_X + EVAL_W, y1), fill=(238, 242, 248, 255))
        else:
            d.rectangle((EVAL_X, y0, EVAL_X + EVAL_W, y0 + wh), fill=(238, 242, 248, 255))
            d.rectangle((EVAL_X, y0 + wh, EVAL_X + EVAL_W, y1), fill=(26, 28, 36, 255))
        d.line((EVAL_X, y0 + BOARD_SIZE // 2, EVAL_X + EVAL_W, y0 + BOARD_SIZE // 2), fill=(168, 85, 247, 190), width=3)
        lbl = format_eval(cp, mate)
        tw = d.textlength(lbl, font=self.f_coord)
        d.text((EVAL_X + EVAL_W / 2 - tw / 2, y0 - 26), lbl, font=self.f_coord, fill=TEXT_HI)

    def draw_move_frame(self, g: dict, g_idx: int, mv: dict, kv_sc: float, sf_sc: float,
                        anim_t: float, ratio: float, hist: List[float],
                        speaker: Optional[str], sub: Optional[str], rms: float, banner: Optional[str] = None) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        flip = (g["kryvex_color"] == "Black")

        # 1. Top match header bar (y=36..118)
        d.rounded_rectangle((36, 36, W - 36, 118), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=2)
        d.text((62, 52), f"GAME {g['game']}/6  •  {g['opening'][:28]}", font=self.f_h2, fill=TEXT_HI)
        sc_txt = f"{kv_sc:.1f} – {sf_sc:.1f}"
        d.text((W - 62 - d.textlength(sc_txt, font=self.f_mono), 54), sc_txt, font=self.f_mono, fill=GOLD)
        # Round pills (gold for Game 5 historic draw!)
        for i in range(6):
            rx = 62 + i * 44
            col = (50, 58, 76, 220)
            if i < g_idx:
                col = GOLD if self.match["games"][i]["result"] == "1/2-1/2" else SF_MAIN
            elif i == g_idx:
                col = KV_ACC
            d.rounded_rectangle((rx, 92, rx + 34, 102), radius=4, fill=col)

        # 2. Dual Fighter Cards (y=138..360)
        cw = (W - 36 * 2 - 20) // 2
        cy, ch = 138, 224
        for idx, (name, tag, sub_t, col, acc, av, is_white, is_kv) in enumerate([
            ("KRYVEX 7.0 AEGIS", "PURE RUST • HL=512", "Aggression=25 • 5.2K Book", KV_MAIN, KV_ACC, self.kv_av, g["kryvex_color"] == "White", True),
            ("STOCKFISH 19", "SFNNv16 • FULL", "WASM • 64MB Hash", SF_MAIN, SF_ACC, self.sf_av, g["kryvex_color"] == "Black", False),
        ]):
            cx = 36 + idx * (cw + 20)
            spk = (speaker == ("Kryvex" if is_kv else "Stockfish"))
            if spk:
                d.rounded_rectangle((cx - 5, cy - 5, cx + cw + 5, cy + ch + 5), radius=20, fill=(*col, 52))
            d.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=16, fill=CARD_BG, outline=(*col, 255) if spk else CARD_BORDER, width=4 if spk else 2)
            # Side color bar
            d.rounded_rectangle((cx + 12, cy + 16, cx + 22, cy + ch - 16), radius=5, fill=(242, 246, 252) if is_white else (36, 40, 52), outline=(140, 152, 174), width=1)
            frame.alpha_composite(av, (cx + 34, cy + 22))
            d.text((cx + 154, cy + 26), name, font=self.f_h2, fill=acc if spk else TEXT_HI)
            d.text((cx + 154, cy + 56), tag, font=self.f_sm_b, fill=col)
            d.text((cx + 154, cy + 84), sub_t, font=self.f_coord, fill=TEXT_LO)
            dep = g["kv_avg_depth"] if is_kv else g["sf_avg_depth"]
            nps = g["kv_avg_nps"] if is_kv else g["sf_avg_nps"]
            if mv.get("mover") == ("Kryvex" if is_kv else "Stockfish") and mv.get("depth", 0) > 0:
                dep, nps = mv["depth"], mv["nps"]
            nps_s = f"{nps / 1e6:.2f}M" if nps >= 1e6 else f"{nps // 1000}k"
            d.text((cx + 34, cy + 148), f"DEPTH  {dep}", font=self.f_mono, fill=TEXT_HI)
            d.text((cx + 34, cy + 180), f"{nps_s} NPS  •  {'WHITE' if is_white else 'BLACK'}", font=self.f_sm, fill=TEXT_MID)
            self.draw_eq_bars(d, cx + cw - 82, cy + 148, rms, acc, spk)

        # 3. Board + Eval bar (y=398..1342)
        self.draw_board(frame, mv, anim_t, flip)
        self.draw_eval_bar(frame, ratio, mv["eval_w"], mv.get("mate_w"), flip)

        # Optional Historic Draw / Checkmate Banner sleekly positioned so endgame pieces stay visible
        if banner:
            bw = 560
            bx0, by0 = BOARD_X + BOARD_SIZE // 2 - bw // 2, BOARD_Y + 24
            bcol = GOLD if "DRAW" in banner else SF_MAIN
            d.rounded_rectangle((bx0, by0, bx0 + bw, by0 + 96), radius=18, fill=(10, 12, 20, 224), outline=bcol, width=4)
            d.text((bx0 + bw // 2 - d.textlength(banner, font=self.f_title) // 2, by0 + 24), banner, font=self.f_title, fill=bcol)

        # 4. Move Ribbon (y=1370..1466)
        d.rounded_rectangle((36, 1370, W - 36, 1466), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=2)
        m_num = (mv["ply"] + 1) // 2
        dot = "." if mv["ply"] % 2 == 1 else "..."
        d.text((62, 1396), f"{m_num}{dot} {mv['san']}", font=self.f_mono_lg, fill=TEXT_HI)
        badge, bcol = None, (60, 74, 100)
        if mv.get("mate"): badge, bcol = "CHECKMATE", (220, 38, 38)
        elif g["result"] == "1/2-1/2" and mv["ply"] == g["plies"]: badge, bcol = "2ND DRAW vs SF19!", (202, 138, 4)
        elif mv.get("check"): badge, bcol = "CHECK!", (234, 88, 12)
        elif mv.get("book"): badge, bcol = "BOOK THEORY", (56, 130, 200)
        elif mv.get("castle"): badge, bcol = "CASTLING", (124, 58, 237)
        elif mv.get("capture"): badge, bcol = "CAPTURE", (180, 120, 20)
        if badge:
            bw = int(d.textlength(badge, font=self.f_sm_b)) + 30
            d.rounded_rectangle((W - 62 - bw, 1396, W - 62, 1440), radius=10, fill=bcol)
            d.text((W - 62 - bw + 15, 1406), badge, font=self.f_sm_b, fill=(255, 255, 255))
        d.text((310, 1407), f"{mv['mover']}  •  Ply {mv['ply']}/{g['plies']}", font=self.f_h2, fill=TEXT_MID)

        # 5. Live Boss Dialogue Subtitles Card (y=1486..1696)
        sy, sh = 1486, 210
        if speaker and sub:
            sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
            sa = KV_ACC if speaker == "Kryvex" else SF_ACC
            d.rounded_rectangle((36, sy, W - 36, sy + sh), radius=18, fill=(14, 16, 26, 248), outline=(*sc, 240), width=3)
            d.rounded_rectangle((62, sy + 18, 224, sy + 52), radius=8, fill=(*sc, 235))
            d.text((80, sy + 23), speaker.upper(), font=self.f_sm_b, fill=(255, 255, 255))
            lines = wrap_text(d, f"“{sub}”", self.f_body_b, W - 130)
            for li, ln in enumerate(lines[:3]):
                d.text((64, sy + 70 + li * 36), ln, font=self.f_body_b, fill=TEXT_HI if speaker == "Kryvex" else (255, 245, 224))
            bar_w = int((W - 130) * min(1.0, 0.25 + rms * 0.75))
            d.rounded_rectangle((64, sy + sh - 18, 64 + bar_w, sy + sh - 10), radius=4, fill=sa)
        else:
            d.rounded_rectangle((36, sy, W - 36, sy + sh), radius=18, fill=(16, 20, 32, 200), outline=CARD_BORDER, width=2)
            d.text((64, sy + 24), "EVALUATION TIMELINE  (White ↑  /  Black ↓)", font=self.f_sm_b, fill=TEXT_LO)
            gx0, gx1, gy0, gy1 = 64, W - 64, sy + 64, sy + sh - 24
            mid_y = (gy0 + gy1) // 2
            d.rectangle((gx0, gy0, gx1, gy1), fill=(10, 12, 20, 230))
            d.line((gx0, mid_y, gx1, mid_y), fill=(100, 116, 139, 140), width=2)
            if len(hist) >= 2:
                span = max(len(hist) - 1, 20)
                pts = [(gx0 + int((i / span) * (gx1 - gx0)), gy1 - int(r * (gy1 - gy0))) for i, r in enumerate(hist)]
                d.polygon([(gx0, mid_y)] + pts + [(pts[-1][0], mid_y)], fill=(168, 85, 247, 65))
                d.line(pts, fill=KV_ACC, width=4)
                lx, ly = pts[-1]
                d.ellipse((lx - 7, ly - 7, lx + 7, ly + 7), fill=GOLD, outline=(255, 255, 255), width=2)

        # 6. Footer (y=1720..1872) — mini sparkline when dialogue shows, otherwise branding
        d.rounded_rectangle((36, 1720, W - 36, 1872), radius=16, fill=CARD_BG, outline=CARD_BORDER, width=2)
        if speaker and sub and len(hist) >= 2:
            gx0, gx1, gy0, gy1 = 64, W - 64, 1756, 1844
            mid_y = (gy0 + gy1) // 2
            d.text((64, 1730), "LIVE EVAL GRAPH", font=self.f_coord, fill=TEXT_LO)
            d.rectangle((gx0, gy0, gx1, gy1), fill=(10, 12, 20, 225))
            d.line((gx0, mid_y, gx1, mid_y), fill=(100, 116, 139, 120), width=1)
            span = max(len(hist) - 1, 20)
            pts = [(gx0 + int((i / span) * (gx1 - gx0)), gy1 - int(r * (gy1 - gy0))) for i, r in enumerate(hist)]
            d.polygon([(gx0, mid_y)] + pts + [(pts[-1][0], mid_y)], fill=(168, 85, 247, 60))
            d.line(pts, fill=KV_ACC, width=3)
        else:
            d.text((W // 2 - d.textlength("KRYVEX 7.0 AEGIS  •  5,218-POS LICHESS CC0 BOOK", font=self.f_h2) // 2, 1754), "KRYVEX 7.0 AEGIS  •  5,218-POS LICHESS CC0 BOOK", font=self.f_h2, fill=KV_ACC)
            d.text((W // 2 - d.textlength("6 Unedited Games vs Full Stockfish 19 (500ms/move)", font=self.f_body) // 2, 1802), "6 Unedited Games vs Full Stockfish 19 (500ms/move)", font=self.f_body, fill=TEXT_MID)
        return frame

    def draw_intro(self, speaker: str, sub: str, rms: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        d.text((W // 2 - d.textlength("FINAL BOSS SHOWDOWN", font=self.f_sub) // 2, 130), "FINAL BOSS SHOWDOWN", font=self.f_sub, fill=GOLD)
        d.text((W // 2 - d.textlength("KRYVEX 7.0 AEGIS", font=self.f_hero) // 2, 190), "KRYVEX 7.0 AEGIS", font=self.f_hero, fill=KV_ACC)
        d.text((W // 2 - d.textlength("VS", font=self.f_title) // 2, 270), "VS", font=self.f_title, fill=GOLD)
        d.text((W // 2 - d.textlength("STOCKFISH 19", font=self.f_hero) // 2, 336), "STOCKFISH 19", font=self.f_hero, fill=SF_MAIN)
        d.text((W // 2 - d.textlength("6 UNEDITED GAMES  •  500ms/MOVE", font=self.f_h2) // 2, 424), "6 UNEDITED GAMES  •  500ms/MOVE", font=self.f_h2, fill=TEXT_MID)

        for cx, cy, av, name, spec, col, acc, spk in [
            (175, 530, self.kv_av_lg, "KRYVEX 7.0 AEGIS", "Pure Rust • 512 NNUE", KV_MAIN, KV_ACC, speaker == "Kryvex"),
            (W - 175 - 250, 530, self.sf_av_lg, "STOCKFISH 19", "SFNNv16 • Full Strength", SF_MAIN, SF_ACC, speaker == "Stockfish"),
        ]:
            if spk:
                d.ellipse((cx - 14, cy - 14, cx + 264, cy + 264), fill=(*col, 72))
            d.ellipse((cx - 5, cy - 5, cx + 255, cy + 255), outline=acc if spk else col, width=6 if spk else 3)
            frame.alpha_composite(av, (cx, cy))
            d.text((cx + 125 - d.textlength(name, font=self.f_h2) // 2, cy + 276), name, font=self.f_h2, fill=TEXT_HI)
            d.text((cx + 125 - d.textlength(spec, font=self.f_sm) // 2, cy + 312), spec, font=self.f_sm, fill=acc)
            if spk:
                self.draw_eq_bars(d, cx + 92, cy + 346, rms, acc, True)

        sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
        d.rounded_rectangle((60, 1020, W - 60, 1340), radius=24, fill=(14, 16, 26, 246), outline=(*sc, 240), width=4)
        d.rounded_rectangle((96, 1052, 280, 1094), radius=10, fill=(*sc, 235))
        d.text((118, 1060), speaker.upper(), font=self.f_h2, fill=(255, 255, 255))
        for li, ln in enumerate(wrap_text(d, f"“{sub}”", self.f_sub, W - 190)[:5]):
            d.text((96, 1126 + li * 42), ln, font=self.f_sub, fill=TEXT_HI)
        return frame

    def draw_game_card(self, g: dict, kv_sc: float, sf_sc: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        tag = f"GAME {g['game']} OF 6"
        d.text((W // 2 - d.textlength(tag, font=self.f_title) // 2, 620), tag, font=self.f_title, fill=KV_ACC)
        for li, ln in enumerate(wrap_text(d, g["opening"], self.f_hero, W - 120)[:2]):
            d.text((W // 2 - d.textlength(ln, font=self.f_hero) // 2, 710 + li * 74), ln, font=self.f_hero, fill=TEXT_HI)
        matchup = f"W: {g['white']}   •   B: {g['black']}"
        d.text((W // 2 - d.textlength(matchup, font=self.f_h1) // 2, 900), matchup, font=self.f_h1, fill=TEXT_MID)
        sc = f"KRYVEX {kv_sc:.1f}  —  {sf_sc:.1f} STOCKFISH 19"
        d.rounded_rectangle((110, 1010, W - 110, 1110), radius=18, fill=CARD_BG, outline=GOLD, width=3)
        d.text((W // 2 - d.textlength(sc, font=self.f_title) // 2, 1034), sc, font=self.f_title, fill=GOLD)
        return frame

    def draw_outro(self, speaker: str, sub: str, rms: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        d.text((W // 2 - d.textlength("FINAL RESULT • 6-GAME MATCH", font=self.f_sub) // 2, 130), "FINAL RESULT • 6-GAME MATCH", font=self.f_sub, fill=GOLD)
        sc_big = f"{self.match['score']['kryvex_pts']:.1f}  —  {self.match['score']['sf19_pts']:.1f}"
        d.text((W // 2 - d.textlength("KRYVEX 7.0 AEGIS  vs  SF19", font=self.f_title) // 2, 186), "KRYVEX 7.0 AEGIS  vs  SF19", font=self.f_title, fill=TEXT_HI)
        d.text((W // 2 - d.textlength(sc_big, font=self.f_hero) // 2, 248), sc_big, font=self.f_hero, fill=GOLD)
        d.text((W // 2 - d.textlength("2ND STRAIGHT DRAW vs FULL SF19!", font=self.f_h1) // 2, 336), "2ND STRAIGHT DRAW vs FULL SF19!", font=self.f_h1, fill=KV_ACC)

        # Recap cards
        ty = 410
        d.rounded_rectangle((46, ty, W - 46, ty + 730), radius=20, fill=CARD_BG, outline=CARD_BORDER, width=2)
        for i, g in enumerate(self.match["games"]):
            ry = ty + 28 + i * 114
            is_draw = (g["result"] == "1/2-1/2")
            d.rounded_rectangle((70, ry, W - 70, ry + 96), radius=14, fill=(44, 38, 16, 220) if is_draw else (24, 28, 42, 220), outline=GOLD if is_draw else (60, 70, 96), width=3 if is_draw else 1)
            d.text((94, ry + 16), f"G{g['game']}  {g['opening']}", font=self.f_h2, fill=GOLD if is_draw else TEXT_HI)
            nps_s = f"{g['kv_avg_nps']/1e6:.2f}M"
            d.text((94, ry + 54), f"{g['moves_count']}m  •  bal {g['balanced_plies']}/{g['plies']}  •  KV d{g['kv_avg_depth']} @ {nps_s}", font=self.f_sm, fill=TEXT_MID)
            res_lbl = "½–½" if is_draw else g["result"]
            d.text((W - 96 - d.textlength(res_lbl, font=self.f_title), ry + 26), res_lbl, font=self.f_title, fill=GOLD if is_draw else SF_MAIN)

        sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
        sa = KV_ACC if speaker == "Kryvex" else SF_ACC
        d.rounded_rectangle((46, 1200, W - 46, 1590), radius=22, fill=(14, 16, 26, 248), outline=(*sc, 240), width=4)
        d.rounded_rectangle((80, 1232, 266, 1274), radius=10, fill=(*sc, 235))
        d.text((102, 1240), speaker.upper(), font=self.f_h2, fill=(255, 255, 255))
        self.draw_eq_bars(d, W - 156, 1232, rms, sa, True)
        for li, ln in enumerate(wrap_text(d, f"“{sub}”", self.f_sub, W - 170)[:6]):
            d.text((80, 1308 + li * 42), ln, font=self.f_sub, fill=TEXT_HI)
        return frame


def main():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    match = json.loads(MATCH_JSON.read_text())
    r = VerticalRenderer(match)

    vo = {vid: load_audio_pcm(ff, VO_DIR / f"{vid}.mp3") for vid in DIALOGUE_META}
    sfx_dir = Path("/tmp/chess-sfx/assets/default")
    sfx = {
        "move_self": load_audio_pcm(ff, sfx_dir / "move-self.wav")[0],
        "move_opp": load_audio_pcm(ff, sfx_dir / "move-opponent.wav")[0],
        "capture": load_audio_pcm(ff, sfx_dir / "capture.wav")[0],
        "castle": load_audio_pcm(ff, sfx_dir / "castle.wav")[0],
        "check": load_audio_pcm(ff, sfx_dir / "move-check.wav")[0],
        "promote": load_audio_pcm(ff, sfx_dir / "promote.wav")[0],
        "game_start": load_audio_pcm(ff, sfx_dir / "game-start.wav")[0],
        "game_end": load_audio_pcm(ff, sfx_dir / "game-end.wav")[0],
        "boom": synth_sfx("boom"),
        "draw_fanfare": synth_sfx("draw_fanfare"),
    }

    segments, audio_events, voice_intervals = [], [], []
    cur_f = 0

    for vid in ("01_intro_kv", "02_intro_sf"):
        sp, sub = DIALOGUE_META[vid]
        pcm, rms = vo[vid]
        nf = int(math.ceil(len(pcm) / (SR / FPS))) + 10
        audio_events.append((cur_f, pcm, 1.0))
        if vid == "01_intro_kv":
            audio_events.append((cur_f, sfx["boom"], 0.45))
        voice_intervals.append((cur_f, cur_f + nf))
        segments.append({"kind": "intro", "frames": nf, "speaker": sp, "sub": sub, "rms": rms})
        cur_f += nf

    gvo_map = {
        1: {"open": "03_g1_open_kv", "end": ["04_g1_end_sf"]},
        2: {"open": None,            "end": ["05_g2_end_sf"]},
        3: {"open": None,            "end": ["06_g3_kv"]},
        4: {"open": None,            "end": ["07_g4_kv"]},
        5: {"open": None,            "end": ["08_g5_draw_kv", "09_g5_draw_sf"]},
        6: {"open": None,            "end": []},
    }

    kv_sc = sf_sc = 0.0
    for g_idx, g in enumerate(match["games"]):
        card_f = int(2.2 * FPS)
        audio_events.append((cur_f, sfx["game_start"], 0.58))
        segments.append({"kind": "card", "g": g, "kv_sc": kv_sc, "sf_sc": sf_sc, "frames": card_f})
        cur_f += card_f

        gvo = gvo_map[g["game"]]
        active_vo = None
        eval_hist: List[float] = []
        smooth_r = 0.52

        def trigger(vid: str):
            nonlocal active_vo
            sp, sub = DIALOGUE_META[vid]
            pcm, rms = vo[vid]
            nf = int(math.ceil(len(pcm) / (SR / FPS))) + 6
            audio_events.append((cur_f, pcm, 1.0))
            voice_intervals.append((cur_f, cur_f + nf))
            active_vo = (sp, sub, rms, cur_f + nf, cur_f)

        sw_ply = g.get("biggest_swing_ply", 0)
        for m_i, mv in enumerate(g["moves"]):
            if m_i == 0 and gvo.get("open"):
                trigger(gvo["open"])
            if gvo.get("swing") and mv["ply"] == max(1, sw_ply - 2):
                trigger(gvo["swing"])

            is_last = (m_i == len(g["moves"]) - 1)
            if is_last:
                dur_s = 2.4
            elif mv.get("book"):
                dur_s = 0.34
            elif mv.get("check") or mv.get("capture"):
                dur_s = 0.62
            else:
                dur_s = 0.46
            if g["plies"] > 120 and not is_last and not mv.get("book") and not mv.get("check"):
                dur_s = 0.36
            nf = max(6, int(round(dur_s * FPS)))

            if is_last and g["result"] == "1/2-1/2":
                audio_events.append((cur_f, sfx["game_end"], 0.68))
                audio_events.append((cur_f, sfx["draw_fanfare"], 0.35))
            elif mv.get("mate"):
                audio_events.append((cur_f, sfx["check"], 0.58))
                audio_events.append((cur_f + 4, sfx["game_end"], 0.68))
            elif "=" in mv.get("san", ""):
                audio_events.append((cur_f, sfx["promote"], 0.62))
            elif mv.get("check"):
                audio_events.append((cur_f, sfx["check"], 0.60))
            elif mv.get("castle"):
                audio_events.append((cur_f, sfx["castle"], 0.60))
            elif mv.get("capture"):
                audio_events.append((cur_f, sfx["capture"], 0.58))
            elif mv.get("mover") == "Kryvex":
                audio_events.append((cur_f, sfx["move_self"], 0.52))
            else:
                audio_events.append((cur_f, sfx["move_opp"], 0.52))

            tr = eval_to_white_ratio(mv["eval_w"], mv.get("mate_w"))
            eval_hist.append(tr)
            banner = None
            if is_last:
                banner = "2ND DRAW vs SF19!" if g["result"] == "1/2-1/2" else ("CHECKMATE!" if mv.get("mate") else None)

            for f in range(nf):
                smooth_r += (tr - smooth_r) * 0.28
                sp = sub = None; rmsv = 0.0
                if active_vo and (cur_f + f) < active_vo[3]:
                    sp, sub, r_arr, _, st_f = active_vo
                    rmsv = float(r_arr[min(len(r_arr) - 1, max(0, (cur_f + f) - st_f))])
                segments.append({
                    "kind": "move", "g": g, "g_idx": g_idx, "mv": mv, "kv_sc": kv_sc, "sf_sc": sf_sc,
                    "anim_t": min(1.0, (f + 1) / max(1, min(nf, 6))), "ratio": smooth_r, "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": rmsv, "banner": banner,
                })
            cur_f += nf

        if g["result"] == "1/2-1/2":
            kv_sc += 0.5; sf_sc += 0.5
        elif g["outcome"] == "KRYVEX WIN":
            kv_sc += 1.0
        else:
            sf_sc += 1.0

        last_mv = g["moves"][-1]
        end_banner = "2ND DRAW vs SF19!" if g["result"] == "1/2-1/2" else "CHECKMATE!"
        if active_vo and cur_f < active_vo[3]:
            pad_f = active_vo[3] - cur_f
            for f in range(pad_f):
                sp, sub, r_arr, _, st_f = active_vo
                segments.append({
                    "kind": "move", "g": g, "g_idx": g_idx, "mv": last_mv, "kv_sc": kv_sc, "sf_sc": sf_sc,
                    "anim_t": 1.0, "ratio": smooth_r, "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": float(r_arr[min(len(r_arr) - 1, max(0, (cur_f + f) - st_f))]),
                    "banner": end_banner,
                })
            cur_f += pad_f

        for vid in gvo.get("end", []):
            sp, sub = DIALOGUE_META[vid]
            pcm, rms = vo[vid]
            nf = int(math.ceil(len(pcm) / (SR / FPS))) + 10
            audio_events.append((cur_f, pcm, 1.0))
            voice_intervals.append((cur_f, cur_f + nf))
            for f in range(nf):
                segments.append({
                    "kind": "move", "g": g, "g_idx": g_idx, "mv": last_mv, "kv_sc": kv_sc, "sf_sc": sf_sc,
                    "anim_t": 1.0, "ratio": smooth_r, "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": float(rms[min(len(rms) - 1, f)]),
                    "banner": end_banner,
                })
            cur_f += nf

    # Outro
    sp, sub = DIALOGUE_META["10_outro_kv"]
    pcm, rms = vo["10_outro_kv"]
    nf = int(math.ceil(len(pcm) / (SR / FPS))) + 18
    audio_events.append((cur_f, pcm, 1.0))
    audio_events.append((cur_f, sfx["draw_fanfare"], 0.40))
    voice_intervals.append((cur_f, cur_f + nf))
    segments.append({"kind": "outro", "frames": nf, "speaker": sp, "sub": sub, "rms": rms})
    cur_f += nf

    total_frames = sum(s["frames"] if "frames" in s else 1 for s in segments)
    total_s = total_frames / FPS
    print(f"9:16 Timeline: {total_frames} frames ({total_s:.1f}s / {total_s/60:.2f} min) @ {FPS}fps", flush=True)

    total_samples = int(math.ceil(total_s * SR)) + SR
    mix = build_background_bed(total_samples)
    duck = np.ones(total_samples, dtype=np.float32)
    for f0, f1 in voice_intervals:
        duck[max(0, int((f0 - 4) * SR / FPS)):min(total_samples, int((f1 + 6) * SR / FPS))] = 0.25
    mix *= duck[:, None]
    for f0, pcm, vol in audio_events:
        s0 = int(f0 * SR / FPS)
        s1 = min(total_samples, s0 + len(pcm))
        if s1 > s0:
            mix[s0:s1] += pcm[: s1 - s0] * vol
    mix = np.clip(mix[: int(total_frames * SR / FPS)], -0.98, 0.98)
    with wave.open(str(TEMP_WAV), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes((mix * 32767.0).astype(np.int16).tobytes())

    cmd = [
        ff, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(TEMP_WAV),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-movflags", "+faststart", "-shortest",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rendered = 0
    for seg in segments:
        k = seg["kind"]
        if k == "intro":
            for f in range(seg["frames"]):
                proc.stdin.write(r.draw_intro(seg["speaker"], seg["sub"], float(seg["rms"][min(len(seg["rms"]) - 1, f)])).convert("RGB").tobytes())
                rendered += 1
        elif k == "card":
            b = r.draw_game_card(seg["g"], seg["kv_sc"], seg["sf_sc"]).convert("RGB").tobytes()
            for _ in range(seg["frames"]):
                proc.stdin.write(b); rendered += 1
        elif k == "outro":
            for f in range(seg["frames"]):
                proc.stdin.write(r.draw_outro(seg["speaker"], seg["sub"], float(seg["rms"][min(len(seg["rms"]) - 1, f)])).convert("RGB").tobytes())
                rendered += 1
        else:
            proc.stdin.write(r.draw_move_frame(
                seg["g"], seg["g_idx"], seg["mv"], seg["kv_sc"], seg["sf_sc"],
                seg["anim_t"], seg["ratio"], seg["hist"], seg["speaker"], seg["sub"], seg["rms"], seg["banner"]
            ).convert("RGB").tobytes())
            rendered += 1
        if rendered % 1000 == 0:
            print(f"  Rendered {rendered}/{total_frames} ({100*rendered/total_frames:.1f}%)", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"DONE! -> {OUT_MP4} ({OUT_MP4.stat().st_size/1048576:.2f} MB, {total_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
