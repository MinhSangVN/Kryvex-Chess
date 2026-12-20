#!/usr/bin/env python3
"""
Professional 9:16 Vertical English Broadcast Video Renderer
for Kryvex 1.0 vs Stockfish 19 (5-Game Match).

Uses the exact Chess.com Green board ('9rdwe') and piece set ('ejgfv')
from https://github.com/GiorgioMegrelli/chess.com-boards-and-pieces,
plus the official Kryvex logo, live eval bar, sparkline, telemetry pills,
animated piece glide transitions, and synthesized chess SFX + synth bed.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MATCH_JSON = ROOT / "matches" / "match_summary.json"
LOGO_PATH = ROOT / "assets" / "kryvex-logo.png"
BOARD_PATH = Path("/tmp/chess-assets/boards/9rdwe.png")
PIECES_DIR = Path("/tmp/chess-assets/pieces/ejgfv")
OUT_MP4 = ROOT / "video" / "kryvex_vs_stockfish19_9x16.mp4"
TEMP_WAV = Path("/tmp/kryvex_audio.wav")

OUT_MP4.parent.mkdir(parents=True, exist_ok=True)

W, H = 1080, 1920
FPS = 30
SAMPLE_RATE = 44100

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

# Palette matching Kryvex obsidian-violet branding & Chess.com green board
BG_DARK = (9, 8, 18)
BG_PANEL = (20, 17, 36, 232)
BG_PANEL_LIGHT = (30, 25, 52, 240)
BORDER_SOFT = (74, 58, 118, 160)
VIOLET = (168, 85, 247)
VIOLET_BRIGHT = (206, 147, 255)
EMERALD = (118, 150, 86)
EMERALD_BRIGHT = (134, 210, 118)
GOLD = (244, 201, 93)
WHITE = (248, 248, 252)
MUTED = (166, 164, 188)
DANGER = (239, 68, 68)

# Board layout inside 1080x1920 vertical frame
EVAL_BAR_W = 36
EVAL_GAP = 14
BOARD_SIZE = 928  # divisible by 8 -> 116 px per square!
SQ_SIZE = BOARD_SIZE // 8
TOTAL_BOARD_W = EVAL_BAR_W + EVAL_GAP + BOARD_SIZE
BOARD_X = (W - TOTAL_BOARD_W) // 2 + EVAL_BAR_W + EVAL_GAP
EVAL_X = BOARD_X - EVAL_GAP - EVAL_BAR_W
BOARD_Y = 472

# Piece value for material diff indicator
MAT_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def eval_to_white_ratio(cp: int, mate: Optional[int]) -> float:
    if mate is not None:
        return 0.985 if mate > 0 else 0.015
    # Smooth tanh-like curve matching broadcast eval bars
    s = max(-1200, min(1200, cp)) / 360.0
    ratio = 1.0 / (1.0 + math.exp(-s))
    return max(0.03, min(0.97, ratio))


def format_eval(cp: int, mate: Optional[int]) -> str:
    if mate is not None:
        return f"M{abs(mate)}"
    val = cp / 100.0
    return f"{val:+.2f}" if abs(val) < 10 else f"{val:+.1f}"


def compute_material_diff(board: chess.Board) -> Tuple[int, int]:
    w = sum(MAT_VAL[pt] * len(board.pieces(pt, chess.WHITE)) for pt in MAT_VAL)
    b = sum(MAT_VAL[pt] * len(board.pieces(pt, chess.BLACK)) for pt in MAT_VAL)
    return max(0, w - b), max(0, b - w)


def sq_to_xy(sq: int, flipped: bool) -> Tuple[int, int]:
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    if flipped:
        col = 7 - f
        row = r
    else:
        col = f
        row = 7 - r
    return BOARD_X + col * SQ_SIZE, BOARD_Y + row * SQ_SIZE


def make_background() -> Image.Image:
    """Pre-render atmospheric dark obsidian-violet radial gradient background."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.65)
    ny_top = (yy - 260.0) / 560.0
    ny_bot = (yy - 1600.0) / 600.0

    glow_top = np.exp(-(nx * nx + ny_top * ny_top) * 1.6)
    glow_bot = np.exp(-(nx * nx + ny_bot * ny_bot) * 1.9)

    r = np.clip(9 + glow_top * 56 + glow_bot * 24, 0, 255)
    g = np.clip(8 + glow_top * 20 + glow_bot * 18, 0, 255)
    b = np.clip(18 + glow_top * 92 + glow_bot * 46, 0, 255)

    # Subtle horizontal scanline texture
    scan = (np.sin(yy * 0.65) * 1.5).astype(np.float32)
    r = np.clip(r + scan, 0, 255)
    g = np.clip(g + scan, 0, 255)
    b = np.clip(b + scan, 0, 255)

    arr = np.stack([r, g, b, np.full_like(r, 255)], axis=-1).astype(np.uint8)
    bg = Image.fromarray(arr, mode="RGBA")

    # Subtle chess-grid motif along very bottom edge
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for row in range(4):
        for col in range(18):
            if (row + col) % 2 == 0:
                x0 = col * 60
                y0 = H - 240 + row * 60
                alpha = int(12 * (row + 1) / 4)
                od.rectangle([x0, y0, x0 + 60, y0 + 60], fill=(168, 85, 247, alpha))
    bg = Image.alpha_composite(bg, overlay)
    return bg


def make_rounded_logo(path: Path, size: int, radius: int, border_color: Tuple[int, int, int]) -> Image.Image:
    im = Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    od = ImageDraw.Draw(out)
    od.rounded_rectangle([1, 1, size - 2, size - 2], radius=radius, outline=border_color + (235,), width=4)
    return out


def make_sf_badge(size: int) -> Image.Image:
    """Clean custom Stockfish 19 emblem (no copyrighted fish logo copy — crisp vector shield)."""
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=size // 5, fill=(20, 38, 28, 255), outline=(118, 200, 108, 235), width=4)
    # Minimalist stylized king/crown + "SF19"
    cx = size // 2
    pts = [
        (cx - size * 0.28, size * 0.50),
        (cx - size * 0.22, size * 0.26),
        (cx - size * 0.09, size * 0.40),
        (cx, size * 0.20),
        (cx + size * 0.09, size * 0.40),
        (cx + size * 0.22, size * 0.26),
        (cx + size * 0.28, size * 0.50),
    ]
    d.polygon(pts, fill=(134, 210, 118, 240))
    f = load_font(FONT_BOLD, int(size * 0.25))
    text = "SF19"
    bb = d.textbbox((0, 0), text, font=f)
    tw = bb[2] - bb[0]
    d.text((cx - tw // 2, int(size * 0.56)), text, font=f, fill=WHITE)
    return out


def load_board_and_pieces() -> Tuple[Image.Image, Dict[str, Image.Image]]:
    board_img = Image.open(BOARD_PATH).convert("RGBA").resize((BOARD_SIZE, BOARD_SIZE), Image.Resampling.LANCZOS)
    pieces = {}
    for color in ("w", "b"):
        for pt in ("p", "n", "b", "r", "q", "k"):
            key = color + pt
            im = Image.open(PIECES_DIR / f"{key}.png").convert("RGBA")
            pieces[key] = im.resize((SQ_SIZE, SQ_SIZE), Image.Resampling.LANCZOS)
    return board_img, pieces


def piece_to_key(piece: chess.Piece) -> str:
    c = "w" if piece.color == chess.WHITE else "b"
    return c + piece.symbol().lower()


def classify_phase_comment(move: Dict, game: Dict) -> str:
    if move["ply"] == game["total_plies"] and game["termination"] == "Checkmate":
        return f"CHECKMATE — {game['winner']} wins!"
    if move["is_book"]:
        return "GM Opening Book Theory"
    if move["is_check"]:
        return "Check! Tactical pressure mounts"
    cp = move["score_white_cp"]
    mate = move["score_white_mate"]
    if mate is not None:
        return f"Forced mate detected (M{abs(mate)})"
    if move["ply"] <= 26 and abs(cp) <= 100:
        return "Deadlocked theory — balanced fight"
    kv_sign = 1 if game["kryvex_color"] == "white" else -1
    kv_cp = cp * kv_sign
    if kv_cp >= 50:
        return "Kryvex presses for an edge"
    if abs(cp) <= 120:
        return "Sharp middlegame — equal tension"
    if abs(cp) <= 300:
        return "Stockfish 19 builds positional grip"
    return "NNUE endgame conversion"


def draw_board_coords(draw: ImageDraw.ImageDraw, flipped: bool, font: ImageFont.FreeTypeFont) -> None:
    light_col = (238, 238, 210)
    dark_col = (118, 150, 86)
    files = "hgfedcba" if flipped else "abcdefgh"
    ranks = "12345678" if flipped else "87654321"
    for col in range(8):
        # Bottom rank file labels
        is_dark = (col + 7) % 2 == 1
        col_txt = light_col if is_dark else dark_col
        draw.text((BOARD_X + (col + 1) * SQ_SIZE - 16, BOARD_Y + BOARD_SIZE - 22), files[col], font=font, fill=col_txt)
    for row in range(8):
        # Left file rank labels
        is_dark = row % 2 == 1
        col_txt = light_col if is_dark else dark_col
        draw.text((BOARD_X + 6, BOARD_Y + row * SQ_SIZE + 4), ranks[row], font=font, fill=col_txt)


def draw_sparkline(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    history_ratios: List[float],
    accent_color: Tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(14, 12, 26, 225), outline=BORDER_SOFT, width=2)
    mid_y = (y0 + y1) // 2
    draw.line([(x0 + 10, mid_y), (x1 - 10, mid_y)], fill=(90, 84, 125, 140), width=1)
    if len(history_ratios) < 2:
        return
    pad = 10
    iw = (x1 - x0) - 2 * pad
    ih = (y1 - y0) - 2 * pad
    pts = []
    for i, r in enumerate(history_ratios):
        px = x0 + pad + (i / max(1, len(history_ratios) - 1)) * iw
        py = y1 - pad - r * ih
        pts.append((px, py))
    # Fill area under white curve softly
    poly = [(x0 + pad, mid_y)] + pts + [(pts[-1][0], mid_y)]
    draw.polygon(poly, fill=(accent_color[0], accent_color[1], accent_color[2], 45))
    draw.line(pts, fill=accent_color + (255,), width=3)
    lx, ly = pts[-1]
    draw.ellipse([lx - 5, ly - 5, lx + 5, ly + 5], fill=WHITE)


class AudioBuilder:
    """Synthesizes crisp chess sound effects + subtle atmospheric dark synth bed."""

    def __init__(self, total_duration_s: float):
        self.total_samples = int(total_duration_s * SAMPLE_RATE) + SAMPLE_RATE
        self.left = np.zeros(self.total_samples, dtype=np.float32)
        self.right = np.zeros(self.total_samples, dtype=np.float32)
        self._build_sfx_templates()

    def _build_sfx_templates(self) -> None:
        rng = np.random.default_rng(2026)

        # Crisp wooden piece move click
        t = np.linspace(0, 0.085, int(0.085 * SAMPLE_RATE), False)
        body = np.sin(2 * np.pi * 240 * np.exp(-t * 28) * t) * np.exp(-t * 58)
        snap = np.sin(2 * np.pi * 880 * t) * np.exp(-t * 140) * 0.45
        noise = rng.normal(0, 1, len(t)) * np.exp(-t * 120) * 0.25
        self.sfx_move = ((body * 0.8 + snap + noise) * 0.42).astype(np.float32)

        # Capture thud
        t2 = np.linspace(0, 0.12, int(0.12 * SAMPLE_RATE), False)
        thud = np.sin(2 * np.pi * 165 * np.exp(-t2 * 22) * t2) * np.exp(-t2 * 38)
        clack = np.sin(2 * np.pi * 620 * t2) * np.exp(-t2 * 95) * 0.6
        n2 = rng.normal(0, 1, len(t2)) * np.exp(-t2 * 85) * 0.35
        self.sfx_capture = ((thud * 0.9 + clack + n2) * 0.48).astype(np.float32)

        # Check ping
        t3 = np.linspace(0, 0.22, int(0.22 * SAMPLE_RATE), False)
        ping = (np.sin(2 * np.pi * 880 * t3) * 0.5 + np.sin(2 * np.pi * 1320 * t3) * 0.35) * np.exp(-t3 * 16)
        self.sfx_check = (ping * 0.30).astype(np.float32)

        # Dramatic checkmate sting (minor chord swell + crisp drop)
        t4 = np.linspace(0, 0.9, int(0.9 * SAMPLE_RATE), False)
        env = np.minimum(1.0, t4 / 0.03) * np.exp(-t4 * 2.8)
        chord = (
            np.sin(2 * np.pi * 146.83 * t4) * 0.45
            + np.sin(2 * np.pi * 220.0 * t4) * 0.30
            + np.sin(2 * np.pi * 261.63 * t4) * 0.25
            + np.sin(2 * np.pi * 349.23 * t4) * 0.18
        )
        self.sfx_mate = (chord * env * 0.42).astype(np.float32)

        # Subtle intro whoosh
        t5 = np.linspace(0, 0.55, int(0.55 * SAMPLE_RATE), False)
        freq = np.linspace(90, 320, len(t5))
        phase = np.cumsum(2 * np.pi * freq / SAMPLE_RATE)
        whoosh = (np.sin(phase) * 0.35 + rng.normal(0, 0.18, len(t5))) * np.sin(np.pi * t5 / 0.55) ** 1.5
        self.sfx_whoosh = (whoosh * 0.22).astype(np.float32)

    def add_sfx(self, time_s: float, wav: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
        idx = int(time_s * SAMPLE_RATE)
        if idx < 0 or idx >= self.total_samples:
            return
        end = min(self.total_samples, idx + len(wav))
        seg = wav[: end - idx] * gain
        lg = math.sqrt(0.5 * (1.0 - pan))
        rg = math.sqrt(0.5 * (1.0 + pan))
        self.left[idx:end] += seg * lg
        self.right[idx:end] += seg * rg

    def add_music_bed(self, duration_s: float) -> None:
        n = min(self.total_samples, int(duration_s * SAMPLE_RATE))
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        # Dark esports pulse in D minor (73.4 Hz D2, alternating subtle fifths)
        bpm = 104.0
        beat = (t * bpm / 60.0) % 1.0
        bar = ((t * bpm / 60.0) / 8.0).astype(np.int32) % 4
        roots = np.array([73.42, 65.41, 58.27, 65.41], dtype=np.float32)
        f_root = roots[bar]
        sub = np.sin(2 * np.pi * f_root * t) * 0.065
        pulse = np.sin(2 * np.pi * (f_root * 2) * t) * np.exp(-beat * 6.5) * 0.055
        # Soft airy pad
        pad_l = np.sin(2 * np.pi * 220.0 * t) * 0.016 + np.sin(2 * np.pi * 261.63 * t) * 0.012
        pad_r = np.sin(2 * np.pi * 220.4 * t) * 0.016 + np.sin(2 * np.pi * 329.63 * t) * 0.012
        fade_in = np.minimum(1.0, t / 1.2)
        fade_out = np.minimum(1.0, np.maximum(0.0, (duration_s - t) / 1.8))
        env = fade_in * fade_out
        self.left[:n] += (sub + pulse + pad_l) * env
        self.right[:n] += (sub + pulse + pad_r) * env

    def write_wav(self, path: Path, trim_s: float) -> None:
        n = min(self.total_samples, int(trim_s * SAMPLE_RATE))
        stereo = np.stack([self.left[:n], self.right[:n]], axis=-1)
        stereo = np.clip(stereo, -0.95, 0.95)
        pcm = (stereo * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())


class VideoRenderer:
    def __init__(self, data: Dict):
        self.data = data
        self.bg = make_background()
        self.board_img, self.pieces = load_board_and_pieces()
        self.logo_lg = make_rounded_logo(LOGO_PATH, 390, 52, VIOLET)
        self.logo_sm = make_rounded_logo(LOGO_PATH, 96, 20, VIOLET)
        self.sf_lg = make_sf_badge(190)
        self.sf_sm = make_sf_badge(96)

        # Fonts
        self.f_title = load_font(FONT_BOLD, 66)
        self.f_sub = load_font(FONT_BOLD, 30)
        self.f_h2 = load_font(FONT_BOLD, 42)
        self.f_name = load_font(FONT_BOLD, 32)
        self.f_score = load_font(FONT_BOLD, 54)
        self.f_big_stat = load_font(FONT_BOLD, 56)
        self.f_body = load_font(FONT_REG, 25)
        self.f_body_b = load_font(FONT_BOLD, 25)
        self.f_small = load_font(FONT_REG, 22)
        self.f_small_b = load_font(FONT_BOLD, 22)
        self.f_mono = load_font(FONT_MONO, 24)
        self.f_mono_sm = load_font(FONT_MONO, 20)
        self.f_coord = load_font(FONT_BOLD, 19)
        self.f_eval = load_font(FONT_BOLD, 18)

    def render_intro(self, t: float, dur: float) -> Image.Image:
        img = self.bg.copy()
        d = ImageDraw.Draw(img, "RGBA")
        p = ease_out_cubic(min(1.0, t / 0.8))

        # Subtle glowing halo behind Kryvex logo
        halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(halo)
        hd.ellipse([W // 2 - 260, 290, W // 2 + 260, 810], fill=(155, 65, 240, int(95 * p)))
        halo = halo.filter(ImageFilter.GaussianBlur(70))
        img = Image.alpha_composite(img, halo)
        d = ImageDraw.Draw(img, "RGBA")

        # Top pill
        pill = "FAIR 5-GAME ENGINE SHOWDOWN"
        pw = d.textlength(pill, font=self.f_small_b)
        d.rounded_rectangle([W // 2 - pw // 2 - 28, 170, W // 2 + pw // 2 + 28, 222], radius=26, fill=(45, 26, 78, 220), outline=VIOLET + (220,), width=2)
        d.text((W // 2 - pw // 2, 182), pill, font=self.f_small_b, fill=VIOLET_BRIGHT)

        # Kryvex logo centered
        ly = int(340 - (1.0 - p) * 40)
        img.paste(self.logo_lg, (W // 2 - 195, ly), self.logo_lg)

        # Title
        title = "KRYVEX 1.0"
        tw = d.textlength(title, font=self.f_title)
        d.text((W // 2 - tw // 2, 775), title, font=self.f_title, fill=WHITE)

        vs = "VS"
        vw = d.textlength(vs, font=self.f_h2)
        d.text((W // 2 - vw // 2, 868), vs, font=self.f_h2, fill=GOLD)

        sf_txt = "STOCKFISH 19"
        sw = d.textlength(sf_txt, font=self.f_title)
        d.text((W // 2 - sw // 2, 932), sf_txt, font=self.f_title, fill=EMERALD_BRIGHT)

        sub = "SFNNv16 Full NNUE  •  Official sf_19 Release"
        subw = d.textlength(sub, font=self.f_body)
        d.text((W // 2 - subw // 2, 1020), sub, font=self.f_body, fill=MUTED)

        # Mini stat cards
        cards = [
            ("RUST", "FROM SCRATCH"),
            ("1.71M", "AVG NPS"),
            ("808", "GM BOOK POS"),
        ]
        card_w = 290
        gap = 28
        start_x = (W - (3 * card_w + 2 * gap)) // 2
        cy = 1140
        for i, (val, lbl) in enumerate(cards):
            cx = start_x + i * (card_w + gap)
            d.rounded_rectangle([cx, cy, cx + card_w, cy + 148], radius=22, fill=BG_PANEL, outline=BORDER_SOFT, width=2)
            vw2 = d.textlength(val, font=self.f_big_stat)
            lw2 = d.textlength(lbl, font=self.f_small_b)
            d.text((cx + (card_w - vw2) // 2, cy + 26), val, font=self.f_big_stat, fill=VIOLET_BRIGHT if i != 1 else GOLD)
            d.text((cx + (card_w - lw2) // 2, cy + 98), lbl, font=self.f_small_b, fill=MUTED)

        # Match rules box
        d.rounded_rectangle([72, 1365, W - 72, 1525], radius=24, fill=BG_PANEL_LIGHT, outline=BORDER_SOFT, width=2)
        rules_title = "MATCH CONDITIONS (100% REAL & UNEDITED)"
        rtw = d.textlength(rules_title, font=self.f_small_b)
        d.text((W // 2 - rtw // 2, 1392), rules_title, font=self.f_small_b, fill=GOLD)
        r_line = "5 Games  •  Alternating Colors  •  0.5s / Move  •  1 Thread  •  64 MB Hash"
        rlw = d.textlength(r_line, font=self.f_body)
        d.text((W // 2 - rlw // 2, 1445), r_line, font=self.f_body, fill=WHITE)

        # Bottom repo tag
        foot = "Open-Source UCI Engine  •  github.com/MinhSangVN/Kryvex-Chess"
        fw = d.textlength(foot, font=self.f_small)
        d.text((W // 2 - fw // 2, 1790), foot, font=self.f_small, fill=MUTED)

        return img

    def render_game_banner(self, game: Dict, score_kv: float, score_sf: float) -> Image.Image:
        img = self.bg.copy()
        d = ImageDraw.Draw(img, "RGBA")
        round_txt = f"GAME {game['game_no']} OF 5"
        rw = d.textlength(round_txt, font=self.f_sub)
        d.rounded_rectangle([W // 2 - rw // 2 - 36, 620, W // 2 + rw // 2 + 36, 690], radius=34, fill=(45, 26, 78, 240), outline=VIOLET + (230,), width=3)
        d.text((W // 2 - rw // 2, 636), round_txt, font=self.f_sub, fill=VIOLET_BRIGHT)

        # Matchup names
        w_name = game["white"].upper()
        b_name = game["black"].upper()
        w_col = VIOLET_BRIGHT if "KRYVEX" in w_name else EMERALD_BRIGHT
        b_col = VIOLET_BRIGHT if "KRYVEX" in b_name else EMERALD_BRIGHT

        ww = d.textlength(w_name, font=self.f_h2)
        d.text((W // 2 - ww // 2, 765), w_name, font=self.f_h2, fill=w_col)
        d.text((W // 2 - d.textlength("WHITE", font=self.f_small_b) // 2, 822), "WHITE", font=self.f_small_b, fill=MUTED)

        vsw = d.textlength("VS", font=self.f_sub)
        d.text((W // 2 - vsw // 2, 882), "VS", font=self.f_sub, fill=GOLD)

        bw = d.textlength(b_name, font=self.f_h2)
        d.text((W // 2 - bw // 2, 945), b_name, font=self.f_h2, fill=b_col)
        d.text((W // 2 - d.textlength("BLACK", font=self.f_small_b) // 2, 1002), "BLACK", font=self.f_small_b, fill=MUTED)

        # Opening pill
        op = game["opening"]
        ow = d.textlength(op, font=self.f_sub)
        d.rounded_rectangle([W // 2 - ow // 2 - 34, 1095, W // 2 + ow // 2 + 34, 1165], radius=24, fill=BG_PANEL_LIGHT, outline=GOLD + (210,), width=2)
        d.text((W // 2 - ow // 2, 1112), op, font=self.f_sub, fill=GOLD)

        # Running score
        sc = f"Match Score:  Kryvex {score_kv:g}  –  {score_sf:g} Stockfish 19"
        scw = d.textlength(sc, font=self.f_body_b)
        d.text((W // 2 - scw // 2, 1255), sc, font=self.f_body_b, fill=WHITE)

        if game["game_no"] == 3:
            feat = "★  FEATURED 97-MOVE MARATHON  ★"
            fw = d.textlength(feat, font=self.f_sub)
            d.text((W // 2 - fw // 2, 1340), feat, font=self.f_sub, fill=VIOLET_BRIGHT)

        return img

    def render_board_frame(
        self,
        game: Dict,
        board_before: chess.Board,
        board_after: chess.Board,
        move_rec: Dict,
        anim_t: float,
        eval_ratio: float,
        eval_history: List[float],
        score_kv: float,
        score_sf: float,
        recent_moves: List[Dict],
        is_game_over_freeze: bool = False,
    ) -> Image.Image:
        img = self.bg.copy()
        d = ImageDraw.Draw(img, "RGBA")

        # Always display from Kryvex's perspective so user cheers for Kryvex!
        flipped = game["kryvex_color"] == "black"
        top_is_white = flipped
        top_name = game["white"] if top_is_white else game["black"]
        bot_name = game["black"] if top_is_white else game["white"]
        top_is_kryvex = "Kryvex" in top_name
        bot_is_kryvex = "Kryvex" in bot_name

        # === TOP HEADER: Match scoreboard ===
        d.rounded_rectangle([38, 42, W - 38, 204], radius=26, fill=BG_PANEL, outline=BORDER_SOFT, width=2)
        img.paste(self.logo_sm, (68, 60), self.logo_sm)
        img.paste(self.sf_sm, (W - 68 - 96, 60), self.sf_sm)

        # Round badge & Score
        r_lbl = f"GAME {game['game_no']} / 5  •  0.5s/MOVE"
        rw = d.textlength(r_lbl, font=self.f_small_b)
        d.text((W // 2 - rw // 2, 60), r_lbl, font=self.f_small_b, fill=GOLD)

        score_str = f"{score_kv:g}  –  {score_sf:g}"
        scw = d.textlength(score_str, font=self.f_score)
        d.text((W // 2 - scw // 2, 92), score_str, font=self.f_score, fill=WHITE)

        op_short = game["opening"]
        if len(op_short) > 36:
            op_short = op_short[:34] + "…"
        ow = d.textlength(op_short, font=self.f_small)
        d.text((W // 2 - ow // 2, 160), op_short, font=self.f_small, fill=MUTED)

        # Labels under header logos
        kv_lbl = "KRYVEX"
        d.text((116 - d.textlength(kv_lbl, font=self.f_eval) // 2, 166), kv_lbl, font=self.f_eval, fill=VIOLET_BRIGHT)
        sf_lbl = "SF 19"
        d.text((W - 116 - d.textlength(sf_lbl, font=self.f_eval) // 2, 166), sf_lbl, font=self.f_eval, fill=EMERALD_BRIGHT)

        # === TOP PLAYER BAR ===
        mat_w, mat_b = compute_material_diff(board_after if anim_t >= 0.99 else board_before)
        top_mat = mat_w if top_is_white else mat_b
        bot_mat = mat_b if top_is_white else mat_w

        # Telemetry for active/last engine
        kv_last = next((m for m in reversed(recent_moves) if "Kryvex" in m["engine"] and m["nodes"] > 0), None)
        sf_last = next((m for m in reversed(recent_moves) if "Stockfish" in m["engine"] and m["nodes"] > 0), None)

        def draw_player_bar(y: int, name: str, is_kryvex: bool, is_white_side: bool, mat_adv: int, tel: Optional[Dict]) -> None:
            accent = VIOLET if is_kryvex else EMERALD_BRIGHT
            d.rounded_rectangle([EVAL_X, y, BOARD_X + BOARD_SIZE, y + 84], radius=18, fill=BG_PANEL, outline=accent + (180,), width=2)
            # Color square indicator
            sq_col = (242, 242, 232) if is_white_side else (42, 42, 50)
            d.rounded_rectangle([EVAL_X + 16, y + 20, EVAL_X + 60, y + 64], radius=9, fill=sq_col, outline=(180, 180, 195), width=2)
            d.text((EVAL_X + 76, y + 14), name, font=self.f_name, fill=WHITE)
            tag = "Rust Tapered HCE" if is_kryvex else "SFNNv16 Full NNUE"
            if mat_adv > 0:
                tag += f"   +{mat_adv}"
            d.text((EVAL_X + 76, y + 51), tag, font=self.f_small, fill=VIOLET_BRIGHT if is_kryvex else EMERALD_BRIGHT)

            if tel is not None:
                nps_m = tel["nps"] / 1_000_000.0
                nps_txt = f"{nps_m:.2f}M NPS" if nps_m >= 1.0 else f"{tel['nps']//1000}k NPS"
                d_txt = f"d{tel['depth']}  •  {nps_txt}"
            else:
                d_txt = "GM Book" if is_kryvex else "Ready"
            tw = d.textlength(d_txt, font=self.f_mono_sm)
            px0 = BOARD_X + BOARD_SIZE - tw - 36
            d.rounded_rectangle([px0, y + 22, BOARD_X + BOARD_SIZE - 14, y + 62], radius=10, fill=(14, 12, 26, 230), outline=accent + (120,), width=1)
            d.text((px0 + 11, y + 30), d_txt, font=self.f_mono_sm, fill=GOLD if is_kryvex else WHITE)

        draw_player_bar(336, top_name, top_is_kryvex, top_is_white, top_mat, kv_last if top_is_kryvex else sf_last)

        # === BOARD + SHADOW ===
        d.rounded_rectangle([BOARD_X - 8, BOARD_Y - 8, BOARD_X + BOARD_SIZE + 8, BOARD_Y + BOARD_SIZE + 8], radius=14, fill=(18, 16, 28), outline=BORDER_SOFT, width=2)
        img.paste(self.board_img, (BOARD_X, BOARD_Y))
        d = ImageDraw.Draw(img, "RGBA")

        # Last move yellow-green highlight (authentic Chess.com style!)
        mv = chess.Move.from_uci(move_rec["uci"])
        hl_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hl_overlay)
        for sq in (mv.from_square, mv.to_square):
            sx, sy = sq_to_xy(sq, flipped)
            hd.rectangle([sx, sy, sx + SQ_SIZE, sy + SQ_SIZE], fill=(246, 246, 105, 118))

        # Check red glow on king
        if anim_t >= 0.85 and board_after.is_check():
            ksq = board_after.king(board_after.turn)
            if ksq is not None:
                kx, ky = sq_to_xy(ksq, flipped)
                hd.ellipse([kx + 4, ky + 4, kx + SQ_SIZE - 4, ky + SQ_SIZE - 4], fill=(235, 35, 35, 165))

        img = Image.alpha_composite(img, hl_overlay)
        d = ImageDraw.Draw(img, "RGBA")

        draw_board_coords(d, flipped, self.f_coord)

        # Pieces with smooth glide animation
        p_ease = ease_out_cubic(anim_t)
        moving_from = mv.from_square
        moving_to = mv.to_square
        moving_piece = board_before.piece_at(moving_from)

        for sq in chess.SQUARES:
            piece = board_before.piece_at(sq) if anim_t < 0.99 else board_after.piece_at(sq)
            if piece is None:
                continue
            if anim_t < 0.99:
                if sq == moving_from:
                    continue
                if sq == moving_to and p_ease > 0.55:
                    continue
                if move_rec.get("is_castle") and board_after.piece_at(sq) != piece:
                    continue
            px, py = sq_to_xy(sq, flipped)
            pk = piece_to_key(piece)
            img.paste(self.pieces[pk], (px, py), self.pieces[pk])

        # Draw moving piece gliding on top
        if anim_t < 0.99 and moving_piece is not None:
            x0, y0 = sq_to_xy(moving_from, flipped)
            x1, y1 = sq_to_xy(moving_to, flipped)
            cx = int(x0 + (x1 - x0) * p_ease)
            cy = int(y0 + (y1 - y0) * p_ease)
            pk = piece_to_key(moving_piece)
            img.paste(self.pieces[pk], (cx, cy), self.pieces[pk])

        d = ImageDraw.Draw(img, "RGBA")

        # === VERTICAL EVAL BAR ===
        d.rounded_rectangle([EVAL_X, BOARD_Y, EVAL_X + EVAL_BAR_W, BOARD_Y + BOARD_SIZE], radius=8, fill=(36, 36, 44), outline=(110, 108, 130), width=2)
        white_h = int(BOARD_SIZE * eval_ratio)
        if not flipped:
            # White at bottom
            wy0 = BOARD_Y + BOARD_SIZE - white_h
            d.rectangle([EVAL_X + 2, wy0, EVAL_X + EVAL_BAR_W - 2, BOARD_Y + BOARD_SIZE - 2], fill=(242, 242, 236))
            eval_txt = format_eval(move_rec["score_white_cp"], move_rec["score_white_mate"])
            ew = d.textlength(eval_txt, font=self.f_eval)
            ey = BOARD_Y + BOARD_SIZE - 26 if eval_ratio >= 0.5 else BOARD_Y + 8
            ecol = (22, 22, 28) if eval_ratio >= 0.5 else WHITE
        else:
            # Flipped: White at top
            d.rectangle([EVAL_X + 2, BOARD_Y + 2, EVAL_X + EVAL_BAR_W - 2, BOARD_Y + white_h], fill=(242, 242, 236))
            eval_txt = format_eval(move_rec["score_white_cp"], move_rec["score_white_mate"])
            ew = d.textlength(eval_txt, font=self.f_eval)
            ey = BOARD_Y + 8 if eval_ratio >= 0.5 else BOARD_Y + BOARD_SIZE - 26
            ecol = (22, 22, 28) if eval_ratio >= 0.5 else WHITE

        # Keep numeric eval crisp in a tiny badge just above eval bar
        ev_badge_col = (242, 242, 236) if move_rec["score_white_cp"] >= 0 else (38, 38, 52)
        ev_txt_col = (18, 18, 24) if move_rec["score_white_cp"] >= 0 else WHITE
        ew_b = d.textlength(eval_txt, font=self.f_mono_sm)
        d.rounded_rectangle([EVAL_X - 4, BOARD_Y - 34, EVAL_X + max(EVAL_BAR_W + 4, ew_b + 12), BOARD_Y - 4], radius=7, fill=ev_badge_col, outline=BORDER_SOFT, width=1)
        d.text((EVAL_X + 2, BOARD_Y - 30), eval_txt, font=self.f_mono_sm, fill=ev_txt_col)
        let_unused = (ew, ey, ecol)
        _ = let_unused

        # === BOTTOM PLAYER BAR ===
        draw_player_bar(BOARD_Y + BOARD_SIZE + 22, bot_name, bot_is_kryvex, not top_is_white, bot_mat, kv_last if bot_is_kryvex else sf_last)

        # === LIVE COMMENTARY & PHASE BANNER ===
        comm_y = BOARD_Y + BOARD_SIZE + 126
        comm = classify_phase_comment(move_rec, game)
        comm_border = DANGER if is_game_over_freeze else (GOLD if move_rec["is_book"] or move_rec["is_check"] else BORDER_SOFT)
        d.rounded_rectangle([EVAL_X, comm_y, BOARD_X + BOARD_SIZE, comm_y + 72], radius=18, fill=BG_PANEL_LIGHT, outline=comm_border + (230,) if len(comm_border) == 3 else comm_border, width=2)
        move_badge = f"{move_rec['move_no']}{'.' if move_rec['side']=='white' else '...'}{move_rec['san']}"
        mbw = d.textlength(move_badge, font=self.f_mono)
        pill_w = max(168, int(mbw) + 34)
        d.rounded_rectangle([EVAL_X + 14, comm_y + 13, EVAL_X + 14 + pill_w, comm_y + 59], radius=12, fill=VIOLET if "Kryvex" in move_rec["engine"] else EMERALD)
        d.text((EVAL_X + 14 + (pill_w - mbw) // 2, comm_y + 22), move_badge, font=self.f_mono, fill=WHITE)
        d.text((EVAL_X + 34 + pill_w, comm_y + 22), comm, font=self.f_body_b, fill=WHITE)

        # === EVALUATION SPARKLINE ===
        sp_y = comm_y + 88
        draw_sparkline(d, (EVAL_X, sp_y, BOARD_X + BOARD_SIZE, sp_y + 122), eval_history, VIOLET_BRIGHT if game["kryvex_color"] == "white" else EMERALD_BRIGHT)
        d.text((EVAL_X + 14, sp_y + 8), "ENGINE SELF-EVALUATION (WHITE POV)", font=self.f_eval, fill=MUTED)

        # === RECENT MOVES TICKER ===
        tk_y = sp_y + 138
        d.rounded_rectangle([EVAL_X, tk_y, BOARD_X + BOARD_SIZE, tk_y + 68], radius=16, fill=BG_PANEL, outline=BORDER_SOFT, width=2)
        tail = recent_moves[-6:]
        tx = EVAL_X + 20
        for idx, m in enumerate(tail):
            lbl = f"{m['move_no']}{'.' if m['side']=='white' else '...'}{m['san']}"
            is_cur = idx == len(tail) - 1
            col = GOLD if is_cur else MUTED
            f = self.f_mono if is_cur else self.f_mono_sm
            d.text((tx, tk_y + (20 if is_cur else 23)), lbl, font=f, fill=col)
            tx += int(d.textlength(lbl, font=f)) + 26
            if tx > BOARD_X + BOARD_SIZE - 80:
                break

        # Checkmate overlay banner
        if is_game_over_freeze:
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            od.rounded_rectangle([BOARD_X + 104, BOARD_Y + BOARD_SIZE // 2 - 90, BOARD_X + BOARD_SIZE - 104, BOARD_Y + BOARD_SIZE // 2 + 90], radius=26, fill=(10, 8, 22, 232), outline=GOLD + (255,), width=4)
            t1 = game["termination"].upper()
            t2 = f"{game['winner'].upper()} WINS  ({game['result']})"
            w1 = od.textlength(t1, font=self.f_h2)
            w2 = od.textlength(t2, font=self.f_sub)
            od.text((BOARD_X + (BOARD_SIZE - w1) // 2, BOARD_Y + BOARD_SIZE // 2 - 58), t1, font=self.f_h2, fill=GOLD)
            od.text((BOARD_X + (BOARD_SIZE - w2) // 2, BOARD_Y + BOARD_SIZE // 2 + 12), t2, font=self.f_sub, fill=WHITE)
            img = Image.alpha_composite(img, ov)

        # Progress bar at very bottom
        prog = move_rec["ply"] / max(1, game["total_plies"])
        bar_y = H - 56
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle([EVAL_X, bar_y, BOARD_X + BOARD_SIZE, bar_y + 10], radius=5, fill=(38, 34, 62))
        d.rounded_rectangle([EVAL_X, bar_y, EVAL_X + int((BOARD_X + BOARD_SIZE - EVAL_X) * prog), bar_y + 10], radius=5, fill=VIOLET_BRIGHT)
        foot = f"Move {move_rec['move_no']} / {game['total_moves']}   •   Kryvex-Chess (Rust UCI Engine)"
        fw = d.textlength(foot, font=self.f_eval)
        d.text((W // 2 - fw // 2, bar_y - 30), foot, font=self.f_eval, fill=MUTED)

        return img

    def render_outro(self, t: float, dur: float) -> Image.Image:
        img = self.bg.copy()
        d = ImageDraw.Draw(img, "RGBA")
        p = ease_out_cubic(min(1.0, t / 0.7))

        # Header
        img.paste(self.logo_sm, (68, 72), self.logo_sm)
        img.paste(self.sf_sm, (W - 68 - 108, 72), self.sf_sm)
        h = "FINAL RESULTS"
        hw = d.textlength(h, font=self.f_sub)
        d.text((W // 2 - hw // 2, 82), h, font=self.f_sub, fill=GOLD)
        sb = self.data["scoreboard"]
        sc_txt = f"{sb['kryvex_points']:g}  –  {sb['sf19_points']:g}"
        scw = d.textlength(sc_txt, font=self.f_title)
        d.text((W // 2 - scw // 2, 122), sc_txt, font=self.f_title, fill=WHITE)
        d.text((W // 2 - d.textlength("KRYVEX 1.0  VS  STOCKFISH 19  (SFNNv16)", font=self.f_small_b) // 2, 206), "KRYVEX 1.0  VS  STOCKFISH 19  (SFNNv16)", font=self.f_small_b, fill=MUTED)

        # Game-by-game table
        ty = 278
        d.rounded_rectangle([54, ty, W - 54, ty + 470], radius=24, fill=BG_PANEL, outline=BORDER_SOFT, width=2)
        d.text((88, ty + 24), "ROUND", font=self.f_small_b, fill=GOLD)
        d.text((206, ty + 24), "OPENING", font=self.f_small_b, fill=GOLD)
        d.text((712, ty + 24), "MOVES", font=self.f_small_b, fill=GOLD)
        d.text((848, ty + 24), "RESULT", font=self.f_small_b, fill=GOLD)
        d.line([(76, ty + 62), (W - 76, ty + 62)], fill=BORDER_SOFT, width=2)

        for i, g in enumerate(self.data["games"]):
            ry = ty + 84 + i * 74
            col_bg = (30, 25, 52, 175) if i % 2 == 0 else (20, 17, 36, 120)
            d.rounded_rectangle([74, ry - 8, W - 74, ry + 52], radius=12, fill=col_bg)
            color_tag = "W" if g["kryvex_color"] == "white" else "B"
            d.text((92, ry + 8), f"G{g['game_no']} ({color_tag})", font=self.f_body_b, fill=VIOLET_BRIGHT)
            op = g["opening"].replace(" Defense:", ":").replace(" Opening:", ":")
            if len(op) > 33:
                op = op[:31] + "…"
            d.text((206, ry + 8), op, font=self.f_body, fill=WHITE)
            d.text((734, ry + 8), f"{g['total_moves']}", font=self.f_mono, fill=MUTED)
            d.text((854, ry + 8), g["result"], font=self.f_mono, fill=EMERALD_BRIGHT)

        # Raw Speed (NPS) comparison card
        ny = 795
        d.rounded_rectangle([54, ny, W - 54, ny + 335], radius=24, fill=BG_PANEL_LIGHT, outline=BORDER_SOFT, width=2)
        d.text((90, ny + 26), "AVERAGE SEARCH SPEED (RAW NPS)", font=self.f_sub, fill=WHITE)

        kv_avg_nps = sum(g["kryvex_avg_nps"] for g in self.data["games"]) / 5.0
        sf_avg_nps = sum(g["sf19_avg_nps"] for g in self.data["games"]) / 5.0
        kv_avg_d = sum(g["kryvex_avg_depth"] for g in self.data["games"]) / 5.0
        sf_avg_d = sum(g["sf19_avg_depth"] for g in self.data["games"]) / 5.0

        max_bar_w = W - 180
        # Kryvex bar
        d.text((90, ny + 86), f"Kryvex 1.0 (Native Rust)   •   {kv_avg_nps/1e6:.2f}M NPS   •   Avg d{kv_avg_d:.1f}", font=self.f_body_b, fill=VIOLET_BRIGHT)
        d.rounded_rectangle([90, ny + 128, 90 + max_bar_w, ny + 170], radius=14, fill=(14, 12, 26))
        d.rounded_rectangle([90, ny + 128, 90 + int(max_bar_w * p), ny + 170], radius=14, fill=VIOLET)

        # Stockfish bar
        sf_frac = (sf_avg_nps / kv_avg_nps) * p
        d.text((90, ny + 198), f"Stockfish 19 (WASM NNUE)   •   {sf_avg_nps/1e3:.0f}k NPS   •   Avg d{sf_avg_d:.1f}", font=self.f_body_b, fill=EMERALD_BRIGHT)
        d.rounded_rectangle([90, ny + 240, 90 + max_bar_w, ny + 282], radius=14, fill=(14, 12, 26))
        d.rounded_rectangle([90, ny + 240, 90 + int(max_bar_w * sf_frac), ny + 282], radius=14, fill=EMERALD_BRIGHT)

        # Honest verdict card
        vy = 1170
        d.rounded_rectangle([54, vy, W - 54, vy + 365], radius=24, fill=BG_PANEL, outline=GOLD + (210,), width=3)
        d.text((92, vy + 28), "HONEST VERDICT & NEXT MILESTONE", font=self.f_sub, fill=GOLD)
        lines = [
            "Stockfish 19 wins 5 – 0 using its SFNNv16 neural net,",
            "trained on hundreds of billions of positions.",
            "",
            "Kryvex 1.0 — written from scratch in Rust — achieves",
            f"~{kv_avg_nps/sf_avg_nps:.1f}× higher raw NPS, 808 GM book positions,",
            "and pushed SF19 to a 97-move Queen's Gambit battle!",
            "",
            "Next step: Kryvex NNUE v2 (PawnPair + Self-Play).",
        ]
        for idx, line in enumerate(lines):
            col = VIOLET_BRIGHT if idx == 7 else WHITE
            f = self.f_body_b if idx in (3, 7) else self.f_body
            d.text((92, vy + 88 + idx * 31), line, font=f, fill=col)

        # CTA footer
        cta = "DOWNLOAD KRYVEX 1.0 (OPEN SOURCE · MIT)"
        cw = d.textlength(cta, font=self.f_sub)
        d.rounded_rectangle([W // 2 - cw // 2 - 42, 1595, W // 2 + cw // 2 + 42, 1665], radius=34, fill=VIOLET, outline=VIOLET_BRIGHT, width=3)
        d.text((W // 2 - cw // 2, 1612), cta, font=self.f_sub, fill=WHITE)

        repo = "github.com/MinhSangVN/Kryvex-Chess"
        rw = d.textlength(repo, font=self.f_mono)
        d.text((W // 2 - rw // 2, 1705), repo, font=self.f_mono, fill=MUTED)

        return img


def build_timeline(data: Dict) -> Tuple[List[Dict], float]:
    """Plan ~62-second broadcast pacing: intro -> 5 games (G3 featured longer) -> outro."""
    segments: List[Dict] = []
    t = 0.0

    # Intro
    segments.append({"type": "intro", "start": t, "dur": 3.8})
    t += 3.8

    for g in data["games"]:
        # Banner
        segments.append({"type": "banner", "game": g, "start": t, "dur": 1.6})
        t += 1.6

        # Featured Game 3 (97-move marathon) gets slightly slower pacing; others brisk highlight speed
        total_plies = len(g["moves"])
        target_play_s = 14.5 if g["game_no"] == 3 else 7.2
        sec_per_ply = max(0.085, target_play_s / max(1, total_plies))
        segments.append({
            "type": "game",
            "game": g,
            "start": t,
            "dur": total_plies * sec_per_ply + 1.4,
            "sec_per_ply": sec_per_ply,
            "freeze_s": 1.4,
        })
        t += total_plies * sec_per_ply + 1.4

    # Outro
    segments.append({"type": "outro", "start": t, "dur": 6.8})
    t += 6.8
    return segments, t


def main() -> None:
    data = json.loads(MATCH_JSON.read_text(encoding="utf-8"))
    renderer = VideoRenderer(data)
    segments, total_dur = build_timeline(data)
    total_frames = int(total_dur * FPS)
    print(f"Rendering 9:16 video: {W}x{H} @ {FPS}fps, {total_dur:.1f}s ({total_frames} frames) ...")

    # Build audio track first
    audio = AudioBuilder(total_dur)
    audio.add_music_bed(total_dur)
    audio.add_sfx(0.05, audio.sfx_whoosh, gain=0.9)

    for seg in segments:
        if seg["type"] == "banner":
            audio.add_sfx(seg["start"], audio.sfx_whoosh, gain=0.65)
        elif seg["type"] == "game":
            g = seg["game"]
            sp = seg["sec_per_ply"]
            for i, m in enumerate(g["moves"]):
                mt = seg["start"] + i * sp + sp * 0.55
                is_last = i == len(g["moves"]) - 1
                if is_last and g["termination"] == "Checkmate":
                    audio.add_sfx(mt, audio.sfx_mate, gain=0.95)
                elif m["is_check"]:
                    audio.add_sfx(mt, audio.sfx_check, gain=0.65)
                elif m["is_capture"]:
                    audio.add_sfx(mt, audio.sfx_capture, pan=-0.12 if m["side"] == "white" else 0.12, gain=0.72)
                else:
                    audio.add_sfx(mt, audio.sfx_move, pan=-0.10 if m["side"] == "white" else 0.10, gain=0.52)
        elif seg["type"] == "outro":
            audio.add_sfx(seg["start"], audio.sfx_whoosh, gain=0.8)

    audio.write_wav(TEMP_WAV, total_dur)
    print(f"Audio synthesized: {TEMP_WAV} ({TEMP_WAV.stat().st_size // 1024} KB)")

    # Launch ffmpeg encoder
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(TEMP_WAV),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Track running scoreboard as games finish
    score_kv = 0.0
    score_sf = 0.0

    # Pre-build boards for every game
    game_boards: Dict[int, List[chess.Board]] = {}
    for g in data["games"]:
        bl = [chess.Board()]
        b = chess.Board()
        for m in g["moves"]:
            b.push_uci(m["uci"])
            bl.append(b.copy())
        game_boards[g["game_no"]] = bl

    for seg in segments:
        stype = seg["type"]
        n_frames = max(1, int(round(seg["dur"] * FPS)))

        if stype == "intro":
            for fi in range(n_frames):
                img = renderer.render_intro(fi / FPS, seg["dur"]).convert("RGB")
                proc.stdin.write(img.tobytes())

        elif stype == "banner":
            g = seg["game"]
            banner_rgb = renderer.render_game_banner(g, score_kv, score_sf).convert("RGB").tobytes()
            for _ in range(n_frames):
                proc.stdin.write(banner_rgb)

        elif stype == "game":
            g = seg["game"]
            sp = seg["sec_per_ply"]
            moves = g["moves"]
            boards = game_boards[g["game_no"]]
            eval_hist: List[float] = [0.5]
            smooth_eval = 0.5
            last_ply_idx = -1
            freeze_start_t = len(moves) * sp

            for fi in range(n_frames):
                cur_t = fi / FPS
                if cur_t >= freeze_start_t:
                    ply_idx = len(moves) - 1
                    anim_t = 1.0
                    is_freeze = True
                else:
                    ply_f = cur_t / sp
                    ply_idx = min(len(moves) - 1, int(ply_f))
                    # Piece glide occupies first 65% of ply slot
                    anim_t = min(1.0, (ply_f - ply_idx) / 0.65)
                    is_freeze = False

                if ply_idx > last_ply_idx:
                    for k in range(last_ply_idx + 1, ply_idx + 1):
                        mk = moves[k]
                        eval_hist.append(eval_to_white_ratio(mk["score_white_cp"], mk["score_white_mate"]))
                    last_ply_idx = ply_idx

                target_r = eval_hist[-1]
                smooth_eval += (target_r - smooth_eval) * 0.28

                frame = renderer.render_board_frame(
                    game=g,
                    board_before=boards[ply_idx],
                    board_after=boards[ply_idx + 1],
                    move_rec=moves[ply_idx],
                    anim_t=anim_t,
                    eval_ratio=smooth_eval,
                    eval_history=eval_hist,
                    score_kv=score_kv,
                    score_sf=score_sf,
                    recent_moves=moves[: ply_idx + 1],
                    is_game_over_freeze=is_freeze,
                ).convert("RGB")
                proc.stdin.write(frame.tobytes())

            # Update running score after game finishes
            if g["winner"] == "Kryvex 1.0":
                score_kv += 1.0
            elif g["winner"] == "Stockfish 19":
                score_sf += 1.0
            else:
                score_kv += 0.5
                score_sf += 0.5

        elif stype == "outro":
            for fi in range(n_frames):
                img = renderer.render_outro(fi / FPS, seg["dur"]).convert("RGB")
                proc.stdin.write(img.tobytes())

        print(f"  Rendered segment: {stype} ({seg['dur']:.1f}s)", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_out[-1500:]}")

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Saved video: {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
