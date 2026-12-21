#!/usr/bin/env python3
"""
Professional 16:9 Esports Broadcast Video Renderer:
Kryvex 5.0 vs Stockfish 19 — 6-Game Final Boss Showdown

Features:
- Watchable community-friendly move pace (~0.5s book, ~0.88s normal, ~1.25s tactic/check, 2.6s mate hold)
- Smooth cubic-eased piece glide animations on authentic Chess.com green board + neo pieces
- Dual animated Final-Boss fighter cards (Kryvex 5.0 vs Stockfish 19) with live RMS equalizer bars
- Frame-synced mastered English boss dialogue with high-contrast color-coded subtitles
- Live spring-smoothed eval bar, sparkline evaluation graph, telemetry & 6-game scoreboard
- Ducking dark-synth arena music + synthesized wooden chess SFX + sub-bass transitions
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
MATCH_JSON = ROOT / "matches" / "kryvex_v5_vs_sf19_6g.json"
LOGO_PATH = ROOT / "assets" / "kryvex-logo.png"
SF_AVATAR_PATH = Path("/tmp/sf19_boss_avatar.png")
BOARD_PATH = Path("/tmp/chess-assets/boards/green.png")
PIECES_DIR = Path("/tmp/chess-assets/pieces/neo")
VO_DIR = Path("/tmp/vo_boss")
OUT_MP4 = ROOT / "video" / "kryvex_v5_vs_stockfish19_6games.mp4"
TEMP_WAV = Path("/tmp/kryvex_v6_showdown.wav")

OUT_MP4.parent.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720
FPS = 24
SR = 48000

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Palette
BG_DARK = (10, 12, 20)
CARD_BG = (18, 22, 34, 232)
CARD_BORDER = (52, 62, 86, 200)
KV_MAIN = (168, 85, 247)     # electric violet
KV_ACC = (56, 189, 248)      # cyan
SF_MAIN = (239, 68, 68)      # crimson
SF_ACC = (251, 191, 36)      # gold
TEXT_HI = (244, 247, 255)
TEXT_MID = (176, 188, 210)
TEXT_LO = (118, 130, 155)

# Layout geometry (16:9 1280x720)
BOARD_SIZE = 616
SQ = BOARD_SIZE // 8  # 77 px
BOARD_X = 34
BOARD_Y = 54
EVAL_X = BOARD_X + BOARD_SIZE + 14
EVAL_W = 24
PANEL_X = EVAL_X + EVAL_W + 24
PANEL_W = W - PANEL_X - 28  # ~544 px

# Master dialogue script (id -> speaker, subtitle text, trigger)
DIALOGUE_META = {
    "01_intro_kv": ("Kryvex", "Sixty-four squares. No excuses. I am Kryvex 5.0 — pure Rust, zero knowledge, 512-neuron NNUE, 5,000+ opening positions. Six battles vs Stockfish 19. Let us begin."),
    "02_intro_sf": ("Stockfish", "Bold entrance, challenger. I am Stockfish 19. You trained on a million self-play games. I was forged across billions. Survive my depth, and earn my respect."),
    "03_g1_open_kv": ("Kryvex", "Game 1 — Sicilian Najdorf. Fifteen plies deep in book and my center stands tall."),
    "04_g1_mid_sf": ("Stockfish", "You held well until c4. Now watch my queenside avalanche crush your dark squares. Rook to a1. Checkmate."),
    "05_g2_open_sf": ("Stockfish", "Game 2 — Ruy Lopez, Berlin Defense. The legendary endgame wall. Let us see how long yours lasts."),
    "06_g2_end_kv": ("Kryvex", "Fifty-three moves. You promoted a second queen just to deliver c5 mate. Respect. That hurt."),
    "07_g3_open_kv": ("Kryvex", "Game 3 — Queen's Gambit Declined. Depth 17, 1.5M nodes per second. Come and break me."),
    "08_g3_end_sf": ("Stockfish", "Seventy-four moves of pure defiance. Sixty-seven plies dead equal. You fought like a GM... yet Queen to e6 ends it."),
    "09_g4_mid_sf": ("Stockfish", "Game 4 — Nimzo-Indian. Your king looks exposed. Bxh6. Bxg7+. Nh5+. Lights out."),
    "10_g4_end_kv": ("Kryvex", "Twenty-five moves. You tore open the whole kingside and saw mate before I even blinked. Absolute monster."),
    "11_g5_open_kv": ("Kryvex", "Game 5 — Grunfeld Defense. Pushing 1.8 million nodes per second. No backing down now."),
    "12_g5_end_sf": ("Stockfish", "Impressive speed, Kryvex. 61 moves of grit. Yet when my king marches to f3, escape vanishes. Qa1#."),
    "13_g6_open_kv": ("Kryvex", "Final Game — Caro-Kann Classical. Five wars down. One last stand against the king of chess."),
    "14_g6_end_sf": ("Stockfish", "You held thirty plies deep. Now watch h6... Rxg7+. Rg8#. Six to zero."),
    "15_outro_sf": ("Stockfish", "Six games. Six victories. Yet hear me, Kryvex: surviving 74 moves against me from pure Rust and zero knowledge is no small feat. Keep climbing."),
    "16_outro_kv": ("Kryvex", "Six-zero today... but you felt me pushing deeper every game. King-bucketed NNUE. Millions more positions. I will be back for that crown. Thanks for watching!"),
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
    lines: List[str] = []
    cur = ""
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
    """Decode MP3 to stereo float32 (N, 2) at SR Hz + per-video-frame RMS envelope."""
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
    rms = np.clip(rms / peak, 0.0, 1.0)
    return arr, rms


def synth_sfx(kind: str) -> np.ndarray:
    """Crisp wooden chess SFX & cinematic hits (stereo float32 at SR)."""
    if kind == "move":
        dur = 0.085
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        env = np.exp(-t * 58.0)
        sig = 0.55 * np.sin(2 * np.pi * 240 * t * np.exp(-t * 8)) + 0.25 * np.sin(2 * np.pi * 520 * t)
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 0.14, len(t)) * np.exp(-t * 95.0)
        mono = (sig * env + noise) * 0.42
    elif kind == "capture":
        dur = 0.14
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        env = np.exp(-t * 36.0)
        sig = 0.65 * np.sin(2 * np.pi * 170 * t * np.exp(-t * 6)) + 0.35 * np.sin(2 * np.pi * 430 * t)
        rng = np.random.default_rng(13)
        noise = rng.normal(0, 0.32, len(t)) * np.exp(-t * 65.0)
        mono = (sig * env + noise) * 0.56
    elif kind == "check":
        dur = 0.26
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        env = np.exp(-t * 14.0)
        mono = (0.5 * np.sin(2 * np.pi * 660 * t) + 0.3 * np.sin(2 * np.pi * 990 * t)) * env * 0.28
    elif kind == "mate":
        dur = 1.25
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        boom = np.sin(2 * np.pi * (88 * np.exp(-t * 2.2) + 34) * t) * np.exp(-t * 2.6)
        chord = (
            np.sin(2 * np.pi * 146.8 * t)
            + 0.6 * np.sin(2 * np.pi * 220.0 * t)
            + 0.4 * np.sin(2 * np.pi * 261.6 * t)
        ) * np.exp(-t * 2.1) * 0.22
        mono = (boom * 0.55 + chord) * 0.72
    elif kind == "boom":
        dur = 0.9
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        mono = np.sin(2 * np.pi * (78 * np.exp(-t * 3.0) + 32) * t) * np.exp(-t * 3.4) * 0.45
    else:
        mono = np.zeros(1, dtype=np.float32)
    return np.stack([mono, mono], axis=1).astype(np.float32)


def build_background_bed(total_samples: int) -> np.ndarray:
    """Subtle dark cinematic esports arena pulse bed (stereo float32)."""
    t = np.arange(total_samples, dtype=np.float32) / SR
    # D minor dark atmospheric drone
    drone = (
        0.35 * np.sin(2 * np.pi * 36.71 * t)
        + 0.22 * np.sin(2 * np.pi * 55.0 * t)
        + 0.14 * np.sin(2 * np.pi * 73.42 * t)
    )
    # Slow breathing LFO + subtle 110 BPM pulse
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * t)
    pulse = np.maximum(0.0, np.sin(2 * np.pi * (110.0 / 60.0) * t)) ** 6
    bass_pulse = np.sin(2 * np.pi * 55.0 * t) * pulse * 0.14
    mono = (drone * lfo * 0.14 + bass_pulse) * 0.36
    # Subtle stereo shimmer
    shimmer = 0.04 * np.sin(2 * np.pi * 110.0 * t + 0.4) * np.sin(2 * np.pi * 0.19 * t)
    return np.stack([mono + shimmer, mono - shimmer], axis=1).astype(np.float32)


def make_sf_fallback_avatar(size: int) -> Image.Image:
    """Menacing dark metallic crimson & gold cyber-boss crest for Stockfish 19."""
    img = Image.new("RGBA", (size, size), (10, 8, 12, 255))
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = size / 2.0, size / 2.0
    s = size / 200.0
    # Radial obsidian-to-crimson forge glow
    for r in range(int(size // 2), 0, -2):
        ratio = r / (size / 2)
        cr = int(135 * (1 - ratio) ** 1.6 + 10)
        cg = int(20 * (1 - ratio) ** 2.0 + 8)
        cb = int(26 * (1 - ratio) ** 1.8 + 12)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(cr, cg, cb, 255))

    # Subtle diagonal brushed-metal tech arcs
    for rad, alpha in [(86 * s, 90), (74 * s, 55)]:
        d.arc((cx - rad, cy - rad, cx + rad, cy + rad), 205, 335, fill=(251, 191, 36, alpha), width=max(1, int(2 * s)))
        d.arc((cx - rad, cy - rad, cx + rad, cy + rad), 25, 155, fill=(239, 68, 68, alpha), width=max(1, int(2 * s)))

    # Outer angular armored shield silhouette
    outer_shield = [
        (cx, cy - 68 * s),
        (cx + 50 * s, cy - 42 * s),
        (cx + 58 * s, cy + 8 * s),
        (cx + 28 * s, cy + 54 * s),
        (cx, cy + 72 * s),
        (cx - 28 * s, cy + 54 * s),
        (cx - 58 * s, cy + 8 * s),
        (cx - 50 * s, cy - 42 * s),
    ]
    d.polygon(outer_shield, fill=(26, 22, 28, 255), outline=(251, 191, 36, 235))
    # Inner metallic beveled plates (left dark, right lit for 3D depth)
    left_plate = [
        (cx, cy - 58 * s), (cx - 42 * s, cy - 35 * s), (cx - 48 * s, cy + 6 * s),
        (cx - 22 * s, cy + 46 * s), (cx, cy + 60 * s),
    ]
    right_plate = [
        (cx, cy - 58 * s), (cx + 42 * s, cy - 35 * s), (cx + 48 * s, cy + 6 * s),
        (cx + 22 * s, cy + 46 * s), (cx, cy + 60 * s),
    ]
    d.polygon(left_plate, fill=(38, 18, 24, 255))
    d.polygon(right_plate, fill=(78, 22, 28, 255))

    # Sharp metallic crown blades
    crown_pts = [
        (cx, cy - 52 * s),
        (cx + 16 * s, cy - 16 * s),
        (cx + 38 * s, cy - 30 * s),
        (cx + 30 * s, cy + 4 * s),
        (cx - 30 * s, cy + 4 * s),
        (cx - 38 * s, cy - 30 * s),
        (cx - 16 * s, cy - 16 * s),
    ]
    d.polygon(crown_pts, fill=(195, 34, 42, 255), outline=(251, 191, 36, 245))
    # Inner gold ridge highlight
    d.line((cx, cy - 50 * s, cx, cy + 40 * s), fill=(251, 191, 36, 200), width=max(1, int(2 * s)))

    # Menacing glowing visor slits (angled robotic boss eyes — zero cartoon!)
    visor_l = [(cx - 32 * s, cy + 8 * s), (cx - 8 * s, cy + 16 * s), (cx - 12 * s, cy + 23 * s), (cx - 29 * s, cy + 16 * s)]
    visor_r = [(cx + 32 * s, cy + 8 * s), (cx + 8 * s, cy + 16 * s), (cx + 12 * s, cy + 23 * s), (cx + 29 * s, cy + 16 * s)]
    d.polygon(visor_l, fill=(255, 228, 130, 255))
    d.polygon(visor_r, fill=(255, 228, 130, 255))

    # Crisp angular jaw/crest chevron ("19" tier bar)
    jaw = [(cx - 24 * s, cy + 32 * s), (cx, cy + 44 * s), (cx + 24 * s, cy + 32 * s), (cx + 18 * s, cy + 28 * s), (cx, cy + 36 * s), (cx - 18 * s, cy + 28 * s)]
    d.polygon(jaw, fill=(251, 191, 36, 245))

    # Outer forge rim
    d.ellipse((3, 3, size - 4, size - 4), outline=(239, 68, 68, 220), width=max(2, int(4 * s)))
    return img


def make_circle_avatar(img: Image.Image, size: int) -> Image.Image:
    im = img.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    return out


class Renderer:
    def __init__(self, match_data: dict):
        self.match = match_data
        self.board_img = Image.open(BOARD_PATH).convert("RGBA").resize((BOARD_SIZE, BOARD_SIZE), Image.Resampling.LANCZOS)
        self.pieces: Dict[str, Image.Image] = {}
        map_p = {"P": "wp", "N": "wn", "B": "wb", "R": "wr", "Q": "wq", "K": "wk",
                 "p": "bp", "n": "bn", "b": "bb", "r": "br", "q": "bq", "k": "bk"}
        for sym, fname in map_p.items():
            self.pieces[sym] = Image.open(PIECES_DIR / f"{fname}.png").convert("RGBA").resize((SQ, SQ), Image.Resampling.LANCZOS)

        self.kv_avatar = make_circle_avatar(Image.open(LOGO_PATH), 78)
        if SF_AVATAR_PATH.exists():
            self.sf_avatar = make_circle_avatar(Image.open(SF_AVATAR_PATH), 78)
        else:
            self.sf_avatar = make_circle_avatar(make_sf_fallback_avatar(160), 78)
        self.kv_avatar_lg = make_circle_avatar(Image.open(LOGO_PATH), 186)
        self.sf_avatar_lg = make_circle_avatar(
            Image.open(SF_AVATAR_PATH) if SF_AVATAR_PATH.exists() else make_sf_fallback_avatar(260), 186
        )

        # Fonts
        self.f_title = load_font(FONT_BOLD, 40)
        self.f_sub = load_font(FONT_BOLD, 22)
        self.f_h1 = load_font(FONT_BOLD, 20)
        self.f_h2 = load_font(FONT_BOLD, 16)
        self.f_body = load_font(FONT_REG, 15)
        self.f_body_b = load_font(FONT_BOLD, 15)
        self.f_sm = load_font(FONT_REG, 13)
        self.f_sm_b = load_font(FONT_BOLD, 13)
        self.f_mono = load_font(FONT_MONO, 15)
        self.f_mono_lg = load_font(FONT_MONO, 24)
        self.f_coord = load_font(FONT_BOLD, 11)

        # Precompute atmospheric background
        self.bg = self._build_bg()

    def _build_bg(self) -> Image.Image:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        # Violet/cyan glow bottom-left, crimson/gold glow top-right
        d1 = np.sqrt((xx - 160) ** 2 + (yy - 640) ** 2)
        d2 = np.sqrt((xx - 1140) ** 2 + (yy - 110) ** 2)
        g1 = np.exp(-(d1 / 520.0) ** 2)
        g2 = np.exp(-(d2 / 480.0) ** 2)
        r = np.clip(BG_DARK[0] + g1 * 34 + g2 * 52, 0, 255)
        g = np.clip(BG_DARK[1] + g1 * 18 + g2 * 12, 0, 255)
        b = np.clip(BG_DARK[2] + g1 * 56 + g2 * 18, 0, 255)
        arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
        bg = Image.fromarray(arr, "RGB").convert("RGBA")
        # Subtle grid texture
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for gx in range(0, W, 64):
            d.line((gx, 0, gx, H), fill=(255, 255, 255, 6), width=1)
        for gy in range(0, H, 64):
            d.line((0, gy, W, gy), fill=(255, 255, 255, 6), width=1)
        return Image.alpha_composite(bg, ov)

    def _sq_xy(self, sq: int, flip: bool) -> Tuple[int, int]:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        if flip:
            col, row = 7 - f, r
        else:
            col, row = f, 7 - r
        return BOARD_X + col * SQ, BOARD_Y + row * SQ

    def draw_board_state(
        self,
        frame: Image.Image,
        fen_before: str,
        fen_after: str,
        uci: Optional[str],
        anim_t: float,
        flip: bool,
        is_check: bool,
        is_mate: bool,
    ):
        d = ImageDraw.Draw(frame, "RGBA")
        # Board shadow & crisp bezel
        d.rounded_rectangle((BOARD_X - 8, BOARD_Y - 8, BOARD_X + BOARD_SIZE + 8, BOARD_Y + BOARD_SIZE + 8), radius=12, fill=(0, 0, 0, 140), outline=(72, 86, 114, 190), width=2)
        frame.alpha_composite(self.board_img, (BOARD_X, BOARD_Y))

        # Highlight last move
        from_sq = to_sq = None
        if uci and len(uci) >= 4:
            mv = chess.Move.from_uci(uci)
            from_sq, to_sq = mv.from_square, mv.to_square
            for s, alpha in ((from_sq, 105), (to_sq, 140)):
                x, y = self._sq_xy(s, flip)
                d.rectangle((x, y, x + SQ, y + SQ), fill=(250, 204, 21, alpha))

        # Check / Mate glowing red king square
        board_after = chess.Board(fen_after)
        if is_check or is_mate:
            ksq = board_after.king(board_after.turn)
            if ksq is not None:
                x, y = self._sq_xy(ksq, flip)
                d.rectangle((x, y, x + SQ, y + SQ), fill=(239, 68, 68, 195 if is_mate else 155))

        # Coordinates
        files = "hgfedcba" if flip else "abcdefgh"
        ranks = "12345678" if flip else "87654321"
        for i in range(8):
            col_txt = (235, 240, 224, 210) if i % 2 == 0 else (90, 120, 74, 220)
            d.text((BOARD_X + i * SQ + SQ - 11, BOARD_Y + BOARD_SIZE - 15), files[i], font=self.f_coord, fill=col_txt)
            col_rk = (90, 120, 74, 220) if i % 2 == 0 else (235, 240, 224, 210)
            d.text((BOARD_X + 4, BOARD_Y + i * SQ + 3), ranks[i], font=self.f_coord, fill=col_rk)

        # Draw pieces (with smooth glide for moving piece)
        if uci and anim_t < 1.0 and from_sq is not None and to_sq is not None:
            b0 = chess.Board(fen_before)
            t = ease_out_cubic(anim_t)
            moving_sym = None
            for sq in chess.SQUARES:
                p = b0.piece_at(sq)
                if p is None:
                    continue
                if sq == from_sq:
                    moving_sym = p.symbol()
                    continue
                if sq == to_sq and t > 0.72:
                    continue
                x, y = self._sq_xy(sq, flip)
                frame.alpha_composite(self.pieces[p.symbol()], (x, y))
            if moving_sym:
                x0, y0 = self._sq_xy(from_sq, flip)
                x1, y1 = self._sq_xy(to_sq, flip)
                mx = int(x0 + (x1 - x0) * t)
                my = int(y0 + (y1 - y0) * t)
                frame.alpha_composite(self.pieces[moving_sym], (mx, my))
        else:
            for sq in chess.SQUARES:
                p = board_after.piece_at(sq)
                if p is None:
                    continue
                x, y = self._sq_xy(sq, flip)
                frame.alpha_composite(self.pieces[p.symbol()], (x, y))

    def draw_eval_bar(self, frame: Image.Image, white_ratio: float, cp: int, mate: Optional[int], flip: bool):
        d = ImageDraw.Draw(frame, "RGBA")
        y0, y1 = BOARD_Y, BOARD_Y + BOARD_SIZE
        d.rounded_rectangle((EVAL_X - 2, y0 - 2, EVAL_X + EVAL_W + 2, y1 + 2), radius=6, fill=(24, 28, 40, 255), outline=(72, 86, 114, 200), width=1)
        white_h = int(round(BOARD_SIZE * max(0.02, min(0.98, white_ratio))))
        if not flip:
            # White on bottom
            d.rectangle((EVAL_X, y0, EVAL_X + EVAL_W, y1 - white_h), fill=(26, 28, 36, 255))
            d.rectangle((EVAL_X, y1 - white_h, EVAL_X + EVAL_W, y1), fill=(238, 242, 248, 255))
        else:
            # Black bottom (flipped)
            d.rectangle((EVAL_X, y0, EVAL_X + EVAL_W, y0 + white_h), fill=(238, 242, 248, 255))
            d.rectangle((EVAL_X, y0 + white_h, EVAL_X + EVAL_W, y1), fill=(26, 28, 36, 255))
        d.line((EVAL_X, y0 + BOARD_SIZE // 2, EVAL_X + EVAL_W, y0 + BOARD_SIZE // 2), fill=(168, 85, 247, 170), width=2)
        lbl = format_eval(cp, mate)
        tw = d.textlength(lbl, font=self.f_coord)
        d.text((EVAL_X + EVAL_W / 2 - tw / 2, y0 - 22), lbl, font=self.f_coord, fill=TEXT_HI)

    def draw_eq_bars(self, d: ImageDraw.ImageDraw, x: int, y: int, level: float, color: Tuple[int, int, int], active: bool):
        weights = [0.55, 0.9, 0.72, 1.0, 0.85, 0.65, 0.45]
        for i, w in enumerate(weights):
            h = 4 + int((level * 22 * w) if active else 2)
            bx = x + i * 7
            by = y + 26 - h
            d.rounded_rectangle((bx, by, bx + 4, y + 26), radius=2, fill=(*color, 240 if active else 80))

    def draw_panel(
        self,
        frame: Image.Image,
        g: dict,
        mv: dict,
        kv_score: float,
        sf_score: float,
        game_idx: int,
        eval_history: List[float],
        speaker: Optional[str],
        subtitle: Optional[str],
        rms: float,
    ):
        d = ImageDraw.Draw(frame, "RGBA")
        px, pw = PANEL_X, PANEL_W

        # Top Match Bar
        d.rounded_rectangle((px, 24, px + pw, 72), radius=10, fill=CARD_BG, outline=CARD_BORDER, width=1)
        d.text((px + 14, 34), f"GAME {g['game']}/6  •  {g['opening'][:30]}", font=self.f_sm_b, fill=TEXT_HI)
        score_txt = f"{kv_score:.1f} - {sf_score:.1f}"
        sw = d.textlength(score_txt, font=self.f_mono)
        d.text((px + pw - sw - 14, 37), score_txt, font=self.f_mono, fill=SF_ACC)
        # Mini round pills
        for i in range(6):
            rx = px + 14 + i * 24
            ry = 58
            col = (50, 58, 76, 220)
            if i < game_idx:
                col = SF_MAIN
            elif i == game_idx:
                col = KV_ACC
            d.rounded_rectangle((rx, ry, rx + 18, ry + 5), radius=2, fill=col)

        # Dual Final-Boss Fighter Cards
        cw = (pw - 14) // 2
        cy, ch = 88, 174
        for idx, (name, tag, sub, color, acc, av, side_is_white, is_kv) in enumerate([
            ("KRYVEX 5.0", "PURE RUST • HL=512", "AVX-512 • 5.2K Book", KV_MAIN, KV_ACC, self.kv_avatar, g["kryvex_color"] == "White", True),
            ("STOCKFISH 19", "SFNNv16 • FULL", "WASM • 64MB Hash", SF_MAIN, SF_ACC, self.sf_avatar, g["kryvex_color"] == "Black", False),
        ]):
            cx = px + idx * (cw + 14)
            speaking = (speaker == ("Kryvex" if is_kv else "Stockfish"))
            bd_col = (*color, 255) if speaking else CARD_BORDER
            bd_w = 3 if speaking else 1
            if speaking:
                d.rounded_rectangle((cx - 4, cy - 4, cx + cw + 4, cy + ch + 4), radius=15, fill=(*color, 45))
            d.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=12, fill=CARD_BG, outline=bd_col, width=bd_w)
            # Side indicator bar
            d.rounded_rectangle((cx + 10, cy + 10, cx + 16, cy + ch - 10), radius=3, fill=(240, 244, 250) if side_is_white else (40, 44, 58), outline=(140, 150, 170), width=1)
            frame.alpha_composite(av, (cx + 26, cy + 16))
            d.text((cx + 114, cy + 20), name, font=self.f_h2, fill=acc if speaking else TEXT_HI)
            d.text((cx + 114, cy + 44), tag, font=self.f_coord, fill=color)
            d.text((cx + 114, cy + 62), sub, font=self.f_coord, fill=TEXT_LO)
            # Telemetry
            dep = g["kv_avg_depth"] if is_kv else g["sf_avg_depth"]
            nps = g["kv_avg_nps"] if is_kv else g["sf_avg_nps"]
            if mv.get("mover") == ("Kryvex" if is_kv else "Stockfish") and mv.get("depth", 0) > 0:
                dep = mv["depth"]
                nps = mv["nps"]
            nps_s = f"{nps / 1e6:.2f}M" if nps >= 1e6 else f"{nps // 1000}k"
            d.text((cx + 26, cy + 106), f"DEPTH  {dep}", font=self.f_mono, fill=TEXT_HI)
            d.text((cx + 26, cy + 128), f"SPEED  {nps_s} NPS", font=self.f_sm, fill=TEXT_MID)
            self.draw_eq_bars(d, cx + cw - 62, cy + 126, rms, acc, speaking)
            # Piece color label
            d.text((cx + 26, cy + 150), "WHITE" if side_is_white else "BLACK", font=self.f_coord, fill=TEXT_LO)

        # Live Boss Dialogue Subtitle Box
        sy, sh = 278, 128
        if speaker and subtitle:
            sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
            sa = KV_ACC if speaker == "Kryvex" else SF_ACC
            d.rounded_rectangle((px, sy, px + pw, sy + sh), radius=12, fill=(14, 16, 26, 245), outline=(*sc, 230), width=2)
            d.rounded_rectangle((px + 12, sy + 11, px + 118, sy + 33), radius=6, fill=(*sc, 220))
            d.text((px + 20, sy + 14), f"{speaker.upper()}", font=self.f_coord, fill=(255, 255, 255))
            lines = wrap_text(d, f"“{subtitle}”", self.f_body_b, pw - 32)
            for li, ln in enumerate(lines[:3]):
                d.text((px + 16, sy + 44 + li * 24), ln, font=self.f_body_b, fill=TEXT_HI if speaker == "Kryvex" else (255, 244, 220))
            # Speaking bar
            bar_w = int((pw - 32) * min(1.0, 0.25 + rms * 0.75))
            d.rounded_rectangle((px + 16, sy + sh - 12, px + 16 + bar_w, sy + sh - 7), radius=2, fill=sa)
        else:
            d.rounded_rectangle((px, sy, px + pw, sy + sh), radius=12, fill=(16, 20, 30, 190), outline=CARD_BORDER, width=1)
            d.text((px + 18, sy + 18), "LIVE POSITION ANALYSIS", font=self.f_coord, fill=TEXT_LO)
            m_num = (mv["ply"] + 1) // 2
            side_dot = "." if mv["ply"] % 2 == 1 else "..."
            d.text((px + 18, sy + 42), f"{m_num}{side_dot} {mv['san']}", font=self.f_mono_lg, fill=TEXT_HI)
            # Badge
            badge = None
            bcol = (60, 74, 100)
            if mv.get("mate"): badge, bcol = "CHECKMATE", (220, 38, 38)
            elif mv.get("check"): badge, bcol = "CHECK!", (234, 88, 12)
            elif mv.get("book"): badge, bcol = "THEORY BOOK", (56, 130, 200)
            elif mv.get("castle"): badge, bcol = "CASTLING", (124, 58, 237)
            elif mv.get("capture"): badge, bcol = "CAPTURE", (180, 120, 20)
            if badge:
                bw = int(d.textlength(badge, font=self.f_coord)) + 18
                d.rounded_rectangle((px + pw - bw - 18, sy + 44, px + pw - 18, sy + 68), radius=6, fill=bcol)
                d.text((px + pw - bw - 9, sy + 49), badge, font=self.f_coord, fill=(255, 255, 255))
            d.text((px + 18, sy + 86), f"Mover: {mv['mover']}   •   Eval (White): {format_eval(mv['eval_w'], mv.get('mate_w'))}   •   Ply {mv['ply']}/{g['plies']}", font=self.f_sm, fill=TEXT_MID)

        # Eval Sparkline Graph
        gy, gh = 422, 178
        d.rounded_rectangle((px, gy, px + pw, gy + gh), radius=12, fill=CARD_BG, outline=CARD_BORDER, width=1)
        d.text((px + 16, gy + 12), "EVALUATION TIMELINE  (White ↑ / Black ↓)", font=self.f_coord, fill=TEXT_LO)
        gx0, gx1 = px + 18, px + pw - 18
        gy0, gy1 = gy + 38, gy + gh - 20
        mid_y = (gy0 + gy1) // 2
        d.rectangle((gx0, gy0, gx1, gy1), fill=(12, 14, 22, 230))
        d.line((gx0, mid_y, gx1, mid_y), fill=(100, 116, 139, 140), width=1)
        if len(eval_history) >= 2:
            pts = []
            span = max(len(eval_history) - 1, 20)
            for i, r in enumerate(eval_history):
                xx = gx0 + int((i / span) * (gx1 - gx0))
                yy = gy1 - int(r * (gy1 - gy0))
                pts.append((xx, yy))
            # Area fill
            poly = [(gx0, mid_y)] + pts + [(pts[-1][0], mid_y)]
            d.polygon(poly, fill=(168, 85, 247, 55))
            d.line(pts, fill=KV_ACC, width=3)
            lx, ly = pts[-1]
            d.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill=SF_ACC, outline=(255, 255, 255), width=1)

        # Footer credit & info bar
        fy = 616
        d.rounded_rectangle((px, fy, px + pw, 670), radius=10, fill=(14, 18, 28, 210), outline=CARD_BORDER, width=1)
        d.text((px + 16, fy + 10), "KRYVEX 5.0  •  5,218-POS LICHESS CC0 + GM BOOK  •  500ms / MOVE", font=self.f_coord, fill=TEXT_MID)
        d.text((px + 16, fy + 30), "Real unedited games vs Stockfish 19 (stockfish@19.0.2 WASM SFNNv16)", font=self.f_coord, fill=TEXT_LO)

    def draw_intro_frame(self, speaker: Optional[str], subtitle: Optional[str], rms: float, t_norm: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        d.text((W // 2 - d.textlength("FINAL BOSS SHOWDOWN", font=self.f_sub) // 2, 46), "FINAL BOSS SHOWDOWN", font=self.f_sub, fill=SF_ACC)
        d.text((W // 2 - d.textlength("KRYVEX 5.0  VS  STOCKFISH 19", font=self.f_title) // 2, 82), "KRYVEX 5.0  VS  STOCKFISH 19", font=self.f_title, fill=TEXT_HI)
        d.text((W // 2 - d.textlength("6 UNEDITED GAMES  •  DUAL AI VOICE COMMENTARY  •  500ms/MOVE", font=self.f_h2) // 2, 138), "6 UNEDITED GAMES  •  DUAL AI VOICE COMMENTARY  •  500ms/MOVE", font=self.f_h2, fill=TEXT_MID)

        # Faceoff avatars
        kx, ky = 220, 210
        sx, sy = W - 220 - 186, 210
        for cx, cy, av, name, spec, col, acc, spk in [
            (kx, ky, self.kv_avatar_lg, "KRYVEX 5.0", "Pure Rust • 512-Neuron NNUE", KV_MAIN, KV_ACC, speaker == "Kryvex"),
            (sx, sy, self.sf_avatar_lg, "STOCKFISH 19", "SFNNv16 • Full Strength", SF_MAIN, SF_ACC, speaker == "Stockfish"),
        ]:
            if spk:
                d.ellipse((cx - 12, cy - 12, cx + 198, cy + 198), fill=(*col, 70))
            d.ellipse((cx - 4, cy - 4, cx + 190, cy + 190), outline=acc if spk else col, width=5 if spk else 2)
            frame.alpha_composite(av, (cx, cy))
            nw = d.textlength(name, font=self.f_sub)
            d.text((cx + 93 - nw // 2, cy + 204), name, font=self.f_sub, fill=TEXT_HI)
            sw = d.textlength(spec, font=self.f_sm)
            d.text((cx + 93 - sw // 2, cy + 236), spec, font=self.f_sm, fill=acc)
            if spk:
                self.draw_eq_bars(d, cx + 68, cy + 260, rms, acc, True)

        vs_w = d.textlength("VS", font=self.f_title)
        d.text((W // 2 - vs_w // 2, 286), "VS", font=self.f_title, fill=SF_ACC)

        # Subtitle glass card
        if speaker and subtitle:
            sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
            d.rounded_rectangle((110, 526, W - 110, 666), radius=14, fill=(14, 16, 26, 244), outline=(*sc, 235), width=2)
            d.rounded_rectangle((132, 540, 240, 564), radius=6, fill=(*sc, 225))
            d.text((146, 544), speaker.upper(), font=self.f_coord, fill=(255, 255, 255))
            lines = wrap_text(d, f"“{subtitle}”", self.f_h1, W - 270)
            for li, ln in enumerate(lines[:3]):
                d.text((134, 574 + li * 28), ln, font=self.f_h1, fill=TEXT_HI)
        return frame

    def draw_game_card(self, g: dict, kv_score: float, sf_score: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        tag = f"GAME {g['game']} OF 6"
        d.text((W // 2 - d.textlength(tag, font=self.f_sub) // 2, 160), tag, font=self.f_sub, fill=KV_ACC)
        d.text((W // 2 - d.textlength(g["opening"], font=self.f_title) // 2, 212), g["opening"], font=self.f_title, fill=TEXT_HI)
        matchup = f"WHITE: {g['white'].upper()}    •    BLACK: {g['black'].upper()}"
        d.text((W // 2 - d.textlength(matchup, font=self.f_h1) // 2, 286), matchup, font=self.f_h1, fill=TEXT_MID)
        sc = f"MATCH SCORE:  KRYVEX {kv_score:.1f}  —  {sf_score:.1f} STOCKFISH 19"
        d.rounded_rectangle((W // 2 - 290, 360, W // 2 + 290, 424), radius=12, fill=CARD_BG, outline=SF_ACC, width=2)
        d.text((W // 2 - d.textlength(sc, font=self.f_h1) // 2, 381), sc, font=self.f_h1, fill=SF_ACC)
        return frame

    def draw_outro_frame(self, speaker: Optional[str], subtitle: Optional[str], rms: float) -> Image.Image:
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        d.text((W // 2 - d.textlength("FINAL RESULT  •  6-GAME MATCH", font=self.f_sub) // 2, 36), "FINAL RESULT  •  6-GAME MATCH", font=self.f_sub, fill=SF_ACC)
        sc_big = f"KRYVEX 5.0   {self.match['score']['kryvex_pts']:.1f} — {self.match['score']['sf19_pts']:.1f}   STOCKFISH 19"
        d.text((W // 2 - d.textlength(sc_big, font=self.f_title) // 2, 74), sc_big, font=self.f_title, fill=TEXT_HI)

        # Recap table
        ty = 148
        d.rounded_rectangle((90, ty, W - 90, ty + 332), radius=12, fill=CARD_BG, outline=CARD_BORDER, width=1)
        headers = ["GAME", "WHITE", "BLACK", "OPENING", "MOVES", "BALANCED", "KV DEPTH/NPS", "RESULT"]
        xs = [114, 182, 314, 446, 720, 800, 916, 1084]
        for x, h in zip(xs, headers):
            d.text((x, ty + 14), h, font=self.f_coord, fill=TEXT_LO)
        d.line((108, ty + 36, W - 108, ty + 36), fill=(60, 72, 96), width=1)
        for i, g in enumerate(self.match["games"]):
            ry = ty + 48 + i * 44
            nps_s = f"{g['kv_avg_nps'] / 1e6:.2f}M"
            vals = [
                f"G{g['game']}", g["white"].replace(" 5.0", ""), g["black"].replace(" 5.0", ""),
                g["opening"][:30], f"{g['moves_count']}m", f"{g['balanced_plies']}/{g['plies']}",
                f"d{g['kv_avg_depth']} @ {nps_s}", g["result"],
            ]
            for j, (x, v) in enumerate(zip(xs, vals)):
                col = SF_ACC if j == 7 else (KV_ACC if j == 6 else TEXT_HI)
                d.text((x, ry), v, font=self.f_sm_b if j in (0, 7) else self.f_sm, fill=col)

        if speaker and subtitle:
            sc = KV_MAIN if speaker == "Kryvex" else SF_MAIN
            sa = KV_ACC if speaker == "Kryvex" else SF_ACC
            d.rounded_rectangle((90, 514, W - 90, 668), radius=14, fill=(14, 16, 26, 246), outline=(*sc, 235), width=2)
            d.rounded_rectangle((114, 528, 224, 552), radius=6, fill=(*sc, 225))
            d.text((128, 532), speaker.upper(), font=self.f_coord, fill=(255, 255, 255))
            self.draw_eq_bars(d, W - 166, 524, rms, sa, True)
            lines = wrap_text(d, f"“{subtitle}”", self.f_h1, W - 240)
            for li, ln in enumerate(lines[:3]):
                d.text((116, 566 + li * 28), ln, font=self.f_h1, fill=TEXT_HI)
        return frame


def main():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    match = json.loads(MATCH_JSON.read_text())
    r = Renderer(match)

    print("Loading mastered final-boss voice clips...", flush=True)
    vo: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for vid in DIALOGUE_META:
        p = VO_DIR / f"{vid}.mp3"
        if p.exists():
            vo[vid] = load_audio_pcm(ff, p)
        else:
            raise FileNotFoundError(f"Missing voice clip: {p}")

    sfx = {k: synth_sfx(k) for k in ("move", "capture", "check", "mate", "boom")}

    # Build timeline of segments (video frames + audio events)
    segments = []  # list of dicts
    audio_events: List[Tuple[int, np.ndarray, float]] = []  # (start_frame, pcm, vol)
    voice_intervals: List[Tuple[int, int]] = []  # for ducking
    cur_frame = 0

    def add_vo(vid: str, pad_after_s: float = 0.35) -> int:
        nonlocal cur_frame
        pcm, rms = vo[vid]
        nf = int(math.ceil(len(pcm) / (SR / FPS))) + int(pad_after_s * FPS)
        audio_events.append((cur_frame, pcm, 1.0))
        voice_intervals.append((cur_frame, cur_frame + nf))
        return nf

    # 1. Intro faceoff
    for vid in ("01_intro_kv", "02_intro_sf"):
        sp, sub = DIALOGUE_META[vid]
        pcm, rms = vo[vid]
        nf = int(math.ceil(len(pcm) / (SR / FPS))) + 10
        audio_events.append((cur_frame, pcm, 1.0))
        if vid == "01_intro_kv":
            audio_events.append((cur_frame, sfx["boom"], 0.55))
        voice_intervals.append((cur_frame, cur_frame + nf))
        segments.append({"kind": "intro", "frames": nf, "speaker": sp, "sub": sub, "rms": rms})
        cur_frame += nf

    # Opening / swing / end VO triggers per game
    game_vo_map = {
        1: {"open": "03_g1_open_kv", "end": "04_g1_mid_sf"},
        2: {"open": "05_g2_open_sf", "end": "06_g2_end_kv"},
        3: {"open": "07_g3_open_kv", "end": "08_g3_end_sf"},
        4: {"open": None,            "swing": "09_g4_mid_sf", "end": "10_g4_end_kv"},
        5: {"open": "11_g5_open_kv", "end": "12_g5_end_sf"},
        6: {"open": "13_g6_open_kv", "end": "14_g6_end_sf"},
    }

    kv_score = 0.0
    sf_score = 0.0

    for g_idx, g in enumerate(match["games"]):
        # Game title card (2.2s)
        card_f = int(2.2 * FPS)
        audio_events.append((cur_frame, sfx["boom"], 0.45))
        segments.append({"kind": "card", "g": g, "kv_score": kv_score, "sf_score": sf_score, "frames": card_f})
        cur_frame += card_f

        gvo = game_vo_map[g["game"]]
        active_vo = None  # (speaker, sub, rms, end_frame, start_frame)
        eval_hist: List[float] = []
        smooth_ratio = 0.52

        def trigger_vo(vid: str):
            nonlocal active_vo
            sp, sub = DIALOGUE_META[vid]
            pcm, rms = vo[vid]
            nf = int(math.ceil(len(pcm) / (SR / FPS))) + 6
            audio_events.append((cur_frame, pcm, 1.0))
            voice_intervals.append((cur_frame, cur_frame + nf))
            active_vo = (sp, sub, rms, cur_frame + nf, cur_frame)

        # Play moves at comfortable watchable community cadence
        swing_ply = g.get("biggest_swing_ply", 0)
        for m_i, mv in enumerate(g["moves"]):
            if m_i == 0 and gvo.get("open"):
                trigger_vo(gvo["open"])
            if gvo.get("swing") and mv["ply"] == max(1, swing_ply - 2):
                trigger_vo(gvo["swing"])

            # Move pacing: easy to follow visually!
            if mv.get("mate"):
                dur_s = 2.1
            elif mv.get("book"):
                dur_s = 0.38
            elif mv.get("check") or mv.get("capture"):
                dur_s = 0.72
            else:
                dur_s = 0.54
            # Keep G3 (148 plies) & G5 (122 plies) snappy-smooth while still super readable
            if g["plies"] > 110 and not mv.get("book") and not mv.get("mate") and not mv.get("check"):
                dur_s = 0.44

            n_f = max(6, int(round(dur_s * FPS)))
            # Audio SFX at start of move
            if mv.get("mate"):
                audio_events.append((cur_frame, sfx["mate"], 0.65))
            elif mv.get("check"):
                audio_events.append((cur_frame, sfx["check"], 0.5))
            elif mv.get("capture"):
                audio_events.append((cur_frame, sfx["capture"], 0.42))
            else:
                audio_events.append((cur_frame, sfx["move"], 0.32))

            target_r = eval_to_white_ratio(mv["eval_w"], mv.get("mate_w"))
            eval_hist.append(target_r)

            for f in range(n_f):
                smooth_ratio += (target_r - smooth_ratio) * 0.28
                sp = sub = None
                rmsv = 0.0
                if active_vo and (cur_frame + f) < active_vo[3]:
                    sp, sub, r_arr, _, st_f = active_vo
                    ri = min(len(r_arr) - 1, max(0, (cur_frame + f) - st_f))
                    rmsv = float(r_arr[ri])
                segments.append({
                    "kind": "move",
                    "g": g, "g_idx": g_idx, "mv": mv,
                    "kv_score": kv_score, "sf_score": sf_score,
                    "anim_t": min(1.0, (f + 1) / max(1, min(n_f, 7))),
                    "ratio": smooth_ratio,
                    "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": rmsv,
                })
            cur_frame += n_f

        # Update score after checkmate
        if g["result"] == "1/2-1/2":
            kv_score += 0.5; sf_score += 0.5
        elif g["outcome"] == "KRYVEX WIN":
            kv_score += 1.0
        else:
            sf_score += 1.0

        # Ensure previous VO finished before post-game reaction
        last_mv = g["moves"][-1]
        if active_vo and cur_frame < active_vo[3]:
            pad_f = active_vo[3] - cur_frame
            for f in range(pad_f):
                sp, sub, r_arr, _, st_f = active_vo
                ri = min(len(r_arr) - 1, max(0, (cur_frame + f) - st_f))
                segments.append({
                    "kind": "move", "g": g, "g_idx": g_idx, "mv": last_mv,
                    "kv_score": kv_score, "sf_score": sf_score,
                    "anim_t": 1.0, "ratio": smooth_ratio, "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": float(r_arr[ri]),
                })
            cur_frame += pad_f

        # Post-game boss reaction on final mate board!
        if gvo.get("end"):
            vid = gvo["end"]
            sp, sub = DIALOGUE_META[vid]
            pcm, rms = vo[vid]
            nf = int(math.ceil(len(pcm) / (SR / FPS))) + 10
            audio_events.append((cur_frame, pcm, 1.0))
            voice_intervals.append((cur_frame, cur_frame + nf))
            for f in range(nf):
                ri = min(len(rms) - 1, f)
                segments.append({
                    "kind": "move", "g": g, "g_idx": g_idx, "mv": last_mv,
                    "kv_score": kv_score, "sf_score": sf_score,
                    "anim_t": 1.0, "ratio": smooth_ratio, "hist": list(eval_hist),
                    "speaker": sp, "sub": sub, "rms": float(rms[ri]),
                })
            cur_frame += nf

    # Outro Recap & Final Boss Farewell
    for vid in ("15_outro_sf", "16_outro_kv"):
        sp, sub = DIALOGUE_META[vid]
        pcm, rms = vo[vid]
        nf = int(math.ceil(len(pcm) / (SR / FPS))) + (14 if vid == "16_outro_kv" else 8)
        audio_events.append((cur_frame, pcm, 1.0))
        if vid == "15_outro_sf":
            audio_events.append((cur_frame, sfx["boom"], 0.50))
        voice_intervals.append((cur_frame, cur_frame + nf))
        segments.append({"kind": "outro", "frames": nf, "speaker": sp, "sub": sub, "rms": rms})
        cur_frame += nf

    # Count exact total frames
    total_frames = sum(s["frames"] if "frames" in s else 1 for s in segments)
    total_s = total_frames / FPS
    print(f"Timeline built: {total_frames} frames ({total_s:.1f}s / {total_s/60:.2f} min) @ {FPS}fps", flush=True)

    # Mix master audio WAV
    total_samples = int(math.ceil(total_s * SR)) + SR
    mix = build_background_bed(total_samples)
    # Ducking envelope (smooth down to 0.30 during voice)
    duck = np.ones(total_samples, dtype=np.float32)
    for f0, f1 in voice_intervals:
        s0 = max(0, int((f0 - 4) * SR / FPS))
        s1 = min(total_samples, int((f1 + 6) * SR / FPS))
        duck[s0:s1] = 0.28
    # Apply ducking to bed
    mix *= duck[:, None]

    # Overlay voices & SFX
    for f0, pcm, vol in audio_events:
        s0 = int(f0 * SR / FPS)
        s1 = min(total_samples, s0 + len(pcm))
        if s1 > s0:
            mix[s0:s1] += pcm[: s1 - s0] * vol

    mix = np.clip(mix[: int(total_frames * SR / FPS)], -0.98, 0.98)
    with wave.open(str(TEMP_WAV), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((mix * 32767.0).astype(np.int16).tobytes())
    print(f"Mixed audio -> {TEMP_WAV}", flush=True)

    # Stream raw RGB24 frames straight into ffmpeg libx264 (zero disk bloat!)
    cmd = [
        ff, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(TEMP_WAV),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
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
                ri = min(len(seg["rms"]) - 1, f)
                im = r.draw_intro_frame(seg["speaker"], seg["sub"], float(seg["rms"][ri]), f / max(1, seg["frames"]))
                proc.stdin.write(im.convert("RGB").tobytes())
                rendered += 1
        elif k == "card":
            im_bytes = r.draw_game_card(seg["g"], seg["kv_score"], seg["sf_score"]).convert("RGB").tobytes()
            for _ in range(seg["frames"]):
                proc.stdin.write(im_bytes)
                rendered += 1
        elif k == "outro":
            for f in range(seg["frames"]):
                ri = min(len(seg["rms"]) - 1, f)
                im = r.draw_outro_frame(seg["speaker"], seg["sub"], float(seg["rms"][ri]))
                proc.stdin.write(im.convert("RGB").tobytes())
                rendered += 1
        else:
            g = seg["g"]
            mv = seg["mv"]
            flip = (g["kryvex_color"] == "Black")
            im = r.bg.copy()
            r.draw_board_state(im, mv["fen_before"], mv["fen_after"], mv["uci"], seg["anim_t"], flip, mv.get("check", False), mv.get("mate", False))
            r.draw_eval_bar(im, seg["ratio"], mv["eval_w"], mv.get("mate_w"), flip)
            r.draw_panel(im, g, mv, seg["kv_score"], seg["sf_score"], seg["g_idx"], seg["hist"], seg["speaker"], seg["sub"], seg["rms"])
            proc.stdin.write(im.convert("RGB").tobytes())
            rendered += 1
        if rendered % 500 == 0:
            print(f"  Rendered {rendered}/{total_frames} frames ({100*rendered/total_frames:.1f}%)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE! Video saved -> {OUT_MP4} ({sz_mb:.2f} MB, {total_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
