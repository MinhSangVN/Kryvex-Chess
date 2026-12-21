//! Staged move ordering inspired by Stockfish, Reckless, and Viridithas.
//!
//! Order:
//! 1. TT move
//! 2. Good captures (MVV-LVA + capture history, SEE >= 0) & promotions
//! 3. Killer moves (2 per ply)
//! 4. Countermove
//! 5. Quiet moves (butterfly history + 1-ply & 2-ply continuation history)
//! 6. Bad captures (SEE < 0)

use crate::movegen::{generate_moves, MoveList};
use crate::position::Position;
use crate::types::{Move, PieceType, Score, MAX_PLY};

const MVV_LVA_VICTIM: [i32; 6] = [100, 325, 340, 500, 975, 10_000];
const MVV_LVA_ATTACKER: [i32; 6] = [10, 32, 34, 50, 97, 100];

const MAX_HISTORY: i32 = 16_384;
const PAWN_HIST_SIZE: usize = 512;
const PAWN_HIST_MASK: usize = PAWN_HIST_SIZE - 1;
const PAWN_HIST_MAX: i32 = 8_192;
const CORRHIST_SIZE: usize = 16_384;
const CORRHIST_MASK: usize = CORRHIST_SIZE - 1;
const CORRHIST_SCALE: i32 = 256;
// Maximum per-table correction: ±160 cp (was effectively capped at ±21 cp!)
const CORRHIST_ENTRY_MAX: i32 = 160 * CORRHIST_SCALE;

pub struct SearchHeuristics {
    pub killers: [[Move; 2]; MAX_PLY],
    pub countermoves: [[Move; 64]; 12],
    /// Butterfly history: [color][from][to]
    pub history: [[[i32; 64]; 64]; 2],
    /// Pawn-structure-indexed quiet history: [pawn_key & 511][piece][to] (Reckless / SF style)
    pub pawn_history: Box<[[[i16; 64]; 12]; PAWN_HIST_SIZE]>,
    /// Capture history: [piece][to][captured_pt]
    pub cap_history: [[[i32; 6]; 64]; 12],
    /// 1-ply and 2-ply continuation history: [prev_piece][prev_to][cur_piece][cur_to]
    pub cont_history: Box<[[[[i16; 64]; 12]; 64]; 12]>,
    /// Pawn structure correction history: [color][pawn_hash & mask]
    pub pawn_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,
    /// Non-pawn minor-piece correction history (Knights & Bishops)
    pub minor_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,
    /// Non-pawn major-piece correction history (Rooks & Queens)
    pub major_corrhist: Box<[[i32; CORRHIST_SIZE]; 2]>,
    /// 1-ply continuation correction history: [color][prev_piece][prev_to]
    pub cont_corrhist: Box<[[[i32; 64]; 12]; 2]>,
}

impl Default for SearchHeuristics {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchHeuristics {
    pub fn new() -> Self {
        let cont = unsafe {
            let layout = std::alloc::Layout::new::<[[[[i16; 64]; 12]; 64]; 12]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [[[[i16; 64]; 12]; 64]; 12];
            Box::from_raw(ptr)
        };
        let pawn_ch = unsafe {
            let layout = std::alloc::Layout::new::<[[i32; CORRHIST_SIZE]; 2]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [[i32; CORRHIST_SIZE]; 2];
            Box::from_raw(ptr)
        };
        let minor_ch = unsafe {
            let layout = std::alloc::Layout::new::<[[i32; CORRHIST_SIZE]; 2]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [[i32; CORRHIST_SIZE]; 2];
            Box::from_raw(ptr)
        };
        let major_ch = unsafe {
            let layout = std::alloc::Layout::new::<[[i32; CORRHIST_SIZE]; 2]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [[i32; CORRHIST_SIZE]; 2];
            Box::from_raw(ptr)
        };
        let pawn_hist = unsafe {
            let layout = std::alloc::Layout::new::<[[[i16; 64]; 12]; PAWN_HIST_SIZE]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [[[i16; 64]; 12]; PAWN_HIST_SIZE];
            Box::from_raw(ptr)
        };
        let cont_ch = Box::new([[[0i32; 64]; 12]; 2]);
        SearchHeuristics {
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: [[Move::NONE; 64]; 12],
            history: [[[0; 64]; 64]; 2],
            pawn_history: pawn_hist,
            cap_history: [[[0; 6]; 64]; 12],
            cont_history: cont,
            pawn_corrhist: pawn_ch,
            minor_corrhist: minor_ch,
            major_corrhist: major_ch,
            cont_corrhist: cont_ch,
        }
    }

    pub fn decay(&mut self) {
        for c in &mut self.history {
            for f in c.iter_mut() {
                for v in f.iter_mut() {
                    *v = (*v * 3) / 4;
                }
            }
        }
        for p in &mut self.cap_history {
            for t in p.iter_mut() {
                for v in t.iter_mut() {
                    *v = (*v * 3) / 4;
                }
            }
        }
        for b in self.pawn_history.iter_mut() {
            for p in b.iter_mut() {
                for v in p.iter_mut() {
                    *v = ((*v as i32 * 3) / 4) as i16;
                }
            }
        }
    }

    #[inline]
    pub fn update_killer(&mut self, ply: usize, mv: Move) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    #[inline]
    pub fn update_counter(&mut self, prev_piece: usize, prev_to: usize, mv: Move) {
        if prev_piece < 12 && prev_to < 64 {
            self.countermoves[prev_piece][prev_to] = mv;
        }
    }

    /// Gravity history update keeps values smoothly bounded in [-MAX_HISTORY, MAX_HISTORY].
    #[inline]
    fn gravity(entry: &mut i32, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline]
    fn gravity_i16(entry: &mut i16, bonus: i32) {
        let cur = *entry as i32;
        let clamped = bonus.clamp(-16_000, 16_000);
        let next = cur + clamped - (cur * clamped.abs()) / 16_000;
        *entry = next.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }

    #[inline]
    pub fn update_quiet_history(
        &mut self,
        color: usize,
        pawn_hash: u64,
        piece: usize,
        mv: Move,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
        bonus: i32,
    ) {
        let from = mv.from_sq().index();
        let to = mv.to_sq().index();
        Self::gravity(&mut self.history[color][from][to], bonus);
        if piece < 12 {
            let ph_idx = (pawn_hash as usize) & PAWN_HIST_MASK;
            let pe = &mut self.pawn_history[ph_idx][piece][to];
            let cur = *pe as i32;
            let clamped = bonus.clamp(-PAWN_HIST_MAX, PAWN_HIST_MAX);
            *pe = (cur + clamped - (cur * clamped.abs()) / PAWN_HIST_MAX) as i16;
            if let Some((pp, pt)) = prev1 {
                if pp < 12 && pt < 64 {
                    Self::gravity_i16(&mut self.cont_history[pp][pt][piece][to], bonus);
                }
            }
            if let Some((pp2, pt2)) = prev2 {
                if pp2 < 12 && pt2 < 64 {
                    Self::gravity_i16(&mut self.cont_history[pp2][pt2][piece][to], bonus / 2);
                }
            }
        }
    }

    #[inline]
    pub fn update_capture_history(&mut self, piece: usize, to: usize, cap_pt: PieceType, bonus: i32) {
        if piece < 12 && to < 64 {
            Self::gravity(&mut self.cap_history[piece][to][cap_pt as usize], bonus);
        }
    }

    #[inline]
    pub fn quiet_score(
        &self,
        color: usize,
        pawn_hash: u64,
        piece: usize,
        mv: Move,
        prev1: Option<(usize, usize)>,
        prev2: Option<(usize, usize)>,
    ) -> i32 {
        let from = mv.from_sq().index();
        let to = mv.to_sq().index();
        let mut s = self.history[color][from][to];
        if piece < 12 {
            let ph_idx = (pawn_hash as usize) & PAWN_HIST_MASK;
            s += self.pawn_history[ph_idx][piece][to] as i32;
            if let Some((pp, pt)) = prev1 {
                if pp < 12 && pt < 64 {
                    s += self.cont_history[pp][pt][piece][to] as i32;
                }
            }
            if let Some((pp2, pt2)) = prev2 {
                if pp2 < 12 && pt2 < 64 {
                    s += (self.cont_history[pp2][pt2][piece][to] as i32) / 2;
                }
            }
        }
        s
    }

    #[inline]
    fn minor_key(pos: &Position) -> usize {
        let k = (pos.piece_bb(crate::types::Color::White, PieceType::Knight)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (pos.piece_bb(crate::types::Color::Black, PieceType::Knight)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (pos.piece_bb(crate::types::Color::White, PieceType::Bishop)
                .wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ (pos.piece_bb(crate::types::Color::Black, PieceType::Bishop)
                .wrapping_mul(0xD6E8_FEB8_6659_FD93));
        (k as usize) & CORRHIST_MASK
    }

    #[inline]
    fn major_key(pos: &Position) -> usize {
        let k = (pos.piece_bb(crate::types::Color::White, PieceType::Rook)
            .wrapping_mul(0xA076_1D64_78BD_642F))
            ^ (pos.piece_bb(crate::types::Color::Black, PieceType::Rook)
                .wrapping_mul(0xE703_7ED1_A0B4_28DB))
            ^ (pos.piece_bb(crate::types::Color::White, PieceType::Queen)
                .wrapping_mul(0x2545_F491_4F6C_DD1D))
            ^ (pos.piece_bb(crate::types::Color::Black, PieceType::Queen)
                .wrapping_mul(0x94D0_49BB_1331_11EB));
        (k as usize) & CORRHIST_MASK
    }

    /// Returns `(corrected_eval, correction_value)` so search can scale pruning/LMR by eval uncertainty.
    #[inline]
    pub fn correct_eval_with_delta(
        &self,
        pos: &Position,
        raw_eval: Score,
        prev1: Option<(usize, usize)>,
    ) -> (Score, Score) {
        let c = pos.side as usize;
        let p_idx = (pos.pawn_hash as usize) & CORRHIST_MASK;
        let m_idx = Self::minor_key(pos);
        let j_idx = Self::major_key(pos);
        let mut num = self.pawn_corrhist[c][p_idx] * 3
            + self.minor_corrhist[c][m_idx] * 2
            + self.major_corrhist[c][j_idx] * 2;
        let mut den = 7 * CORRHIST_SCALE;
        if let Some((pp, pt)) = prev1 {
            if pp < 12 && pt < 64 {
                num += self.cont_corrhist[c][pp][pt] * 2;
                den += 2 * CORRHIST_SCALE;
            }
        }
        let corr = (num / den).clamp(-160, 160);
        // Reckless-style smooth 50-move draw dampening prevents blind walks into draws
        let hmc = pos.halfmove.min(100) as i32;
        let scaled_raw = (raw_eval * (200 - hmc)) / 200;
        ((scaled_raw + corr).clamp(-29_000, 29_000), corr)
    }

    /// Correct raw static evaluation using pawn, minor, major, & continuation correction histories.
    #[inline]
    pub fn correct_eval(
        &self,
        pos: &Position,
        raw_eval: Score,
        prev1: Option<(usize, usize)>,
    ) -> Score {
        self.correct_eval_with_delta(pos, raw_eval, prev1).0
    }

    /// Update correction histories from the residual `(search_score - raw_eval)`.
    #[inline]
    pub fn update_corrhist(
        &mut self,
        pos: &Position,
        depth: i32,
        diff: Score,
        prev1: Option<(usize, usize)>,
    ) {
        let c = pos.side as usize;
        let weight = (depth + 1).min(16);
        let scaled_diff = (diff * CORRHIST_SCALE).clamp(-CORRHIST_ENTRY_MAX, CORRHIST_ENTRY_MAX);
        let p_idx = (pos.pawn_hash as usize) & CORRHIST_MASK;
        let m_idx = Self::minor_key(pos);
        let j_idx = Self::major_key(pos);

        let pe = &mut self.pawn_corrhist[c][p_idx];
        *pe = ((*pe * (256 - weight) + scaled_diff * weight) / 256)
            .clamp(-CORRHIST_ENTRY_MAX, CORRHIST_ENTRY_MAX);

        let me = &mut self.minor_corrhist[c][m_idx];
        *me = ((*me * (256 - weight) + scaled_diff * weight) / 256)
            .clamp(-CORRHIST_ENTRY_MAX, CORRHIST_ENTRY_MAX);

        let je = &mut self.major_corrhist[c][j_idx];
        *je = ((*je * (256 - weight) + scaled_diff * weight) / 256)
            .clamp(-CORRHIST_ENTRY_MAX, CORRHIST_ENTRY_MAX);

        if let Some((pp, pt)) = prev1 {
            if pp < 12 && pt < 64 {
                let ce = &mut self.cont_corrhist[c][pp][pt];
                *ce = ((*ce * (256 - weight) + scaled_diff * weight) / 256)
                    .clamp(-CORRHIST_ENTRY_MAX, CORRHIST_ENTRY_MAX);
            }
        }
    }
}

pub fn score_captures(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32],
    tt_move: Move,
    h: &SearchHeuristics,
) {
    for i in 0..list.len() {
        let mv = list.get(i);
        if mv == tt_move {
            scores[i] = 10_000_000;
            continue;
        }
        let moving = pos.piece_at(mv.from_sq());
        let cap_pt = pos.captured_piece_type(mv);
        let mut s = 0;
        if let Some(c) = cap_pt {
            s += MVV_LVA_VICTIM[c as usize] * 16 - MVV_LVA_ATTACKER[moving.piece_type() as usize];
            s += h.cap_history[moving.index()][mv.to_sq().index()][c as usize] / 4;
        }
        if mv.is_promo() {
            s += MVV_LVA_VICTIM[mv.promo_piece() as usize] * 12;
        }
        scores[i] = s;
    }
}

pub fn score_all_moves(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32],
    tt_move: Move,
    ply: usize,
    prev1: Option<(usize, usize)>,
    prev2: Option<(usize, usize)>,
    h: &SearchHeuristics,
) {
    let color = pos.side as usize;
    let k0 = if ply < MAX_PLY { h.killers[ply][0] } else { Move::NONE };
    let k1 = if ply < MAX_PLY { h.killers[ply][1] } else { Move::NONE };
    let cm = prev1
        .and_then(|(pp, pt)| if pp < 12 && pt < 64 { Some(h.countermoves[pp][pt]) } else { None })
        .unwrap_or(Move::NONE);

    for i in 0..list.len() {
        let mv = list.get(i);
        if mv == tt_move {
            scores[i] = 10_000_000;
            continue;
        }
        let moving = pos.piece_at(mv.from_sq());
        if pos.is_capture(mv) || mv.is_promo() {
            let cap_pt = pos.captured_piece_type(mv);
            let mut mvv = 0;
            if let Some(c) = cap_pt {
                mvv += MVV_LVA_VICTIM[c as usize] * 16 - MVV_LVA_ATTACKER[moving.piece_type() as usize];
                mvv += h.cap_history[moving.index()][mv.to_sq().index()][c as usize] / 4;
            }
            if mv.is_promo() {
                mvv += MVV_LVA_VICTIM[mv.promo_piece() as usize] * 12;
            }
            if pos.see_ge(mv, 0) {
                scores[i] = 5_000_000 + mvv;
            } else {
                scores[i] = -2_000_000 + mvv;
            }
        } else if mv == k0 {
            scores[i] = 3_000_000;
        } else if mv == k1 {
            scores[i] = 2_900_000;
        } else if mv == cm {
            scores[i] = 2_800_000;
        } else {
            scores[i] = h.quiet_score(color, pos.pawn_hash, moving.index(), mv, prev1, prev2);
        }
    }
}

/// Selection-sort next best move from `idx..list.len()` to `idx` (fast for early cutoffs).
#[inline]
pub fn pick_next(list: &mut MoveList, scores: &mut [i32], idx: usize) -> Move {
    let len = list.len();
    let mut best_i = idx;
    let mut best_s = scores[idx];
    for j in (idx + 1)..len {
        if scores[j] > best_s {
            best_s = scores[j];
            best_i = j;
        }
    }
    if best_i != idx {
        list.swap(idx, best_i);
        scores.swap(idx, best_i);
    }
    list.get(idx)
}

pub fn gen_and_score_quiescence(
    pos: &Position,
    list: &mut MoveList,
    scores: &mut [i32; 256],
    tt_move: Move,
    h: &SearchHeuristics,
    in_check: bool,
) {
    if in_check {
        generate_moves::<false>(pos, list);
        for i in 0..list.len() {
            let mv = list.get(i);
            if mv == tt_move {
                scores[i] = 10_000_000;
                continue;
            }
            let moving = pos.piece_at(mv.from_sq());
            if let Some(c) = pos.captured_piece_type(mv) {
                scores[i] = 500_000 + MVV_LVA_VICTIM[c as usize] * 10 - MVV_LVA_ATTACKER[moving.piece_type() as usize];
            } else {
                scores[i] = h.history[pos.side as usize][mv.from_sq().index()][mv.to_sq().index()];
            }
        }
    } else {
        generate_moves::<true>(pos, list);
        score_captures(pos, list, scores, tt_move, h);
    }
}
