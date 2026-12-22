//! Kryvex 2.0 alpha-beta PVS search engine with modern pruning & Lazy SMP.
//!
//! Techniques implemented (referencing Stockfish, Triumviratus, Reckless,
//! Viridithas, Alexandria, and Patricia):
//! - Iterative Deepening with Aspiration Windows
//! - Principal Variation Search (PVS) with Cut-Node awareness
//! - 4-Bucket Cache-Line-Aligned Lockless Transposition Table + prefetch
//! - Pawn & Non-Pawn Correction History (dynamically corrects static eval!)
//! - Singular Extensions + Double Extensions + Multi-Cut pruning
//! - Check Extension & Internal Iterative Reduction (IIR)
//! - Reverse Futility Pruning (RFP / Static Null Move Pruning)
//! - Razoring
//! - Null-Move Pruning (NMP) with adaptive R, zugzwang guard & verification
//! - ProbCut (shallow capture search for beta cutoffs)
//! - Late Move Pruning (LMP), Futility Pruning, SEE Pruning (quiet & tactical)
//! - LMR v2 (log table + PV, improving, cut-node, tt-capture, killer, history, deeper/shallower re-search)
//! - Quiescence Search with TT-move ordering, stand-pat, delta pruning, MVV-LVA & SEE
//! - Gravity history + capture history + 1-ply & 2-ply continuation history + killers + countermoves
//! - 50-move draw safety guard
//! - Adaptive soft/hard time management (Alexandria-inspired stability & panic factors)
//! - Lazy SMP parallel search threads

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::bitboard::{bishop_attacks, king_attacks, knight_attacks, pop_lsb, rook_attacks};
use crate::book::{self, OpeningBook};
use crate::eval::{evaluate, PawnTable};
use crate::movegen::{generate_moves, MoveList};
use crate::movepick::{gen_and_score_quiescence, pick_next, score_all_moves, SearchHeuristics};
use crate::nnue::{self, Accumulator, NnueNetwork};
use crate::position::Position;
use crate::psqt::SEE_VALUE;
use crate::tt::{is_valid_tt_cutoff, TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER};
use crate::types::{
    is_mate_score, mate_in, mated_in, score_from_tt, score_to_tt, Color, Depth, Move, PieceType,
    Score, INF, MATE_BOUND, MAX_PLY,
};

#[derive(Clone)]
pub struct SearchLimits {
    pub depth: Option<Depth>,
    pub nodes: Option<u64>,
    pub movetime_ms: Option<u64>,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub movestogo: Option<u64>,
    pub infinite: bool,
}

impl Default for SearchLimits {
    fn default() -> Self {
        SearchLimits {
            depth: None,
            nodes: None,
            movetime_ms: None,
            wtime_ms: None,
            btime_ms: None,
            winc_ms: None,
            binc_ms: None,
            movestogo: None,
            infinite: false,
        }
    }
}

#[derive(Clone)]
pub struct EngineOptions {
    pub hash_mb: usize,
    pub threads: usize,
    pub move_overhead_ms: u64,
    pub own_book: bool,
    pub use_nnue: bool,
    pub show_wdl: bool,
    pub book_path: Option<String>,
    pub eval_file: Option<String>,
    pub contempt: Score,
    /// APEX signature aggression (0 = calm positional, 30 = fierce king-hunter, 100 = wild chaos).
    pub aggression: Score,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            hash_mb: 64,
            threads: 1,
            move_overhead_ms: 20,
            own_book: true,
            use_nnue: true,
            show_wdl: false,
            book_path: None,
            eval_file: None,
            contempt: 8,
            aggression: 25,
        }
    }
}

pub struct SearchResult {
    pub best_move: Move,
    pub score: Score,
    pub depth: Depth,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub pv: Vec<Move>,
}

struct TimeManager {
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    max_nodes: Option<u64>,
    infinite: bool,
    stopped: Arc<AtomicBool>,
}

impl TimeManager {
    fn new(pos: &Position, limits: &SearchLimits, overhead_ms: u64, stopped: Arc<AtomicBool>) -> Self {
        let (soft, hard) = if limits.infinite
            || (limits.movetime_ms.is_none() && limits.wtime_ms.is_none() && limits.btime_ms.is_none())
        {
            (u64::MAX / 2, u64::MAX / 2)
        } else if let Some(mt) = limits.movetime_ms {
            let safe = mt.saturating_sub(overhead_ms).max(1);
            (safe, safe)
        } else {
            let time = match pos.side {
                crate::types::Color::White => limits.wtime_ms.unwrap_or(10_000),
                crate::types::Color::Black => limits.btime_ms.unwrap_or(10_000),
            };
            let inc = match pos.side {
                crate::types::Color::White => limits.winc_ms.unwrap_or(0),
                crate::types::Color::Black => limits.binc_ms.unwrap_or(0),
            };
            let mtg = limits.movestogo.unwrap_or(28).max(1).min(60);
            let avail = time.saturating_sub(overhead_ms).max(5);
            let base = (avail / mtg) + (inc * 3) / 4;
            let soft = base.clamp(5, (avail * 6) / 10);
            let hard = (base * 3).clamp(soft, (avail * 4) / 5);
            (soft, hard)
        };

        TimeManager {
            start: Instant::now(),
            soft_ms: soft,
            hard_ms: hard,
            max_nodes: limits.nodes,
            infinite: limits.infinite,
            stopped,
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline]
    fn should_stop_hard(&self, local_nodes: u64, global_nodes: &AtomicU64) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            return true;
        }
        if let Some(max_n) = self.max_nodes {
            if local_nodes >= max_n || global_nodes.load(Ordering::Relaxed) >= max_n {
                self.stopped.store(true, Ordering::Relaxed);
                return true;
            }
        }
        if !self.infinite && (local_nodes & 2047) == 0 && self.elapsed_ms() >= self.hard_ms {
            self.stopped.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }
}

struct PvTable {
    moves: [[Move; MAX_PLY]; MAX_PLY],
    len: [usize; MAX_PLY],
}

impl PvTable {
    fn new() -> Self {
        PvTable {
            moves: [[Move::NONE; MAX_PLY]; MAX_PLY],
            len: [0; MAX_PLY],
        }
    }

    #[inline]
    fn clear_ply(&mut self, ply: usize) {
        if ply < MAX_PLY {
            self.len[ply] = 0;
        }
    }

    #[inline]
    fn update(&mut self, ply: usize, mv: Move) {
        if ply + 1 >= MAX_PLY {
            return;
        }
        self.moves[ply][ply] = mv;
        let child_len = self.len[ply + 1];
        for i in (ply + 1)..child_len {
            self.moves[ply][i] = self.moves[ply + 1][i];
        }
        self.len[ply] = child_len.max(ply + 1);
    }

    fn root_pv(&self) -> Vec<Move> {
        let l = self.len[0].min(MAX_PLY);
        self.moves[0][..l]
            .iter()
            .copied()
            .take_while(|m| m.is_some())
            .collect()
    }
}

#[inline]
fn build_lmr_table() -> [[i32; 64]; 64] {
    // Fractional LMR table scaled by 1024 (Stockfish / PlentyChess / Viridithas style)
    let mut table = [[0i32; 64]; 64];
    for d in 1..64 {
        for m in 1..64 {
            let val = 0.80 + (d as f64).ln() * (m as f64).ln() / 2.22;
            table[d][m] = (val * 1024.0) as i32;
        }
    }
    table
}

struct Worker<'a> {
    pos: Position,
    tt: &'a TranspositionTable,
    pawn_table: PawnTable,
    nnue: Option<&'a NnueNetwork>,
    acc_stack: Vec<Accumulator>,
    h: SearchHeuristics,
    pv: PvTable,
    lmr: [[i32; 64]; 64],
    static_evals: [Score; MAX_PLY + 4],
    last_move_info: [Option<(usize, usize)>; MAX_PLY + 4],
    excluded_move: [Move; MAX_PLY + 4],
    double_exts: [u8; MAX_PLY + 4],
    nodes: u64,
    seldepth: usize,
    global_nodes: &'a AtomicU64,
    tm: &'a TimeManager,
    stopped: bool,
    contempt: Score,
    aggression: Score,
    is_main: bool,
}

impl<'a> Worker<'a> {
    fn new(
        pos: Position,
        tt: &'a TranspositionTable,
        nnue: Option<&'a NnueNetwork>,
        global_nodes: &'a AtomicU64,
        tm: &'a TimeManager,
        contempt: Score,
        aggression: Score,
        is_main: bool,
    ) -> Self {
        let mut acc_stack = if nnue.is_some() {
            vec![Accumulator::default(); MAX_PLY + 4]
        } else {
            Vec::new()
        };
        if let Some(net) = nnue {
            acc_stack[0].refresh(&pos, net);
        }
        Worker {
            pos,
            tt,
            pawn_table: PawnTable::default(),
            nnue,
            acc_stack,
            h: SearchHeuristics::new(),
            pv: PvTable::new(),
            lmr: build_lmr_table(),
            static_evals: [INF; MAX_PLY + 4],
            last_move_info: [None; MAX_PLY + 4],
            excluded_move: [Move::NONE; MAX_PLY + 4],
            double_exts: [0; MAX_PLY + 4],
            nodes: 0,
            seldepth: 0,
            global_nodes,
            tm,
            stopped: false,
            contempt,
            aggression,
            is_main,
        }
    }

    #[inline(always)]
    fn make_move_tracked(&mut self, mv: Move, ply: usize) -> bool {
        if let Some(net) = self.nnue {
            // Update child accumulator before mutating board state (zero allocation, ~60ns)
            let (left, right) = self.acc_stack.split_at_mut(ply + 1);
            right[0].update_from_move(&left[ply], &self.pos, mv, net);
        }
        self.pos.make_move(mv)
    }

    #[inline(always)]
    fn make_null_move_tracked(&mut self, ply: usize) {
        if self.nnue.is_some() {
            let (left, right) = self.acc_stack.split_at_mut(ply + 1);
            right[0].values = left[ply].values;
        }
        self.pos.make_null_move();
    }

    /// Computes (attack pressure on enemy king, danger pressure on our own king).
    #[inline]
    fn king_danger_pair(&self, side: Color) -> (i32, i32) {
        if self.pos.phase < 6 {
            return (0, 0);
        }
        let occ = self.pos.occupancy();
        let opp = side.flip();
        let opp_king = self.pos.king_sq(opp);
        let own_king = self.pos.king_sq(side);
        let opp_zone = king_attacks(opp_king) | (1u64 << opp_king.index());
        let own_zone = king_attacks(own_king) | (1u64 << own_king.index());

        let score_side = |att: Color, zone: u64| -> i32 {
            let mut danger = 0i32;
            let mut b = self.pos.piece_bb(att, PieceType::Knight);
            while b != 0 {
                let sq = pop_lsb(&mut b);
                if (knight_attacks(sq) & zone) != 0 {
                    danger += 2;
                }
            }
            let mut b = self.pos.piece_bb(att, PieceType::Bishop);
            while b != 0 {
                let sq = pop_lsb(&mut b);
                if (bishop_attacks(sq, occ) & zone) != 0 {
                    danger += 2;
                }
            }
            let mut b = self.pos.piece_bb(att, PieceType::Rook);
            while b != 0 {
                let sq = pop_lsb(&mut b);
                if (rook_attacks(sq, occ) & zone) != 0 {
                    danger += 3;
                }
            }
            let mut b = self.pos.piece_bb(att, PieceType::Queen);
            while b != 0 {
                let sq = pop_lsb(&mut b);
                if ((bishop_attacks(sq, occ) | rook_attacks(sq, occ)) & zone) != 0 {
                    danger += 5;
                }
            }
            danger
        };

        (score_side(side, opp_zone), score_side(opp, own_zone))
    }

    /// Strictly antisymmetric king-zone attack pressure (zero phantom tempo bias).
    #[inline]
    fn king_pressure(&self, side: Color) -> Score {
        let (my_d, op_d) = self.king_danger_pair(side);
        if my_d == op_d {
            return 0;
        }
        let raw_diff = (my_d - op_d) * 10;
        let phase_scale = (self.pos.phase.min(24) as i32) * raw_diff / 24;
        (phase_scale * self.aggression / 100).clamp(-80, 80)
    }

    #[inline(always)]
    fn raw_eval(&mut self, ply: usize) -> Score {
        let base = if let Some(net) = self.nnue {
            self.acc_stack[ply].evaluate(self.pos.side, self.pos.occupancy().count_ones() as usize, net)
        } else {
            evaluate(&self.pos, &mut self.pawn_table)
        };
        if self.aggression > 0 {
            let bonus = self.king_pressure(self.pos.side);
            (base + bonus).clamp(-MATE_BOUND + 50, MATE_BOUND - 50)
        } else {
            base
        }
    }

    #[inline]
    fn check_time(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if self.tm.should_stop_hard(self.nodes, self.global_nodes) {
            self.stopped = true;
            return true;
        }
        false
    }

    #[inline]
    fn eval(&mut self, ply: usize) -> Score {
        let raw = self.raw_eval(ply);
        let prev1 = if ply > 0 { self.last_move_info[ply] } else { None };
        self.h.correct_eval(&self.pos, raw, prev1)
    }

    #[inline]
    fn contempt_draw(&self) -> Score {
        -self.contempt
    }

    fn qsearch(&mut self, mut alpha: Score, beta: Score, ply: usize) -> Score {
        if self.check_time() {
            return 0;
        }
        self.nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        if ply >= MAX_PLY - 1 {
            return self.eval(ply);
        }
        if ply > 0 && self.pos.is_draw() {
            return self.contempt_draw();
        }

        let in_check = self.pos.in_check();
        let mut stand_pat = -INF;
        let mut raw_stand_pat = 0;

        // Probe TT in quiescence (both for cutoff AND move ordering!)
        let tt_entry = self.tt.probe(self.pos.hash);
        let mut tt_move = Move::NONE;
        if let Some(e) = tt_entry {
            if self.pos.is_pseudo_legal(e.mv) {
                tt_move = e.mv;
            }
            if self.pos.halfmove < 88 {
                if let Some(sc) = is_valid_tt_cutoff(&e, 0, alpha, beta, ply) {
                    return sc;
                }
            }
        }

        if !in_check {
            raw_stand_pat = self.raw_eval(ply);
            let p1 = if ply > 0 { self.last_move_info[ply] } else { None };
            stand_pat = self.h.correct_eval(&self.pos, raw_stand_pat, p1);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut list = MoveList::new();
        let mut scores = [0i32; 256];
        gen_and_score_quiescence(&self.pos, &mut list, &mut scores, tt_move, &self.h, in_check);

        let mut best_score = if in_check { mated_in(ply) } else { stand_pat };
        let mut best_move = Move::NONE;
        let orig_alpha = alpha;
        let mut legal_count = 0;

        for i in 0..list.len() {
            let mv = pick_next(&mut list, &mut scores, i);

            if !in_check {
                let cap_val = self
                    .pos
                    .captured_piece_type(mv)
                    .map(|p| SEE_VALUE[p as usize])
                    .unwrap_or(0);
                let promo_gain = if mv.is_promo() {
                    SEE_VALUE[mv.promo_piece() as usize] - SEE_VALUE[crate::types::PieceType::Pawn as usize]
                } else {
                    0
                };
                if stand_pat + cap_val + promo_gain + 190 < alpha {
                    continue;
                }
                if !self.pos.see_ge(mv, 0) {
                    continue;
                }
            }

            if !self.make_move_tracked(mv, ply) {
                continue;
            }
            self.tt.prefetch(self.pos.hash);
            legal_count += 1;

            let score = -self.qsearch(-beta, -alpha, ply + 1);
            self.pos.unmake_move(mv);

            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal_count == 0 {
            return mated_in(ply);
        }

        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if best_score > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let se = if in_check { 0 } else { raw_stand_pat.clamp(-30_000, 30_000) as i16 };
        self.tt.store(
            self.pos.hash,
            best_move,
            score_to_tt(best_score, ply),
            se,
            0,
            bound,
            false,
        );

        best_score
    }

    fn negamax<const PV: bool>(
        &mut self,
        mut depth: Depth,
        mut alpha: Score,
        beta: Score,
        ply: usize,
        allow_null: bool,
        cut_node: bool,
    ) -> Score {
        self.pv.clear_ply(ply);

        if self.check_time() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(ply);
        }

        let is_root = ply == 0;
        let in_check = self.pos.in_check();
        let excluded = self.excluded_move[ply];
        let is_singular = excluded.is_some();

        // Check extension
        if in_check {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(alpha, beta, ply);
        }

        self.nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        self.double_exts[ply + 1] = if ply > 0 { self.double_exts[ply] } else { 0 };

        if !is_root {
            if !is_singular && self.pos.is_draw() {
                return self.contempt_draw();
            }
            // Mate distance pruning
            alpha = alpha.max(mated_in(ply));
            let m_beta = beta.min(mate_in(ply + 1));
            if alpha >= m_beta {
                return alpha;
            }
        }

        let orig_alpha = alpha;
        let pos_hash = self.pos.hash;

        // 1. Transposition table probe (skip when in singular-extension excluded search)
        let tt_entry = if is_singular { None } else { self.tt.probe(pos_hash) };
        let mut tt_move = Move::NONE;
        if let Some(e) = tt_entry {
            if self.pos.is_pseudo_legal(e.mv) {
                tt_move = e.mv;
            }
            if !PV && !is_root && self.pos.halfmove < 88 {
                if let Some(sc) = is_valid_tt_cutoff(&e, depth, alpha, beta, ply) {
                    return sc;
                }
            }
        }

        let tt_is_capture = tt_move.is_some() && self.pos.is_tactical(tt_move);
        let tt_pv = PV || tt_entry.map_or(false, |e| e.is_pv);

        // 2. Raw & corrected static evaluation + smarter improving heuristic
        let raw_eval = if in_check {
            INF
        } else if let Some(e) = tt_entry {
            let cached = e.static_eval as Score;
            if cached != 0 && cached.abs() < MATE_BOUND {
                cached
            } else {
                self.raw_eval(ply)
            }
        } else {
            self.raw_eval(ply)
        };
        let (static_eval, corr_abs) = if in_check {
            (INF, 0)
        } else {
            let p1 = if ply > 0 { self.last_move_info[ply] } else { None };
            let (mut ev, corr) = self.h.correct_eval_with_delta(&self.pos, raw_eval, p1);
            if let Some(e) = tt_entry {
                let tt_sc = score_from_tt(e.score, ply);
                if tt_sc.abs() < MATE_BOUND
                    && ((e.bound == BOUND_EXACT)
                        || (e.bound == BOUND_LOWER && tt_sc > ev)
                        || (e.bound == BOUND_UPPER && tt_sc < ev))
                {
                    ev = tt_sc;
                }
            }
            (ev, corr.abs())
        };

        self.static_evals[ply] = static_eval;
        let improving = if in_check {
            false
        } else if ply >= 2 && self.static_evals[ply - 2] != INF {
            static_eval > self.static_evals[ply - 2]
        } else if ply >= 4 && self.static_evals[ply - 4] != INF {
            static_eval > self.static_evals[ply - 4]
        } else {
            true
        };

        // Lightweight AEGIS danger guard: only skip NMP when enemy has a huge mating attack
        let own_danger = if !PV && !in_check && !is_singular && depth >= 3 && self.pos.phase >= 12 {
            self.king_danger_pair(self.pos.side).1
        } else {
            0
        };

        // 3. Pre-move pruning (non-PV, not in check, not singular search)
        if !PV && !in_check && !is_singular && !is_mate_score(beta) && self.pos.halfmove < 88 {
            // Reverse Futility Pruning (RFP) — CorrHist-uncertainty scaling & blended return
            if depth <= 8 && own_danger < 14 {
                let rfp_margin = 76 * depth + (corr_abs * 2) / 3 - if improving { 48 } else { 0 };
                if static_eval - rfp_margin >= beta {
                    return (static_eval + 2 * beta) / 3;
                }
            }

            // Razoring
            if depth <= 3 && own_danger < 14 && static_eval + 170 + 165 * depth <= alpha {
                let q = self.qsearch(alpha, beta, ply);
                if q <= alpha {
                    return q;
                }
            }

            // Null-Move Pruning (NMP) with adaptive reduction & verification search
            if allow_null
                && depth >= 3
                && own_danger < 16
                && static_eval >= beta
                && self.pos.has_non_pawn_material(self.pos.side)
                && self.pos.phase >= 2
            {
                let r = 3 + depth / 3 + ((static_eval - beta) / 185).clamp(0, 3);
                let prev_info = self.last_move_info[ply];
                self.last_move_info[ply + 1] = None;
                self.make_null_move_tracked(ply);
                self.tt.prefetch(self.pos.hash);
                let null_score =
                    -self.negamax::<false>(depth - 1 - r, -beta, -beta + 1, ply + 1, false, !cut_node);
                self.pos.unmake_null_move();
                self.last_move_info[ply] = prev_info;

                if self.stopped {
                    return 0;
                }
                if null_score >= beta {
                    if is_mate_score(null_score) {
                        return beta;
                    }
                    let verify_depth = if own_danger >= 10 { 8 } else { 10 };
                    if depth >= verify_depth {
                        let verify = self.negamax::<false>(depth - r, beta - 1, beta, ply, false, false);
                        if verify >= beta {
                            return verify;
                        }
                    } else {
                        return null_score;
                    }
                }
            }

            // ProbCut: shallow tactical search for confident beta cutoffs
            if depth >= 5 && beta.abs() < MATE_BOUND {
                let pc_beta = beta + 175;
                let pc_depth = depth - 4;
                let mut pc_list = MoveList::new();
                let mut pc_scores = [0i32; 256];
                gen_and_score_quiescence(&self.pos, &mut pc_list, &mut pc_scores, Move::NONE, &self.h, false);
                for i in 0..pc_list.len() {
                    let mv = pick_next(&mut pc_list, &mut pc_scores, i);
                    if !self.pos.see_ge(mv, pc_beta - static_eval) {
                        continue;
                    }
                    if !self.make_move_tracked(mv, ply) {
                        continue;
                    }
                    self.tt.prefetch(self.pos.hash);
                    let mut sc = -self.qsearch(-pc_beta, -pc_beta + 1, ply + 1);
                    if sc >= pc_beta {
                        sc = -self.negamax::<false>(pc_depth, -pc_beta, -pc_beta + 1, ply + 1, true, !cut_node);
                    }
                    self.pos.unmake_move(mv);
                    if self.stopped {
                        return 0;
                    }
                    if sc >= pc_beta {
                        self.tt.store(
                            pos_hash,
                            mv,
                            score_to_tt(sc, ply),
                            raw_eval.clamp(-30_000, 30_000) as i16,
                            (pc_depth + 1).clamp(0, 120) as i8,
                            BOUND_LOWER,
                            false,
                        );
                        return sc;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR)
        if !is_singular && tt_move.is_none() && depth >= 4 {
            depth -= 1;
        }

        // 4. Move generation & staged scoring
        let mut list = MoveList::new();
        generate_moves::<false>(&self.pos, &mut list);
        let mut scores = [0i32; 256];
        let prev1 = if ply > 0 { self.last_move_info[ply] } else { None };
        let prev2 = if ply > 1 { self.last_move_info[ply - 1] } else { None };
        score_all_moves(&self.pos, &list, &mut scores, tt_move, ply, prev1, prev2, &self.h);

        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0usize;
        let mut quiet_tried = [Move::NONE; 64];
        let mut quiet_cnt = 0usize;
        let mut cap_tried = [Move::NONE; 32];
        let mut cap_cnt = 0usize;

        for i in 0..list.len() {
            let mv = pick_next(&mut list, &mut scores, i);
            if mv == excluded {
                continue;
            }

            let is_tactical = self.pos.is_tactical(mv);
            let moving_piece = self.pos.piece_at(mv.from_sq());
            let cap_pt = self.pos.captured_piece_type(mv);

            // 5. Move-loop pruning (non-root, non-PV, not in check)
            if !is_root && !PV && !in_check && best_score > -MATE_BOUND && self.pos.halfmove < 88 {
                if !is_tactical {
                    let lmp_limit = (3 + depth * depth) / if improving { 1 } else { 2 };
                    if depth <= 5 && legal_moves as i32 >= lmp_limit {
                        continue;
                    }
                    let fp_margin = 82 * depth + 95 + corr_abs / 2;
                    if depth <= 4 && static_eval != INF && static_eval + fp_margin <= alpha {
                        continue;
                    }
                    // History leaf pruning for very bad quiet moves at shallow depth
                    if depth <= 3 && legal_moves >= 4 {
                        let hist = self.h.quiet_score(
                            self.pos.side as usize,
                            self.pos.pawn_hash,
                            moving_piece.index(),
                            mv,
                            prev1,
                            prev2,
                        );
                        if hist < -2048 * depth {
                            continue;
                        }
                    }
                    if depth <= 4 && !self.pos.see_ge(mv, -16 * depth * depth) {
                        continue;
                    }
                } else if depth <= 3 && !mv.is_promo() && !self.pos.see_ge(mv, -10 * depth * depth - 40 * depth) {
                    continue;
                }
            }

            // 6. Singular Extensions (active on PV nodes at depth >= 10 + conservative Multi-Cut on non-PV)
            let mut extension = 0;
            self.double_exts[ply + 1] = self.double_exts[ply];
            if !is_root
                && !is_singular
                && depth >= 10
                && mv == tt_move
                && ply < MAX_PLY / 2
            {
                if let Some(e) = tt_entry {
                    if (e.depth as i32) >= depth - 3
                        && e.bound != BOUND_UPPER
                        && (e.score as i32).abs() < MATE_BOUND
                    {
                        let s_beta = (score_from_tt(e.score, ply) - depth * 3).max(-MATE_BOUND + 1);
                        let s_depth = (depth - 1) / 2;
                        self.excluded_move[ply] = mv;
                        let s_score = self.negamax::<false>(s_depth, s_beta - 1, s_beta, ply, false, cut_node);
                        self.excluded_move[ply] = Move::NONE;
                        if self.stopped {
                            return 0;
                        }
                        if s_score < s_beta {
                            if !PV && tt_pv && !in_check && s_score < s_beta - 42 && self.double_exts[ply] < 4 {
                                extension = 2;
                                self.double_exts[ply + 1] = self.double_exts[ply] + 1;
                            } else {
                                extension = 1;
                                self.double_exts[ply + 1] = self.double_exts[ply];
                            }
                        } else if !PV && s_beta >= beta {
                            return (s_beta + 2 * beta) / 3;
                        } else if !PV && (score_from_tt(e.score, ply) >= beta || cut_node) {
                            // Negative extension when TT move isn't singular
                            extension = -1;
                        }
                    }
                }
            }

            let pawn_hash_before = self.pos.pawn_hash;
            if !self.make_move_tracked(mv, ply) {
                continue;
            }
            self.tt.prefetch(self.pos.hash);

            let gives_check = self.pos.in_check();
            self.last_move_info[ply + 1] = Some((moving_piece.index(), mv.to_sq().index()));
            legal_moves += 1;

            let new_depth = (depth - 1 + extension).max(0);
            let mut score: Score;

            if legal_moves == 1 {
                score = -self.negamax::<PV>(new_depth, -beta, -alpha, ply + 1, true, false);
            } else {
                // Late Move Reductions v3 (Fractional x1024, TT-PV, corr-complexity, deeper/shallower re-search)
                let mut r = 0;
                if depth >= 3 && legal_moves >= 3 && !is_tactical && !in_check && !gives_check {
                    let d_idx = (depth as usize).min(63);
                    let m_idx = legal_moves.min(63);
                    let mut r_frac = self.lmr[d_idx][m_idx];
                    if tt_pv {
                        r_frac -= 1024;
                    }
                    if cut_node {
                        r_frac += 920;
                        if tt_move.is_none() {
                            r_frac += 1024;
                        }
                    }
                    if improving {
                        r_frac -= 640;
                    } else {
                        r_frac += 360;
                    }
                    if tt_is_capture {
                        r_frac += 820;
                    }
                    if mv == self.h.killers[ply][0] || mv == self.h.killers[ply][1] {
                        r_frac -= 960;
                    }
                    if !in_check && raw_eval != INF && (static_eval - raw_eval).abs() > 75 {
                        r_frac -= 320;
                    }
                    // CorrHist uncertainty: search deeper when NNUE is uncertain
                    r_frac -= (corr_abs * 6).min(1200);
                    // AEGIS-APEX King-Zone LMR: dig deeper when quiet moves march into enemy king zone
                    if self.aggression > 0 {
                        let to_i = mv.to_sq().index();
                        let opp_k = self.pos.king_sq(self.pos.side).index();
                        let df = ((opp_k & 7) as i32 - (to_i & 7) as i32).abs();
                        let dr = ((opp_k >> 3) as i32 - (to_i >> 3) as i32).abs();
                        if df <= 2 && dr <= 2 {
                            r_frac -= (self.aggression * 14).min(460);
                        }
                    }
                    let hist = self.h.quiet_score(
                        self.pos.side.flip() as usize,
                        pawn_hash_before,
                        moving_piece.index(),
                        mv,
                        prev1,
                        prev2,
                    );
                    r_frac -= (hist / 6).clamp(-2048, 2048);
                    r = (r_frac / 1024).clamp(0, new_depth - 1);
                } else if depth >= 3 && legal_moves >= 5 && is_tactical && !gives_check && scores[i] < 0 {
                    r = 1;
                }

                // Zero-window reduced search
                score = -self.negamax::<false>(new_depth - r, -alpha - 1, -alpha, ply + 1, true, true);

                // Deeper/shallower adjusted re-search if reduced search beat alpha (Stockfish standard)
                if score > alpha && r > 0 {
                    let do_deeper = best_score > -MATE_BOUND && score > best_score + 42 + 2 * new_depth;
                    let do_shallower = best_score > -MATE_BOUND && score < best_score + new_depth;
                    let res_depth = (new_depth + do_deeper as i32 - do_shallower as i32).max(0);
                    score = -self.negamax::<false>(res_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }

                // Full-window PVS re-search on PV nodes
                if PV && score > alpha && score < beta {
                    score = -self.negamax::<true>(new_depth, -beta, -alpha, ply + 1, true, false);
                }
            }

            self.pos.unmake_move(mv);

            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if PV {
                        self.pv.update(ply, mv);
                    }
                    if score >= beta {
                        let bonus = (16 * depth * depth + 128 * depth).min(2400);
                        let us_idx = self.pos.side as usize;
                        if !is_tactical {
                            self.h.update_killer(ply, mv);
                            if let Some((pp, pt)) = prev1 {
                                self.h.update_counter(pp, pt, mv);
                            }
                            self.h.update_quiet_history(us_idx, self.pos.pawn_hash, moving_piece.index(), mv, prev1, prev2, bonus);
                            for &qm in &quiet_tried[..quiet_cnt] {
                                let qp = self.pos.piece_at(qm.from_sq()).index();
                                self.h.update_quiet_history(us_idx, self.pos.pawn_hash, qp, qm, prev1, prev2, -bonus / 2);
                            }
                        } else if let Some(cpt) = cap_pt {
                            self.h.update_capture_history(moving_piece.index(), mv.to_sq().index(), cpt, bonus);
                            for &cm in &cap_tried[..cap_cnt] {
                                if let Some(ocpt) = self.pos.captured_piece_type(cm) {
                                    let cp = self.pos.piece_at(cm.from_sq()).index();
                                    self.h.update_capture_history(cp, cm.to_sq().index(), ocpt, -bonus / 2);
                                }
                            }
                        }
                        break;
                    }
                }
            }

            if !is_tactical && quiet_cnt < quiet_tried.len() {
                quiet_tried[quiet_cnt] = mv;
                quiet_cnt += 1;
            } else if is_tactical && cap_cnt < cap_tried.len() {
                cap_tried[cap_cnt] = mv;
                cap_cnt += 1;
            }
        }

        if legal_moves == 0 {
            return if in_check {
                mated_in(ply)
            } else if is_singular {
                alpha
            } else {
                self.contempt_draw()
            };
        }

        if !is_singular {
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else if best_score > orig_alpha {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };

            // Update Pawn & Non-Pawn Correction History when result informs static eval
            if !in_check
                && (best_move.is_none() || !self.pos.is_tactical(best_move))
                && !is_mate_score(best_score)
                && raw_eval != INF
            {
                let should_update = (bound == BOUND_EXACT)
                    || (bound == BOUND_LOWER && best_score > static_eval)
                    || (bound == BOUND_UPPER && best_score < static_eval);
                if should_update {
                    let p1 = if ply > 0 { self.last_move_info[ply] } else { None };
                    self.h.update_corrhist(&self.pos, depth, best_score - raw_eval, p1);
                }
            }

            let se = if in_check || raw_eval == INF {
                0
            } else {
                raw_eval.clamp(-30_000, 30_000) as i16
            };
            self.tt.store(
                pos_hash,
                best_move,
                score_to_tt(best_score, ply),
                se,
                depth.clamp(0, 120) as i8,
                bound,
                tt_pv,
            );
        }

        best_score
    }

    fn iterative_deepening(&mut self, max_depth: Depth, show_wdl: bool, print_info: bool) -> SearchResult {
        let mut best_move = Move::NONE;
        let mut best_score = 0;
        let mut best_pv: Vec<Move> = Vec::new();
        let mut last_depth = 0;

        let mut root_moves = MoveList::new();
        generate_moves::<false>(&self.pos, &mut root_moves);
        for &m in root_moves.as_slice() {
            if self.pos.make_move(m) {
                self.pos.unmake_move(m);
                best_move = m;
                break;
            }
        }

        let mut stable_count = 0u32;
        let mut prev_score = 0;

        for depth in 1..=max_depth {
            self.seldepth = 0;
            let mut window = 24;
            let mut alpha = -INF;
            let mut beta = INF;

            if depth >= 5 && !is_mate_score(best_score) {
                alpha = (best_score - window).max(-INF);
                beta = (best_score + window).min(INF);
            }

            let mut score;
            loop {
                score = self.negamax::<true>(depth, alpha, beta, 0, true, false);
                if self.stopped {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - window).max(-INF);
                } else if score >= beta {
                    beta = (score + window).min(INF);
                } else {
                    break;
                }
                window += window / 2 + 8;
                if window > 1000 {
                    alpha = -INF;
                    beta = INF;
                }
            }

            if self.stopped {
                if last_depth == 0 {
                    let pv = self.pv.root_pv();
                    if let Some(&m) = pv.first() {
                        best_move = m;
                        best_score = score;
                        best_pv = pv;
                        last_depth = depth;
                    }
                }
                break;
            }

            let pv = self.pv.root_pv();
            if let Some(&m) = pv.first() {
                if m == best_move {
                    stable_count += 1;
                } else {
                    stable_count = 0;
                }
                best_move = m;
                best_score = score;
                best_pv = pv;
                last_depth = depth;
            }

            self.global_nodes.fetch_add(self.nodes, Ordering::Relaxed);
            self.nodes = 0;

            let total_nodes = self.global_nodes.load(Ordering::Relaxed);
            let elapsed = self.tm.elapsed_ms().max(1);
            let nps = (total_nodes * 1000) / elapsed;

            if print_info && self.is_main {
                let score_str = if is_mate_score(best_score) {
                    let plies = 31_000 - best_score.abs();
                    let moves = (plies + 1) / 2;
                    let sign = if best_score > 0 { 1 } else { -1 };
                    format!("mate {}", sign * moves)
                } else {
                    format!("cp {best_score}")
                };
                let wdl_str = if show_wdl {
                    let (w, d, l) = compute_wdl(best_score);
                    format!(" wdl {w} {d} {l}")
                } else {
                    String::new()
                };
                let pv_str: String = best_pv
                    .iter()
                    .map(|m| m.to_uci())
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "info depth {depth} seldepth {} score {score_str}{wdl_str} nodes {total_nodes} nps {nps} hashfull {} time {elapsed} pv {pv_str}",
                    self.seldepth,
                    self.tt.hashfull()
                );
            }

            if self.is_main && !self.tm.infinite && depth >= 4 {
                let drop = prev_score - best_score;
                let mut soft_factor = 1.0f64;
                if stable_count >= 5 {
                    soft_factor *= 0.62;
                } else if stable_count >= 3 {
                    soft_factor *= 0.80;
                }
                if drop >= 35 {
                    soft_factor *= 1.50;
                } else if drop >= 15 {
                    soft_factor *= 1.22;
                }
                let adjusted_soft = (self.tm.soft_ms as f64 * soft_factor) as u64;
                if elapsed >= adjusted_soft.min(self.tm.hard_ms) {
                    self.tm.stopped.store(true, Ordering::Relaxed);
                    break;
                }
            }

            prev_score = best_score;
            self.h.decay();

            if is_mate_score(best_score) && (31_000 - best_score.abs()) <= depth - 1 && depth >= 4 {
                break;
            }
        }

        if self.nodes > 0 {
            self.global_nodes.fetch_add(self.nodes, Ordering::Relaxed);
            self.nodes = 0;
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: last_depth,
            nodes: self.global_nodes.load(Ordering::Relaxed),
            elapsed_ms: self.tm.elapsed_ms(),
            pv: best_pv,
        }
    }
}

fn compute_wdl(score: Score) -> (i32, i32, i32) {
    if score >= MATE_BOUND {
        return (1000, 0, 0);
    }
    if score <= -MATE_BOUND {
        return (0, 0, 1000);
    }
    let s = score as f64;
    let w = (1000.0 / (1.0 + (-(s - 95.0) / 100.0).exp())).round() as i32;
    let l = (1000.0 / (1.0 + ((s + 95.0) / 100.0).exp())).round() as i32;
    let d = (1000 - w - l).max(0);
    (w, d, l)
}

pub fn search(
    pos: &Position,
    tt: &mut TranspositionTable,
    limits: &SearchLimits,
    opts: &EngineOptions,
    custom_book: Option<&OpeningBook>,
    stopped: Arc<AtomicBool>,
    print_info: bool,
) -> SearchResult {
    if opts.own_book && limits.depth.is_none() && pos.fullmove <= 16 {
        let active_book: &OpeningBook = match custom_book {
            Some(b) => b,
            None => book::builtin(),
        };
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x4B52_5956_4558);
        if let Some(bm) = active_book.probe(pos, seed) {
            if print_info {
                println!(
                    "info depth 1 seldepth 1 score cp 0 nodes 1 nps 1000 hashfull 0 time 1 string book move {}",
                    bm.to_uci()
                );
            }
            return SearchResult {
                best_move: bm,
                score: 0,
                depth: 0,
                nodes: 1,
                elapsed_ms: 1,
                pv: vec![bm],
            };
        }
    }

    tt.new_search();
    let max_depth = limits.depth.unwrap_or((MAX_PLY - 2) as Depth).clamp(1, (MAX_PLY - 2) as Depth);
    let tm = TimeManager::new(pos, limits, opts.move_overhead_ms, stopped.clone());
    let global_nodes = AtomicU64::new(0);
    let n_threads = opts.threads.max(1).min(64);

    let nnue_owned: Option<NnueNetwork> = if opts.use_nnue {
        nnue::active_network()
    } else {
        None
    };
    let nnue_ref: Option<&NnueNetwork> = nnue_owned.as_ref();

    if n_threads == 1 {
        let mut worker = Worker::new(pos.clone(), tt, nnue_ref, &global_nodes, &tm, opts.contempt, opts.aggression, true);
        return worker.iterative_deepening(max_depth, opts.show_wdl, print_info);
    }

    let tt_ref: &TranspositionTable = tt;
    let gn_ref: &AtomicU64 = &global_nodes;
    let tm_ref: &TimeManager = &tm;

    thread::scope(|scope| {
        let mut helpers = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let p = pos.clone();
            let contempt = opts.contempt;
            let aggression = opts.aggression;
            let helper_depth = (max_depth + (tid % 2) as Depth).min((MAX_PLY - 2) as Depth);
            helpers.push(scope.spawn(move || {
                if tid > 1 {
                    thread::sleep(Duration::from_millis(1));
                }
                let mut w = Worker::new(p, tt_ref, nnue_ref, gn_ref, tm_ref, contempt, aggression, false);
                w.iterative_deepening(helper_depth, false, false);
            }));
        }

        let mut main_worker = Worker::new(pos.clone(), tt_ref, nnue_ref, gn_ref, tm_ref, opts.contempt, opts.aggression, true);
        let res = main_worker.iterative_deepening(max_depth, opts.show_wdl, print_info);
        stopped.store(true, Ordering::Relaxed);
        for h in helpers {
            let _ = h.join();
        }
        res
    })
}
