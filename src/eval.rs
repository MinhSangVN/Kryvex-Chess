//! Rich tapered evaluation for Kryvex.
//!
//! Features:
//! - Incremental PeSTO MG/EG material + piece-square tables
//! - Cached Pawn Hash Table (isolated, doubled, backward, phalanx, connected,
//!   pawn-pair chains inspired by Pawnocchio/Triumviratus/Stockfish, passed pawns)
//! - Safe mobility for Knights, Bishops, Rooks, and Queens
//! - Bishop pair and color-complex bad-bishop penalty
//! - Knight outposts (pawn-supported, unassailable by enemy pawns)
//! - Rook on open/semi-open file, 7th rank, connected rooks, Tarrasch rule
//! - King safety (pawn shield, pawn storm, open files near king, quadratic attacker zone danger)
//! - Middlegame space advantage
//! - Endgame scaling (opposite-colored bishops, drawn minor/major endgames, king activity)
//! - Tempo bonus for side to move

use crate::bitboard::{
    bishop_attacks, chebyshev_dist, king_attacks, knight_attacks, pawn_attacks_bb, pop_lsb,
    queen_attacks, rook_attacks, shift_ne, shift_north, shift_nw, shift_se, shift_south, shift_sw,
    sq_bb, tables, DARK_SQUARES, FILES, FILE_A, FILE_H, LIGHT_SQUARES, RANKS,
};
use crate::position::Position;
use crate::psqt::MAX_PHASE;
use crate::types::{Color, PieceType, Score, Square, Tapered};

const TEMPO: Score = 14;

// Pawn structure bonuses/penalties
const ISOLATED_PAWN: Tapered = Tapered::new(-14, -18);
const DOUBLED_PAWN: Tapered = Tapered::new(-12, -20);
const BACKWARD_PAWN: Tapered = Tapered::new(-10, -12);
const PHALANX_BONUS: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(4, 3),
    Tapered::new(8, 8),
    Tapered::new(14, 16),
    Tapered::new(22, 30),
    Tapered::new(35, 55),
    Tapered::new(50, 90),
    Tapered::new(0, 0),
];
const CONNECTED_PAWN: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(6, 5),
    Tapered::new(10, 10),
    Tapered::new(14, 18),
    Tapered::new(24, 34),
    Tapered::new(40, 62),
    Tapered::new(60, 100),
    Tapered::new(0, 0),
];

// Passed pawn bonuses by relative rank (0..7)
const PASSED_BONUS: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(5, 10),
    Tapered::new(10, 18),
    Tapered::new(18, 34),
    Tapered::new(36, 66),
    Tapered::new(68, 122),
    Tapered::new(120, 210),
    Tapered::new(0, 0),
];
const PASSED_PROTECTED: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(0, 0),
    Tapered::new(6, 8),
    Tapered::new(12, 18),
    Tapered::new(24, 36),
    Tapered::new(44, 68),
    Tapered::new(72, 118),
    Tapered::new(0, 0),
];
const PASSED_FREE_PATH: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(0, 4),
    Tapered::new(0, 8),
    Tapered::new(4, 16),
    Tapered::new(10, 30),
    Tapered::new(20, 56),
    Tapered::new(36, 92),
    Tapered::new(0, 0),
];
const CANDIDATE_PASSER: [Tapered; 8] = [
    Tapered::new(0, 0),
    Tapered::new(2, 4),
    Tapered::new(4, 8),
    Tapered::new(8, 16),
    Tapered::new(16, 28),
    Tapered::new(28, 48),
    Tapered::new(0, 0),
    Tapered::new(0, 0),
];

// Piece positional bonuses
const BISHOP_PAIR: Tapered = Tapered::new(34, 54);
const KNIGHT_OUTPOST: Tapered = Tapered::new(28, 18);
const KNIGHT_OUTPOST_REACHABLE: Tapered = Tapered::new(12, 8);
const BISHOP_OUTPOST: Tapered = Tapered::new(18, 12);
const ROOK_OPEN_FILE: Tapered = Tapered::new(26, 14);
const ROOK_SEMI_OPEN: Tapered = Tapered::new(14, 7);
const ROOK_ON_SEVENTH: Tapered = Tapered::new(24, 32);
const CONNECTED_ROOKS: Tapered = Tapered::new(12, 8);
const ROOK_BEHIND_PASSER: Tapered = Tapered::new(14, 24);
const BAD_BISHOP_PAWN: Tapered = Tapered::new(-3, -4);
const KNIGHT_PAWN_AFFINITY: Tapered = Tapered::new(2, 3);
const BISHOP_PAWN_AFFINITY: Tapered = Tapered::new(-2, -1);
const QUEEN_OPEN_FILE: Tapered = Tapered::new(8, 4);
const MINOR_BEHIND_PAWN: Tapered = Tapered::new(8, 0);
const TRAPPED_BISHOP: Tapered = Tapered::new(-110, -90);
const SPACE_MASK_W: u64 = (FILES[2] | FILES[3] | FILES[4] | FILES[5]) & (RANKS[1] | RANKS[2] | RANKS[3]);
const SPACE_MASK_B: u64 = (FILES[2] | FILES[3] | FILES[4] | FILES[5]) & (RANKS[4] | RANKS[5] | RANKS[6]);

// Safe mobility tables
const MOB_KNIGHT: [Tapered; 9] = [
    Tapered::new(-36, -42),
    Tapered::new(-20, -24),
    Tapered::new(-8, -10),
    Tapered::new(0, 2),
    Tapered::new(8, 10),
    Tapered::new(15, 16),
    Tapered::new(21, 20),
    Tapered::new(26, 22),
    Tapered::new(30, 23),
];

const MOB_BISHOP: [Tapered; 14] = [
    Tapered::new(-38, -44),
    Tapered::new(-22, -26),
    Tapered::new(-10, -10),
    Tapered::new(0, 2),
    Tapered::new(10, 12),
    Tapered::new(18, 20),
    Tapered::new(25, 27),
    Tapered::new(31, 32),
    Tapered::new(36, 36),
    Tapered::new(40, 39),
    Tapered::new(43, 41),
    Tapered::new(46, 42),
    Tapered::new(48, 43),
    Tapered::new(50, 44),
];

const MOB_ROOK: [Tapered; 15] = [
    Tapered::new(-30, -36),
    Tapered::new(-18, -20),
    Tapered::new(-10, -10),
    Tapered::new(-3, 0),
    Tapered::new(3, 8),
    Tapered::new(9, 15),
    Tapered::new(14, 21),
    Tapered::new(19, 26),
    Tapered::new(23, 30),
    Tapered::new(27, 34),
    Tapered::new(31, 37),
    Tapered::new(34, 40),
    Tapered::new(37, 42),
    Tapered::new(39, 44),
    Tapered::new(41, 45),
];

const MOB_QUEEN: [Tapered; 28] = [
    Tapered::new(-20, -24),
    Tapered::new(-14, -18),
    Tapered::new(-8, -12),
    Tapered::new(-4, -6),
    Tapered::new(0, 0),
    Tapered::new(3, 4),
    Tapered::new(6, 8),
    Tapered::new(9, 12),
    Tapered::new(12, 16),
    Tapered::new(14, 19),
    Tapered::new(16, 22),
    Tapered::new(18, 25),
    Tapered::new(20, 27),
    Tapered::new(22, 29),
    Tapered::new(24, 31),
    Tapered::new(25, 33),
    Tapered::new(26, 35),
    Tapered::new(28, 36),
    Tapered::new(29, 37),
    Tapered::new(30, 38),
    Tapered::new(31, 39),
    Tapered::new(32, 40),
    Tapered::new(33, 41),
    Tapered::new(34, 42),
    Tapered::new(35, 43),
    Tapered::new(36, 44),
    Tapered::new(37, 45),
    Tapered::new(38, 46),
];

// King attack weights (indexed by PieceType)
const KING_ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 5, 0];

// Quadratic king safety danger curve
const SAFETY_TABLE: [i32; 64] = [
      0,   0,   1,   2,   3,   5,   7,   9,
     12,  15,  18,  22,  26,  30,  35,  40,
     45,  51,  57,  64,  72,  80,  88,  97,
    107, 118, 129, 141, 154, 167, 181, 196,
    211, 227, 244, 261, 279, 297, 315, 334,
    353, 372, 392, 412, 432, 452, 472, 492,
    512, 532, 552, 572, 592, 612, 632, 652,
    672, 692, 712, 732, 752, 772, 792, 800,
];

#[derive(Copy, Clone, Default)]
pub struct PawnEntry {
    key: u64,
    score: Tapered, // from White's perspective
    passed: [u64; 2],
    semi_open: [u8; 2],
}

#[derive(Copy, Clone, Default)]
struct EvalCacheEntry {
    key: u64,
    score: i16,
}

pub struct PawnTable {
    entries: Vec<PawnEntry>,
    mask: usize,
    eval_cache: Vec<EvalCacheEntry>,
    eval_mask: usize,
}

impl PawnTable {
    pub fn new(entries_pow2: usize) -> Self {
        let size = 1usize << entries_pow2;
        let ec_size = 1usize << 14; // 16,384 entries
        PawnTable {
            entries: vec![PawnEntry::default(); size],
            mask: size - 1,
            eval_cache: vec![EvalCacheEntry::default(); ec_size],
            eval_mask: ec_size - 1,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.fill(PawnEntry::default());
        self.eval_cache.fill(EvalCacheEntry::default());
    }

    #[inline]
    fn get_or_eval(&mut self, pos: &Position) -> PawnEntry {
        let idx = (pos.pawn_hash as usize) & self.mask;
        if self.entries[idx].key == pos.pawn_hash {
            return self.entries[idx];
        }
        let entry = eval_pawns_raw(pos);
        self.entries[idx] = entry;
        entry
    }
}

impl Default for PawnTable {
    fn default() -> Self {
        Self::new(14) // 16,384 entries (~384 KB)
    }
}

fn eval_pawns_raw(pos: &Position) -> PawnEntry {
    let t = tables();
    let wp = pos.piece_bb(Color::White, PieceType::Pawn);
    let bp = pos.piece_bb(Color::Black, PieceType::Pawn);
    let pawns = [wp, bp];
    let mut score = Tapered::default();
    let mut passed = [0u64; 2];
    let mut semi_open = [0u8; 2];

    for f in 0..8 {
        if (wp & FILES[f]) == 0 {
            semi_open[0] |= 1 << f;
        }
        if (bp & FILES[f]) == 0 {
            semi_open[1] |= 1 << f;
        }
    }

    for c_idx in 0..2 {
        let color = if c_idx == 0 { Color::White } else { Color::Black };
        let sign = if c_idx == 0 { 1 } else { -1 };
        let us = pawns[c_idx];
        let them = pawns[1 - c_idx];
        let mut s = Tapered::default();
        let my_attacks = pawn_attacks_bb(color, us);
        let their_attacks = pawn_attacks_bb(color.flip(), them);

        let mut bb = us;
        while bb != 0 {
            let sq = pop_lsb(&mut bb);
            let f = sq.file() as usize;
            let r = sq.relative_to(color).rank() as usize;
            let bit = sq_bb(sq);

            // Isolated pawn
            let adj = t.adjacent_files[f];
            let has_neighbor = (us & adj) != 0;
            if !has_neighbor {
                s += ISOLATED_PAWN;
            }

            // Doubled pawn (another friendly pawn ahead on same file)
            let fwd_file = t.forward_file[c_idx][sq.index()];
            if (us & fwd_file) != 0 {
                s += DOUBLED_PAWN;
            }

            // Phalanx (pawn side-by-side) — strong pawn-pair geometry
            let phalanx = (adj & RANKS[sq.rank() as usize] & us) != 0;
            if phalanx {
                s += PHALANX_BONUS[r];
            }

            // Supported / connected pawn
            let supported = (my_attacks & bit) != 0;
            if supported {
                s += CONNECTED_PAWN[r];
            }

            // Passed pawn
            let blockers_mask = t.passed_mask[c_idx][sq.index()];
            let is_passed = (them & blockers_mask) == 0 && (us & fwd_file) == 0;
            if is_passed {
                passed[c_idx] |= bit;
                if supported {
                    s += PASSED_PROTECTED[r];
                }
            } else {
                // Backward pawn: no friendly pawn behind/beside to support, advance square attacked by enemy pawn
                let behind_mask = adj
                    & if color == Color::White {
                        !(t.passed_mask[0][sq.index()] & !RANKS[sq.rank() as usize])
                    } else {
                        !(t.passed_mask[1][sq.index()] & !RANKS[sq.rank() as usize])
                    };
                let advance = if color == Color::White {
                    shift_north(bit)
                } else {
                    shift_south(bit)
                };
                if has_neighbor && (us & behind_mask) == 0 && (advance & their_attacks) != 0 {
                    s += BACKWARD_PAWN;
                }

                // Candidate passer (no enemy pawn directly ahead, at least as many friendly supporters as enemy stoppers)
                if (them & fwd_file) == 0 && r >= 2 && r <= 5 {
                    let stop_enemies = (them & blockers_mask).count_ones();
                    let my_support = (us & adj & !fwd_file).count_ones();
                    if stop_enemies <= 1 && my_support >= stop_enemies {
                        s += CANDIDATE_PASSER[r];
                    }
                }
            }
        }

        score.mg += s.mg * sign;
        score.eg += s.eg * sign;
    }

    PawnEntry {
        key: pos.pawn_hash,
        score,
        passed,
        semi_open,
    }
}

#[inline]
fn pawn_shield_and_storm(pos: &Position, color: Color, ksq: Square) -> Tapered {
    let us = pos.piece_bb(color, PieceType::Pawn);
    let them = pos.piece_bb(color.flip(), PieceType::Pawn);
    let kf = ksq.file().clamp(1, 6) as usize;
    let mut mg = 0i32;

    for f in (kf - 1)..=(kf + 1) {
        let is_king_file = f == ksq.file() as usize;
        // Friendly shield
        let my_on_file = us & FILES[f];
        if my_on_file == 0 {
            mg -= if is_king_file { 34 } else { 22 };
        } else {
            let shield_sq = if color == Color::White {
                Square(my_on_file.trailing_zeros() as u8)
            } else {
                Square(63 - my_on_file.leading_zeros() as u8)
            };
            let dist = shield_sq.relative_to(color).rank() as i32;
            mg += match dist {
                1 => if is_king_file { 20 } else { 15 },
                2 => if is_king_file { 10 } else { 8 },
                3 => 2,
                _ => -10,
            };
        }

        // Enemy pawn storm
        let their_on_file = them & FILES[f];
        if their_on_file != 0 {
            let storm_sq = if color == Color::White {
                Square(their_on_file.trailing_zeros() as u8)
            } else {
                Square(63 - their_on_file.leading_zeros() as u8)
            };
            let r = storm_sq.relative_to(color).rank() as i32;
            // Closer to our king (smaller r) is more dangerous
            mg -= match r {
                2 => if is_king_file { 28 } else { 20 },
                3 => if is_king_file { 16 } else { 11 },
                4 => 5,
                _ => 0,
            };
        }
    }

    Tapered::new(mg, 0)
}

/// Evaluate position from the side to move's perspective (in centipawns).
pub fn evaluate(pos: &Position, pawn_table: &mut PawnTable) -> Score {
    let ec_idx = (pos.hash as usize) & pawn_table.eval_mask;
    if pawn_table.eval_cache[ec_idx].key == pos.hash && pos.hash != 0 {
        return pawn_table.eval_cache[ec_idx].score as Score;
    }

    let pe = pawn_table.get_or_eval(pos);
    let mut score = (pos.psqt[0] - pos.psqt[1]) + pe.score;

    let occ = pos.occupancy();
    let wp = pos.piece_bb(Color::White, PieceType::Pawn);
    let bp = pos.piece_bb(Color::Black, PieceType::Pawn);
    let pawns = [wp, bp];
    let total_pawns = (wp | bp).count_ones() as i32;

    let pawn_atk = [
        pawn_attacks_bb(Color::White, wp),
        pawn_attacks_bb(Color::Black, bp),
    ];

    let kings = [pos.king_sq(Color::White), pos.king_sq(Color::Black)];
    let king_zones = [
        king_attacks(kings[0]) | sq_bb(kings[0]),
        king_attacks(kings[1]) | sq_bb(kings[1]),
    ];

    // Precompute pawn-attack-span masks for outposts (simplified via rank shifts)
    let mut king_attack_units = [0i32; 2];
    let mut king_attackers_cnt = [0i32; 2];

    for c_idx in 0..2 {
        let color = if c_idx == 0 { Color::White } else { Color::Black };
        let opp = 1 - c_idx;
        let sign = if c_idx == 0 { 1 } else { -1 };
        let my_pawns = pawns[c_idx];
        let their_pawns = pawns[opp];
        let my_pieces = pos.colors[c_idx];
        let enemy_pawn_atk = pawn_atk[opp];
        let mobility_area = !(my_pieces | enemy_pawn_atk);
        let opp_king_zone = king_zones[opp];

        let mut s = Tapered::default();

        // Bishop pair & pawn-color affinity
        let bishops = pos.piece_bb(color, PieceType::Bishop);
        let bishop_count = bishops.count_ones();
        if bishop_count >= 2 {
            s += BISHOP_PAIR;
        }
        s += BISHOP_PAWN_AFFINITY * (bishop_count as i32 * total_pawns / 8);

        // Knights
        let mut knights = pos.piece_bb(color, PieceType::Knight);
        s += KNIGHT_PAWN_AFFINITY * (knights.count_ones() as i32 * (total_pawns - 8) / 4);
        while knights != 0 {
            let sq = pop_lsb(&mut knights);
            let atk = knight_attacks(sq);
            let mob = (atk & mobility_area).count_ones() as usize;
            s += MOB_KNIGHT[mob.min(8)];

            if (atk & opp_king_zone) != 0 {
                king_attackers_cnt[c_idx] += 1;
                king_attack_units[c_idx] += KING_ATTACK_WEIGHT[PieceType::Knight as usize]
                    + (atk & opp_king_zone).count_ones() as i32;
            }

            // Minor behind pawn shield
            let ahead = if color == Color::White {
                shift_north(sq_bb(sq))
            } else {
                shift_south(sq_bb(sq))
            };
            if (ahead & (wp | bp)) != 0 && sq.relative_to(color).rank() <= 3 {
                s += MINOR_BEHIND_PAWN;
            }

            // Outpost bonus (ranks 4..6 relative, no enemy pawn ahead on adjacent files)
            let r = sq.relative_to(color).rank();
            if (3..=5).contains(&r) {
                let adj_ahead = tables().passed_mask[c_idx][sq.index()] & !FILES[sq.file() as usize];
                if (their_pawns & adj_ahead) == 0 {
                    if (pawn_atk[c_idx] & sq_bb(sq)) != 0 {
                        s += KNIGHT_OUTPOST;
                    } else {
                        s += KNIGHT_OUTPOST_REACHABLE;
                    }
                }
            }
        }

        // Bishops
        let mut b_bb = bishops;
        while b_bb != 0 {
            let sq = pop_lsb(&mut b_bb);
            let atk = bishop_attacks(sq, occ);
            let mob = (atk & mobility_area).count_ones() as usize;
            s += MOB_BISHOP[mob.min(13)];

            if (atk & opp_king_zone) != 0 {
                king_attackers_cnt[c_idx] += 1;
                king_attack_units[c_idx] += KING_ATTACK_WEIGHT[PieceType::Bishop as usize]
                    + (atk & opp_king_zone).count_ones() as i32;
            }

            // Bad bishop: own pawns on same square color
            let sq_color_mask = if (sq_bb(sq) & LIGHT_SQUARES) != 0 {
                LIGHT_SQUARES
            } else {
                DARK_SQUARES
            };
            let same_color_pawns = (my_pawns & sq_color_mask).count_ones() as i32;
            s += BAD_BISHOP_PAWN * same_color_pawns;

            // Outpost
            let r = sq.relative_to(color).rank();
            if (3..=5).contains(&r) {
                let adj_ahead = tables().passed_mask[c_idx][sq.index()] & !FILES[sq.file() as usize];
                if (their_pawns & adj_ahead) == 0 && (pawn_atk[c_idx] & sq_bb(sq)) != 0 {
                    s += BISHOP_OUTPOST;
                }
            }

            // Simple trapped bishop heuristic (a7/h7/a2/h2 trapped by enemy pawns)
            if color == Color::White {
                if sq.0 == 48 && pos.piece_at(Square(41)) == crate::types::Piece::BP {
                    s += TRAPPED_BISHOP;
                } else if sq.0 == 55 && pos.piece_at(Square(46)) == crate::types::Piece::BP {
                    s += TRAPPED_BISHOP;
                }
            } else if sq.0 == 8 && pos.piece_at(Square(17)) == crate::types::Piece::WP {
                s += TRAPPED_BISHOP;
            } else if sq.0 == 15 && pos.piece_at(Square(22)) == crate::types::Piece::WP {
                s += TRAPPED_BISHOP;
            }
        }

        // Rooks
        let rooks = pos.piece_bb(color, PieceType::Rook);
        let mut r_bb = rooks;
        let seventh = if color == Color::White { RANKS[6] } else { RANKS[1] };
        let eighth = if color == Color::White { RANKS[7] } else { RANKS[0] };
        while r_bb != 0 {
            let sq = pop_lsb(&mut r_bb);
            let f = sq.file() as usize;
            let atk = rook_attacks(sq, occ);
            let mob = (atk & mobility_area).count_ones() as usize;
            s += MOB_ROOK[mob.min(14)];

            if (atk & opp_king_zone) != 0 {
                king_attackers_cnt[c_idx] += 1;
                king_attack_units[c_idx] += KING_ATTACK_WEIGHT[PieceType::Rook as usize]
                    + (atk & opp_king_zone).count_ones() as i32;
            }

            // Open / semi-open file
            let my_open = (pe.semi_open[c_idx] & (1 << f)) != 0;
            let their_open = (pe.semi_open[opp] & (1 << f)) != 0;
            if my_open {
                if their_open {
                    s += ROOK_OPEN_FILE;
                } else {
                    s += ROOK_SEMI_OPEN;
                }
            }

            // Rook on 7th rank if enemy king is on 8th or enemy pawns on 7th
            if (sq_bb(sq) & seventh) != 0
                && ((sq_bb(kings[opp]) & eighth) != 0 || (their_pawns & seventh) != 0)
            {
                s += ROOK_ON_SEVENTH;
            }

            // Connected rooks
            if (atk & rooks) != 0 {
                s += CONNECTED_ROOKS;
            }

            // Tarrasch rule: rook behind passed pawn
            if ((pe.passed[0] | pe.passed[1]) & FILES[f]) != 0 {
                let fwd = tables().forward_file[c_idx][sq.index()];
                if (pe.passed[c_idx] & fwd) != 0 {
                    s += ROOK_BEHIND_PASSER;
                }
            }
        }

        // Queens
        let mut q_bb = pos.piece_bb(color, PieceType::Queen);
        while q_bb != 0 {
            let sq = pop_lsb(&mut q_bb);
            let f = sq.file() as usize;
            let atk = queen_attacks(sq, occ);
            let mob = (atk & mobility_area).count_ones() as usize;
            s += MOB_QUEEN[mob.min(27)];

            if (atk & opp_king_zone) != 0 {
                king_attackers_cnt[c_idx] += 1;
                king_attack_units[c_idx] += KING_ATTACK_WEIGHT[PieceType::Queen as usize]
                    + ((atk & opp_king_zone).count_ones() as i32) / 2;
            }

            if (pe.semi_open[c_idx] & (1 << f)) != 0 {
                s += QUEEN_OPEN_FILE;
            }
        }

        // Passed pawns dynamic evaluation (rank, king distance, blockers, unstoppable!)
        let mut pass = pe.passed[c_idx];
        while pass != 0 {
            let sq = pop_lsb(&mut pass);
            let r = sq.relative_to(color).rank() as usize;
            s += PASSED_BONUS[r];

            let step = if color == Color::White {
                Square(sq.0 + 8)
            } else {
                Square(sq.0 - 8)
            };
            let is_blocked = (occ & sq_bb(step)) != 0;
            if !is_blocked {
                s += PASSED_FREE_PATH[r];
                // Extra bonus if advance path is not attacked
                let fwd = tables().forward_file[c_idx][sq.index()];
                if (fwd & enemy_pawn_atk) == 0 && (fwd & pos.colors[opp]) == 0 {
                    s.eg += (r as i32) * (r as i32) * 2;
                }
            } else if (pos.colors[opp] & sq_bb(step)) != 0 {
                s.eg -= (r as i32) * 4;
            }

            // King proximity in endgame
            if r >= 3 {
                let d_own = chebyshev_dist(kings[c_idx], step);
                let d_opp = chebyshev_dist(kings[opp], step);
                let mult = match r {
                    3 => 2,
                    4 => 4,
                    5 => 7,
                    6 => 11,
                    _ => 0,
                };
                s.eg += (d_opp * 5 - d_own * 2) * mult / 2;

                // Unstoppable passer check (opponent has no non-pawn material)
                if !pos.has_non_pawn_material(color.flip()) {
                    let promo_sq = if color == Color::White {
                        Square::from_file_rank(sq.file(), 7)
                    } else {
                        Square::from_file_rank(sq.file(), 0)
                    };
                    let moves_to_promo = (7 - r as i32) - if r == 1 { 1 } else { 0 };
                    let king_dist =
                        chebyshev_dist(kings[opp], promo_sq) - if pos.side != color { 1 } else { 0 };
                    if king_dist > moves_to_promo && !is_blocked {
                        s.eg += 500 - moves_to_promo * 40;
                    }
                }
            }
        }

        // King safety (shield + storm + uncastled center-king penalty)
        if pos.phase >= 6 {
            s += pawn_shield_and_storm(pos, color, kings[c_idx]);
            if pos.phase >= 14 && (sq_bb(kings[c_idx]) & (crate::bitboard::FILES[3] | crate::bitboard::FILES[4])) != 0 {
                let has_rights = if color == Color::White {
                    (pos.castling & (crate::types::WK_CASTLE | crate::types::WQ_CASTLE)) != 0
                } else {
                    (pos.castling & (crate::types::BK_CASTLE | crate::types::BQ_CASTLE)) != 0
                };
                if !has_rights {
                    s.mg -= 26;
                }
            }
        }

        // Space advantage in middlegame
        if pos.phase >= 12 {
            let space_mask = if color == Color::White {
                SPACE_MASK_W
            } else {
                SPACE_MASK_B
            };
            let safe = space_mask & !my_pawns & !enemy_pawn_atk;
            let behind = if color == Color::White {
                shift_south(my_pawns) | shift_south(shift_south(my_pawns)) | shift_south(shift_south(shift_south(my_pawns)))
            } else {
                shift_north(my_pawns) | shift_north(shift_north(my_pawns)) | shift_north(shift_north(shift_north(my_pawns)))
            };
            let space = (safe & behind).count_ones() as i32;
            let bonus = (space * (my_pieces.count_ones() as i32).min(12)) / 6;
            s.mg += bonus;
        }

        // Tiered pawn-attack threats on enemy pieces (zero-cost bitboard check)
        let atk_minors = (pos.piece_bb(color, PieceType::Knight)
            | pos.piece_bb(color, PieceType::Bishop))
            & enemy_pawn_atk;
        let atk_rooks = pos.piece_bb(color, PieceType::Rook) & enemy_pawn_atk;
        let atk_queens = pos.piece_bb(color, PieceType::Queen) & enemy_pawn_atk;
        if (atk_minors | atk_rooks | atk_queens) != 0 {
            let mg_pen = atk_minors.count_ones() as i32 * 22
                + atk_rooks.count_ones() as i32 * 36
                + atk_queens.count_ones() as i32 * 48;
            let eg_pen = atk_minors.count_ones() as i32 * 14
                + atk_rooks.count_ones() as i32 * 22
                + atk_queens.count_ones() as i32 * 28;
            s.mg -= mg_pen;
            s.eg -= eg_pen;
        }

        score.mg += s.mg * sign;
        score.eg += s.eg * sign;
    }

    // Apply king attack danger (scaled dynamically; inspired by Patricia's aggressive weighting)
    for c_idx in 0..2 {
        let sign = if c_idx == 0 { 1 } else { -1 };
        let opp = 1 - c_idx;
        if king_attackers_cnt[c_idx] >= 2 {
            let has_queen = pos.piece_bb(
                if c_idx == 0 { Color::White } else { Color::Black },
                PieceType::Queen,
            ) != 0;
            let mut danger = king_attack_units[c_idx] * 2;
            if has_queen {
                danger += 6;
            }
            if king_attackers_cnt[c_idx] >= 3 {
                danger += 4;
            }
            // Weak king squares (open files adjacent to enemy king)
            let okf = kings[opp].file().clamp(1, 6) as usize;
            let open_near = (pe.semi_open[opp] >> (okf - 1)) & 0b111;
            danger += open_near.count_ones() as i32 * 3;
            let idx = (danger.clamp(0, 63)) as usize;
            let safety = SAFETY_TABLE[idx];
            score.mg += safety * sign;
            score.eg += (safety / 6) * sign;
        }
    }

    // Suppress unused helper warnings when pawn shift helpers evolve
    let _ = (shift_ne(0), shift_nw(0), shift_se(0), shift_sw(0));
    let _ = (FILE_A, FILE_H);

    // Taper between MG and EG
    let mg_phase = pos.phase.clamp(0, MAX_PHASE);
    let eg_phase = MAX_PHASE - mg_phase;
    let mut final_score = (score.mg * mg_phase + score.eg * eg_phase) / MAX_PHASE;

    // Endgame scaling for drawish opposite-colored bishop endings
    if pos.phase <= 10 {
        let wb = pos.piece_bb(Color::White, PieceType::Bishop);
        let bb = pos.piece_bb(Color::Black, PieceType::Bishop);
        let wr = pos.piece_bb(Color::White, PieceType::Rook);
        let br = pos.piece_bb(Color::Black, PieceType::Rook);
        let wq = pos.piece_bb(Color::White, PieceType::Queen);
        let bq = pos.piece_bb(Color::Black, PieceType::Queen);
        let wn = pos.piece_bb(Color::White, PieceType::Knight);
        let bn = pos.piece_bb(Color::Black, PieceType::Knight);
        if (wr | br | wq | bq | wn | bn) == 0
            && wb.count_ones() == 1
            && bb.count_ones() == 1
            && ((wb & LIGHT_SQUARES) != 0) != ((bb & LIGHT_SQUARES) != 0)
        {
            final_score /= 2;
        }
    }

    let stm_score = if pos.side == Color::White {
        final_score
    } else {
        -final_score
    };
    let result = stm_score + TEMPO;
    if pos.hash != 0 {
        pawn_table.eval_cache[ec_idx] = EvalCacheEntry {
            key: pos.hash,
            score: result.clamp(i16::MIN as Score, i16::MAX as Score) as i16,
        };
    }
    result
}
