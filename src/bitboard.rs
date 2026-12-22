//! Bitboard utilities and magic-bitboard sliding attack generation.

use std::sync::OnceLock;

use crate::types::{Color, Square};

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_C: u64 = FILE_A << 2;
pub const FILE_D: u64 = FILE_A << 3;
pub const FILE_E: u64 = FILE_A << 4;
pub const FILE_F: u64 = FILE_A << 5;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;

pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

pub const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
pub const DARK_SQUARES: u64 = !LIGHT_SQUARES;

pub const FILES: [u64; 8] = [
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H,
];
pub const RANKS: [u64; 8] = [
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8,
];

#[inline]
pub fn sq_bb(sq: Square) -> u64 {
    1u64 << sq.0
}

#[inline]
pub fn pop_lsb(bb: &mut u64) -> Square {
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    Square(sq)
}

#[inline]
pub fn lsb(bb: u64) -> Square {
    Square(bb.trailing_zeros() as u8)
}

#[inline]
pub fn shift_north(bb: u64) -> u64 {
    bb << 8
}

#[inline]
pub fn shift_south(bb: u64) -> u64 {
    bb >> 8
}

#[inline]
pub fn shift_ne(bb: u64) -> u64 {
    (bb & NOT_FILE_H) << 9
}

#[inline]
pub fn shift_nw(bb: u64) -> u64 {
    (bb & NOT_FILE_A) << 7
}

#[inline]
pub fn shift_se(bb: u64) -> u64 {
    (bb & NOT_FILE_H) >> 7
}

#[inline]
pub fn shift_sw(bb: u64) -> u64 {
    (bb & NOT_FILE_A) >> 9
}

#[inline]
pub fn pawn_attacks_bb(color: Color, pawns: u64) -> u64 {
    if color == Color::White {
        shift_ne(pawns) | shift_nw(pawns)
    } else {
        shift_se(pawns) | shift_sw(pawns)
    }
}

#[derive(Copy, Clone)]
struct Magic {
    mask: u64,
    magic: u64,
    offset: usize,
    shift: u32,
}

pub struct AttackTables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    bishop_magics: [Magic; 64],
    rook_magics: [Magic; 64],
    bishop_table: Vec<u64>,
    rook_table: Vec<u64>,
    pub between: [[u64; 64]; 64],
    pub line: [[u64; 64]; 64],
    pub adjacent_files: [u64; 8],
    pub passed_mask: [[u64; 64]; 2],
    pub forward_file: [[u64; 64]; 2],
}

static TABLES: OnceLock<AttackTables> = OnceLock::new();

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn random_magic(state: &mut u64) -> u64 {
    xorshift64(state) & xorshift64(state) & xorshift64(state)
}

fn slider_attack_on_the_fly(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let f0 = (sq & 7) as i32;
    let r0 = (sq >> 3) as i32;
    let mut attacks = 0u64;
    for &(df, dr) in dirs {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let bit = 1u64 << (r * 8 + f);
            attacks |= bit;
            if (occ & bit) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    attacks
}

fn bishop_mask(sq: usize) -> u64 {
    let f0 = (sq & 7) as i32;
    let r0 = (sq >> 3) as i32;
    let mut mask = 0u64;
    for &(df, dr) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (1..7).contains(&f) && (1..7).contains(&r) {
            mask |= 1u64 << (r * 8 + f);
            f += df;
            r += dr;
        }
    }
    mask
}

fn rook_mask(sq: usize) -> u64 {
    let f0 = (sq & 7) as i32;
    let r0 = (sq >> 3) as i32;
    let mut mask = 0u64;
    for r in (r0 + 1)..7 {
        mask |= 1u64 << (r * 8 + f0);
    }
    for r in 1..r0 {
        mask |= 1u64 << (r * 8 + f0);
    }
    for f in (f0 + 1)..7 {
        mask |= 1u64 << (r0 * 8 + f);
    }
    for f in 1..f0 {
        mask |= 1u64 << (r0 * 8 + f);
    }
    mask
}

fn build_magics(is_rook: bool, rng: &mut u64) -> ([Magic; 64], Vec<u64>) {
    const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    let dirs = if is_rook { &ROOK_DIRS } else { &BISHOP_DIRS };

    let mut magics = [Magic {
        mask: 0,
        magic: 0,
        offset: 0,
        shift: 0,
    }; 64];
    let mut table = Vec::with_capacity(if is_rook { 102_400 } else { 5_248 });

    let mut occs = Vec::with_capacity(4096);
    let mut attacks = Vec::with_capacity(4096);
    let mut epoch = Vec::with_capacity(4096);
    let mut used = Vec::with_capacity(4096);

    for sq in 0..64 {
        let mask = if is_rook { rook_mask(sq) } else { bishop_mask(sq) };
        let bits = mask.count_ones();
        let size = 1usize << bits;
        let shift = 64 - bits;

        occs.clear();
        attacks.clear();
        let mut subset = 0u64;
        loop {
            occs.push(subset);
            attacks.push(slider_attack_on_the_fly(sq, subset, dirs));
            subset = subset.wrapping_sub(mask) & mask;
            if subset == 0 {
                break;
            }
        }

        used.clear();
        used.resize(size, 0u64);
        epoch.clear();
        epoch.resize(size, 0u32);
        let mut cur_epoch = 0u32;

        let chosen_magic;
        loop {
            let candidate = random_magic(rng);
            if ((mask.wrapping_mul(candidate)) & 0xFF00_0000_0000_0000).count_ones() < 6 {
                continue;
            }
            cur_epoch = cur_epoch.wrapping_add(1);
            if cur_epoch == 0 {
                epoch.fill(0);
                cur_epoch = 1;
            }
            let mut fail = false;
            for i in 0..size {
                let idx = (occs[i].wrapping_mul(candidate) >> shift) as usize;
                if epoch[idx] != cur_epoch {
                    epoch[idx] = cur_epoch;
                    used[idx] = attacks[i];
                } else if used[idx] != attacks[i] {
                    fail = true;
                    break;
                }
            }
            if !fail {
                chosen_magic = candidate;
                break;
            }
        }

        let offset = table.len();
        table.extend_from_slice(&used);
        magics[sq] = Magic {
            mask,
            magic: chosen_magic,
            offset,
            shift,
        };
    }

    (magics, table)
}

fn init_tables() -> AttackTables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];

    for sq in 0..64 {
        let bb = 1u64 << sq;
        let k = ((bb & NOT_FILE_H) << 17)
            | ((bb & NOT_FILE_A) << 15)
            | ((bb & NOT_FILE_GH) << 10)
            | ((bb & NOT_FILE_AB) << 6)
            | ((bb & NOT_FILE_H) >> 15)
            | ((bb & NOT_FILE_A) >> 17)
            | ((bb & NOT_FILE_GH) >> 6)
            | ((bb & NOT_FILE_AB) >> 10);
        knight[sq] = k;

        let kg = shift_north(bb)
            | shift_south(bb)
            | ((bb & NOT_FILE_H) << 1)
            | ((bb & NOT_FILE_A) >> 1)
            | shift_ne(bb)
            | shift_nw(bb)
            | shift_se(bb)
            | shift_sw(bb);
        king[sq] = kg;

        pawn[0][sq] = shift_ne(bb) | shift_nw(bb);
        pawn[1][sq] = shift_se(bb) | shift_sw(bb);
    }

    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let (bishop_magics, bishop_table) = build_magics(false, &mut rng);
    let (rook_magics, rook_table) = build_magics(true, &mut rng);

    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];

    for s1 in 0..64 {
        let f1 = (s1 & 7) as i32;
        let r1 = (s1 >> 3) as i32;
        for s2 in 0..64 {
            if s1 == s2 {
                continue;
            }
            let f2 = (s2 & 7) as i32;
            let r2 = (s2 >> 3) as i32;
            let df = f2 - f1;
            let dr = r2 - r1;
            if df == 0 || dr == 0 || df.abs() == dr.abs() {
                let sf = df.signum();
                let sr = dr.signum();
                // between (exclusive of s1 and s2)
                let mut f = f1 + sf;
                let mut r = r1 + sr;
                while f != f2 || r != r2 {
                    between[s1][s2] |= 1u64 << (r * 8 + f);
                    f += sf;
                    r += sr;
                }
                // full line
                let mut f = f1;
                let mut r = r1;
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    line[s1][s2] |= 1u64 << (r * 8 + f);
                    f += sf;
                    r += sr;
                }
                let mut f = f1 - sf;
                let mut r = r1 - sr;
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    line[s1][s2] |= 1u64 << (r * 8 + f);
                    f -= sf;
                    r -= sr;
                }
            }
        }
    }

    let mut adjacent_files = [0u64; 8];
    for f in 0..8 {
        if f > 0 {
            adjacent_files[f] |= FILES[f - 1];
        }
        if f < 7 {
            adjacent_files[f] |= FILES[f + 1];
        }
    }

    let mut passed_mask = [[0u64; 64]; 2];
    let mut forward_file = [[0u64; 64]; 2];
    for sq in 0..64 {
        let f = sq & 7;
        let r = sq >> 3;
        let file_span = FILES[f] | adjacent_files[f];
        let mut wf = 0u64;
        for rr in (r + 1)..8 {
            wf |= RANKS[rr];
        }
        let mut bf = 0u64;
        for rr in 0..r {
            bf |= RANKS[rr];
        }
        forward_file[0][sq] = FILES[f] & wf;
        forward_file[1][sq] = FILES[f] & bf;
        passed_mask[0][sq] = file_span & wf;
        passed_mask[1][sq] = file_span & bf;
    }

    AttackTables {
        knight,
        king,
        pawn,
        bishop_magics,
        rook_magics,
        bishop_table,
        rook_table,
        between,
        line,
        adjacent_files,
        passed_mask,
        forward_file,
    }
}

#[inline]
pub fn tables() -> &'static AttackTables {
    TABLES.get_or_init(init_tables)
}

pub fn init() {
    let _ = tables();
}

#[inline]
pub fn knight_attacks(sq: Square) -> u64 {
    tables().knight[sq.0 as usize]
}

#[inline]
pub fn king_attacks(sq: Square) -> u64 {
    tables().king[sq.0 as usize]
}

#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> u64 {
    tables().pawn[color as usize][sq.0 as usize]
}

#[inline]
pub fn bishop_attacks(sq: Square, occ: u64) -> u64 {
    let t = tables();
    let m = &t.bishop_magics[sq.0 as usize];
    let idx = (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
    unsafe { *t.bishop_table.get_unchecked(m.offset + idx) }
}

#[inline]
pub fn rook_attacks(sq: Square, occ: u64) -> u64 {
    let t = tables();
    let m = &t.rook_magics[sq.0 as usize];
    let idx = (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
    unsafe { *t.rook_table.get_unchecked(m.offset + idx) }
}

#[inline]
pub fn queen_attacks(sq: Square, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline]
pub fn between_bb(s1: Square, s2: Square) -> u64 {
    tables().between[s1.0 as usize][s2.0 as usize]
}

#[inline]
pub fn line_bb(s1: Square, s2: Square) -> u64 {
    tables().line[s1.0 as usize][s2.0 as usize]
}

#[inline]
pub fn chebyshev_dist(a: Square, b: Square) -> i32 {
    let df = (a.file() as i32 - b.file() as i32).abs();
    let dr = (a.rank() as i32 - b.rank() as i32).abs();
    df.max(dr)
}

#[inline]
pub fn manhattan_dist(a: Square, b: Square) -> i32 {
    let df = (a.file() as i32 - b.file() as i32).abs();
    let dr = (a.rank() as i32 - b.rank() as i32).abs();
    df + dr
}
