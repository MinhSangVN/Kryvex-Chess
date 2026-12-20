//! Fast bitboard move generation (pseudo-legal, captures, legal, and perft).

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pop_lsb, queen_attacks, rook_attacks, shift_ne,
    shift_north, shift_nw, shift_se, shift_south, shift_sw, sq_bb, RANK_3, RANK_6,
};
use crate::position::Position;
use crate::types::{
    Color, Move, Piece, PieceType, Square, BK_CASTLE, BQ_CASTLE, FLAG_CASTLE, FLAG_EP,
    FLAG_NORMAL, WK_CASTLE, WQ_CASTLE,
};

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline]
    pub fn new() -> Self {
        MoveList {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        unsafe {
            *self.moves.get_unchecked_mut(self.len) = mv;
        }
        self.len += 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Move {
        unsafe { *self.moves.get_unchecked(idx) }
    }

    #[inline]
    pub fn swap(&mut self, a: usize, b: usize) {
        self.moves.swap(a, b);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[inline]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, tactical_only: bool) {
    list.push(Move::new_promo(from, to, PieceType::Queen));
    if !tactical_only {
        list.push(Move::new_promo(from, to, PieceType::Rook));
        list.push(Move::new_promo(from, to, PieceType::Bishop));
        list.push(Move::new_promo(from, to, PieceType::Knight));
    } else {
        // Always include knight underpromotion in tactical searches? Keep Q + N only to save nodes.
        list.push(Move::new_promo(from, to, PieceType::Knight));
    }
}

pub fn generate_moves<const TACTICAL_ONLY: bool>(pos: &Position, list: &mut MoveList) {
    list.clear();
    let us = pos.side;
    let them = us.flip();
    let occ = pos.occupancy();
    let empty = !occ;
    let enemies = pos.colors[them as usize];
    let target = if TACTICAL_ONLY { enemies } else { !pos.colors[us as usize] };

    // Pawns
    let pawns = pos.piece_bb(us, PieceType::Pawn);
    if us == Color::White {
        let rank8 = 0xFF00_0000_0000_0000u64;
        // Single pushes
        let pushes = shift_north(pawns) & empty;
        let mut promo_pushes = pushes & rank8;
        while promo_pushes != 0 {
            let to = pop_lsb(&mut promo_pushes);
            push_promotions(list, Square(to.0 - 8), to, TACTICAL_ONLY);
        }
        if !TACTICAL_ONLY {
            let mut quiet_pushes = pushes & !rank8;
            while quiet_pushes != 0 {
                let to = pop_lsb(&mut quiet_pushes);
                list.push(Move::new(Square(to.0 - 8), to, FLAG_NORMAL));
            }
            let mut double_pushes = shift_north(pushes & RANK_3) & empty;
            while double_pushes != 0 {
                let to = pop_lsb(&mut double_pushes);
                list.push(Move::new(Square(to.0 - 16), to, FLAG_NORMAL));
            }
        }
        // Captures
        let mut cap_e = shift_ne(pawns) & enemies;
        while cap_e != 0 {
            let to = pop_lsb(&mut cap_e);
            let from = Square(to.0 - 9);
            if to.rank() == 7 {
                push_promotions(list, from, to, TACTICAL_ONLY);
            } else {
                list.push(Move::new(from, to, FLAG_NORMAL));
            }
        }
        let mut cap_w = shift_nw(pawns) & enemies;
        while cap_w != 0 {
            let to = pop_lsb(&mut cap_w);
            let from = Square(to.0 - 7);
            if to.rank() == 7 {
                push_promotions(list, from, to, TACTICAL_ONLY);
            } else {
                list.push(Move::new(from, to, FLAG_NORMAL));
            }
        }
        // En passant
        if pos.ep_sq.is_valid() {
            let ep_bb = sq_bb(pos.ep_sq);
            let mut attackers = (shift_sw(ep_bb) | shift_se(ep_bb)) & pawns;
            while attackers != 0 {
                let from = pop_lsb(&mut attackers);
                list.push(Move::new(from, pos.ep_sq, FLAG_EP));
            }
        }
    } else {
        let rank1 = 0x0000_0000_0000_00FFu64;
        let pushes = shift_south(pawns) & empty;
        let mut promo_pushes = pushes & rank1;
        while promo_pushes != 0 {
            let to = pop_lsb(&mut promo_pushes);
            push_promotions(list, Square(to.0 + 8), to, TACTICAL_ONLY);
        }
        if !TACTICAL_ONLY {
            let mut quiet_pushes = pushes & !rank1;
            while quiet_pushes != 0 {
                let to = pop_lsb(&mut quiet_pushes);
                list.push(Move::new(Square(to.0 + 8), to, FLAG_NORMAL));
            }
            let mut double_pushes = shift_south(pushes & RANK_6) & empty;
            while double_pushes != 0 {
                let to = pop_lsb(&mut double_pushes);
                list.push(Move::new(Square(to.0 + 16), to, FLAG_NORMAL));
            }
        }
        let mut cap_e = shift_se(pawns) & enemies;
        while cap_e != 0 {
            let to = pop_lsb(&mut cap_e);
            let from = Square(to.0 + 7);
            if to.rank() == 0 {
                push_promotions(list, from, to, TACTICAL_ONLY);
            } else {
                list.push(Move::new(from, to, FLAG_NORMAL));
            }
        }
        let mut cap_w = shift_sw(pawns) & enemies;
        while cap_w != 0 {
            let to = pop_lsb(&mut cap_w);
            let from = Square(to.0 + 9);
            if to.rank() == 0 {
                push_promotions(list, from, to, TACTICAL_ONLY);
            } else {
                list.push(Move::new(from, to, FLAG_NORMAL));
            }
        }
        if pos.ep_sq.is_valid() {
            let ep_bb = sq_bb(pos.ep_sq);
            let mut attackers = (shift_nw(ep_bb) | shift_ne(ep_bb)) & pawns;
            while attackers != 0 {
                let from = pop_lsb(&mut attackers);
                list.push(Move::new(from, pos.ep_sq, FLAG_EP));
            }
        }
    }

    // Knights
    let mut knights = pos.piece_bb(us, PieceType::Knight);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut atk = knight_attacks(from) & target;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_NORMAL));
        }
    }

    // Bishops
    let mut bishops = pos.piece_bb(us, PieceType::Bishop);
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut atk = bishop_attacks(from, occ) & target;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_NORMAL));
        }
    }

    // Rooks
    let mut rooks = pos.piece_bb(us, PieceType::Rook);
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut atk = rook_attacks(from, occ) & target;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_NORMAL));
        }
    }

    // Queens
    let mut queens = pos.piece_bb(us, PieceType::Queen);
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut atk = queen_attacks(from, occ) & target;
        while atk != 0 {
            let to = pop_lsb(&mut atk);
            list.push(Move::new(from, to, FLAG_NORMAL));
        }
    }

    // King
    let ksq = pos.king_sq(us);
    let mut katks = king_attacks(ksq) & target;
    while katks != 0 {
        let to = pop_lsb(&mut katks);
        list.push(Move::new(ksq, to, FLAG_NORMAL));
    }

    // Castling
    if !TACTICAL_ONLY && !pos.is_attacked(ksq, them) {
        if us == Color::White && ksq == Square::E1 {
            if (pos.castling & WK_CASTLE) != 0
                && pos.board[Square::H1.index()] == Piece::WR
                && (occ & (sq_bb(Square::F1) | sq_bb(Square::G1))) == 0
                && !pos.is_attacked(Square::F1, Color::Black)
                && !pos.is_attacked(Square::G1, Color::Black)
            {
                list.push(Move::new(Square::E1, Square::G1, FLAG_CASTLE));
            }
            if (pos.castling & WQ_CASTLE) != 0
                && pos.board[Square::A1.index()] == Piece::WR
                && (occ & (sq_bb(Square::B1) | sq_bb(Square::C1) | sq_bb(Square::D1))) == 0
                && !pos.is_attacked(Square::D1, Color::Black)
                && !pos.is_attacked(Square::C1, Color::Black)
            {
                list.push(Move::new(Square::E1, Square::C1, FLAG_CASTLE));
            }
        } else if us == Color::Black && ksq == Square::E8 {
            if (pos.castling & BK_CASTLE) != 0
                && pos.board[Square::H8.index()] == Piece::BR
                && (occ & (sq_bb(Square::F8) | sq_bb(Square::G8))) == 0
                && !pos.is_attacked(Square::F8, Color::White)
                && !pos.is_attacked(Square::G8, Color::White)
            {
                list.push(Move::new(Square::E8, Square::G8, FLAG_CASTLE));
            }
            if (pos.castling & BQ_CASTLE) != 0
                && pos.board[Square::A8.index()] == Piece::BR
                && (occ & (sq_bb(Square::B8) | sq_bb(Square::C8) | sq_bb(Square::D8))) == 0
                && !pos.is_attacked(Square::D8, Color::White)
                && !pos.is_attacked(Square::C8, Color::White)
            {
                list.push(Move::new(Square::E8, Square::C8, FLAG_CASTLE));
            }
        }
    }
}

pub fn generate_legal(pos: &Position, out: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_moves::<false>(pos, &mut pseudo);
    out.clear();
    let mut clone = pos.clone();
    for &mv in pseudo.as_slice() {
        if clone.make_move(mv) {
            out.push(mv);
            clone.unmake_move(mv);
        }
    }
}

pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_moves::<false>(pos, &mut list);
    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        if pos.make_move(mv) {
            if depth == 1 {
                nodes += 1;
            } else {
                nodes += perft(pos, depth - 1);
            }
            pos.unmake_move(mv);
        }
    }
    nodes
}

pub fn perft_divide(pos: &mut Position, depth: u32) -> (Vec<(Move, u64)>, u64) {
    let mut list = MoveList::new();
    generate_moves::<false>(pos, &mut list);
    let mut results = Vec::with_capacity(list.len());
    let mut total = 0u64;
    for &mv in list.as_slice() {
        if pos.make_move(mv) {
            let count = if depth <= 1 { 1 } else { perft(pos, depth - 1) };
            pos.unmake_move(mv);
            results.push((mv, count));
            total += count;
        }
    }
    (results, total)
}
