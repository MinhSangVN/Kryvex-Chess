//! Complete board representation, incremental Zobrist/PSQT state, make/unmake, SEE.

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, pop_lsb, queen_attacks,
    rook_attacks, sq_bb, DARK_SQUARES, LIGHT_SQUARES,
};
use crate::psqt::{piece_psqt, SEE_VALUE};
use crate::types::{
    Color, Move, Piece, PieceType, Square, Tapered, BK_CASTLE, BQ_CASTLE, WK_CASTLE, WQ_CASTLE,
};
use crate::zobrist;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Copy, Clone)]
pub struct Undo {
    pub captured: Piece,
    pub castling: u8,
    pub ep_sq: Square,
    pub halfmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
}

#[derive(Clone)]
pub struct Position {
    pub pieces: [u64; 12],
    pub colors: [u64; 2],
    pub board: [Piece; 64],
    pub side: Color,
    pub castling: u8,
    pub ep_sq: Square,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub phase: i32,
    pub psqt: [Tapered; 2],
    pub history: Vec<Undo>,
    pub ply_from_null: u16,
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    pub fn empty() -> Self {
        Position {
            pieces: [0; 12],
            colors: [0; 2],
            board: [Piece::None; 64],
            side: Color::White,
            castling: 0,
            ep_sq: Square::NONE,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            phase: 0,
            psqt: [Tapered::default(); 2],
            history: Vec::with_capacity(256),
            ply_from_null: 0,
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut pos = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("invalid FEN: '{fen}'"));
        }

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("invalid board ranks in FEN: '{fen}'"));
        }

        for (ri, rank_str) in ranks.iter().enumerate() {
            let rank = (7 - ri) as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file += d as u8;
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err(format!("rank overflow in FEN: '{fen}'"));
                    }
                    let sq = Square::from_file_rank(file, rank);
                    pos.put_piece(piece, sq);
                    file += 1;
                } else {
                    return Err(format!("invalid piece '{ch}' in FEN: '{fen}'"));
                }
            }
            if file != 8 {
                return Err(format!("rank underflow in FEN: '{fen}'"));
            }
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid side '{other}' in FEN")),
        };

        if parts.len() >= 3 {
            for ch in parts[2].chars() {
                match ch {
                    'K' => pos.castling |= WK_CASTLE,
                    'Q' => pos.castling |= WQ_CASTLE,
                    'k' => pos.castling |= BK_CASTLE,
                    'q' => pos.castling |= BQ_CASTLE,
                    '-' => {}
                    _ => return Err(format!("invalid castling char '{ch}'")),
                }
            }
        }

        if parts.len() >= 4 && parts[3] != "-" {
            pos.ep_sq = Square::from_str_uci(parts[3])
                .ok_or_else(|| format!("invalid ep square '{}'", parts[3]))?;
        }

        if parts.len() >= 5 {
            pos.halfmove = parts[4].parse().unwrap_or(0);
        }
        if parts.len() >= 6 {
            pos.fullmove = parts[5].parse().unwrap_or(1).max(1);
        }

        pos.recompute_hash();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(80);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let sq = Square::from_file_rank(file, rank);
                let p = self.board[sq.index()];
                if p.is_some() {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(p.to_char());
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == Color::White { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & WK_CASTLE) != 0 {
                s.push('K');
            }
            if (self.castling & WQ_CASTLE) != 0 {
                s.push('Q');
            }
            if (self.castling & BK_CASTLE) != 0 {
                s.push('k');
            }
            if (self.castling & BQ_CASTLE) != 0 {
                s.push('q');
            }
        }
        s.push(' ');
        if self.ep_sq.is_valid() {
            s.push_str(&self.ep_sq.to_uci());
        } else {
            s.push('-');
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    pub fn pretty(&self) -> String {
        let mut out = String::new();
        out.push_str("  +---+---+---+---+---+---+---+---+\n");
        for r in (0..8).rev() {
            out.push_str(&format!("{} |", r + 1));
            for f in 0..8 {
                let p = self.board[Square::from_file_rank(f, r).index()];
                let ch = if p.is_some() { p.to_char() } else { ' ' };
                out.push_str(&format!(" {ch} |"));
            }
            out.push_str("\n  +---+---+---+---+---+---+---+---+\n");
        }
        out.push_str("    a   b   c   d   e   f   g   h\n");
        out.push_str(&format!("FEN: {}\n", self.to_fen()));
        out.push_str(&format!("Key: {:016x}\n", self.hash));
        out
    }

    #[inline]
    pub fn occupancy(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }

    #[inline]
    pub fn piece_bb(&self, color: Color, pt: PieceType) -> u64 {
        self.pieces[(color as usize) * 6 + (pt as usize)]
    }

    #[inline]
    pub fn king_sq(&self, color: Color) -> Square {
        Square(self.piece_bb(color, PieceType::King).trailing_zeros() as u8)
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Piece {
        self.board[sq.0 as usize]
    }

    #[inline]
    fn put_piece(&mut self, piece: Piece, sq: Square) {
        let bb = sq_bb(sq);
        let c = piece.color();
        let pt = piece.piece_type();
        self.board[sq.0 as usize] = piece;
        self.pieces[piece as usize] |= bb;
        self.colors[c as usize] |= bb;
        self.phase += pt.phase_weight();
        self.psqt[c as usize] += piece_psqt(c, pt, sq);
        let k = zobrist::keys();
        self.hash ^= k.pieces[piece as usize][sq.0 as usize];
        if pt == PieceType::Pawn {
            self.pawn_hash ^= k.pieces[piece as usize][sq.0 as usize];
        }
    }

    #[inline]
    fn remove_piece(&mut self, sq: Square) -> Piece {
        let piece = self.board[sq.0 as usize];
        let bb = sq_bb(sq);
        let c = piece.color();
        let pt = piece.piece_type();
        self.board[sq.0 as usize] = Piece::None;
        self.pieces[piece as usize] &= !bb;
        self.colors[c as usize] &= !bb;
        self.phase -= pt.phase_weight();
        self.psqt[c as usize] -= piece_psqt(c, pt, sq);
        let k = zobrist::keys();
        self.hash ^= k.pieces[piece as usize][sq.0 as usize];
        if pt == PieceType::Pawn {
            self.pawn_hash ^= k.pieces[piece as usize][sq.0 as usize];
        }
        piece
    }

    #[inline]
    fn move_piece(&mut self, from: Square, to: Square) {
        let piece = self.board[from.0 as usize];
        let from_to = sq_bb(from) | sq_bb(to);
        let c = piece.color();
        let pt = piece.piece_type();
        self.board[from.0 as usize] = Piece::None;
        self.board[to.0 as usize] = piece;
        self.pieces[piece as usize] ^= from_to;
        self.colors[c as usize] ^= from_to;
        self.psqt[c as usize] += piece_psqt(c, pt, to) - piece_psqt(c, pt, from);
        let k = zobrist::keys();
        let delta = k.pieces[piece as usize][from.0 as usize] ^ k.pieces[piece as usize][to.0 as usize];
        self.hash ^= delta;
        if pt == PieceType::Pawn {
            self.pawn_hash ^= delta;
        }
    }

    pub fn recompute_hash(&mut self) {
        let k = zobrist::keys();
        let mut h = 0u64;
        let mut ph = 0u64;
        for sq in 0..64 {
            let p = self.board[sq];
            if p.is_some() {
                h ^= k.pieces[p as usize][sq];
                if p.piece_type() == PieceType::Pawn {
                    ph ^= k.pieces[p as usize][sq];
                }
            }
        }
        if self.side == Color::Black {
            h ^= k.side;
        }
        h ^= k.castling[self.castling as usize];
        if self.ep_sq.is_valid() {
            h ^= k.ep_file[self.ep_sq.file() as usize];
        }
        self.hash = h;
        self.pawn_hash = ph;
    }

    #[inline]
    pub fn is_attacked(&self, sq: Square, by: Color) -> bool {
        let occ = self.occupancy();
        let them = by as usize * 6;
        if (pawn_attacks(by.flip(), sq) & self.pieces[them]) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[them + 1]) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[them + 5]) != 0 {
            return true;
        }
        let diag = self.pieces[them + 2] | self.pieces[them + 4];
        if diag != 0 && (bishop_attacks(sq, occ) & diag) != 0 {
            return true;
        }
        let ortho = self.pieces[them + 3] | self.pieces[them + 4];
        if ortho != 0 && (rook_attacks(sq, occ) & ortho) != 0 {
            return true;
        }
        false
    }

    #[inline]
    pub fn attackers_to(&self, sq: Square, occ: u64) -> u64 {
        let b_atk = bishop_attacks(sq, occ);
        let r_atk = rook_attacks(sq, occ);
        (pawn_attacks(Color::Black, sq) & self.piece_bb(Color::White, PieceType::Pawn))
            | (pawn_attacks(Color::White, sq) & self.piece_bb(Color::Black, PieceType::Pawn))
            | (knight_attacks(sq)
                & (self.piece_bb(Color::White, PieceType::Knight)
                    | self.piece_bb(Color::Black, PieceType::Knight)))
            | (b_atk
                & (self.piece_bb(Color::White, PieceType::Bishop)
                    | self.piece_bb(Color::Black, PieceType::Bishop)
                    | self.piece_bb(Color::White, PieceType::Queen)
                    | self.piece_bb(Color::Black, PieceType::Queen)))
            | (r_atk
                & (self.piece_bb(Color::White, PieceType::Rook)
                    | self.piece_bb(Color::Black, PieceType::Rook)
                    | self.piece_bb(Color::White, PieceType::Queen)
                    | self.piece_bb(Color::Black, PieceType::Queen)))
            | (king_attacks(sq)
                & (self.piece_bb(Color::White, PieceType::King)
                    | self.piece_bb(Color::Black, PieceType::King)))
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), self.side.flip())
    }

    #[inline]
    pub fn castling_mask(sq: Square) -> u8 {
        match sq.0 {
            0 => !WQ_CASTLE,
            4 => !(WK_CASTLE | WQ_CASTLE),
            7 => !WK_CASTLE,
            56 => !BQ_CASTLE,
            60 => !(BK_CASTLE | BQ_CASTLE),
            63 => !BK_CASTLE,
            _ => 0xFF,
        }
    }

    /// Make a pseudo-legal move. Returns `false` and restores state if it leaves our king in check.
    pub fn make_move(&mut self, mv: Move) -> bool {
        let us = self.side;
        let them = us.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = self.board[from.0 as usize];
        let k = zobrist::keys();

        let captured = if mv.is_ep() {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.board[cap_sq.0 as usize]
        } else {
            self.board[to.0 as usize]
        };

        self.history.push(Undo {
            captured,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
        });

        // Clear old ep hash
        if self.ep_sq.is_valid() {
            self.hash ^= k.ep_file[self.ep_sq.file() as usize];
            self.ep_sq = Square::NONE;
        }
        // Clear old castling hash
        self.hash ^= k.castling[self.castling as usize];

        self.halfmove += 1;
        if moving.piece_type() == PieceType::Pawn || captured.is_some() {
            self.halfmove = 0;
        }

        if mv.is_ep() {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.remove_piece(cap_sq);
            self.move_piece(from, to);
        } else if mv.is_castle() {
            self.move_piece(from, to);
            let (r_from, r_to) = match to.0 {
                6 => (Square(7), Square(5)),
                2 => (Square(0), Square(3)),
                62 => (Square(63), Square(61)),
                58 => (Square(56), Square(59)),
                _ => (Square(0), Square(0)),
            };
            self.move_piece(r_from, r_to);
        } else if mv.is_promo() {
            if captured.is_some() {
                self.remove_piece(to);
            }
            self.remove_piece(from);
            self.put_piece(Piece::new(us, mv.promo_piece()), to);
        } else {
            if captured.is_some() {
                self.remove_piece(to);
            }
            self.move_piece(from, to);
            // Set en passant square on double pawn push
            if moving.piece_type() == PieceType::Pawn && from.0.abs_diff(to.0) == 16 {
                let ep = Square((from.0 + to.0) / 2);
                self.ep_sq = ep;
                self.hash ^= k.ep_file[ep.file() as usize];
            }
        }

        self.castling &= Self::castling_mask(from) & Self::castling_mask(to);
        self.hash ^= k.castling[self.castling as usize];

        self.side = them;
        self.hash ^= k.side;
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.ply_from_null += 1;

        // Verify legality: king of moving side cannot be in check
        if self.is_attacked(self.king_sq(us), them) {
            self.unmake_move(mv);
            return false;
        }
        true
    }

    pub fn unmake_move(&mut self, mv: Move) {
        let them = self.side;
        let us = them.flip();
        let undo = self.history.pop().expect("undo history underflow");
        let from = mv.from_sq();
        let to = mv.to_sq();

        self.side = us;
        if us == Color::Black {
            self.fullmove -= 1;
        }
        self.ply_from_null = self.ply_from_null.saturating_sub(1);

        if mv.is_ep() {
            self.move_piece(to, from);
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.put_piece(undo.captured, cap_sq);
        } else if mv.is_castle() {
            self.move_piece(to, from);
            let (r_from, r_to) = match to.0 {
                6 => (Square(7), Square(5)),
                2 => (Square(0), Square(3)),
                62 => (Square(63), Square(61)),
                58 => (Square(56), Square(59)),
                _ => (Square(0), Square(0)),
            };
            self.move_piece(r_to, r_from);
        } else if mv.is_promo() {
            self.remove_piece(to);
            self.put_piece(Piece::new(us, PieceType::Pawn), from);
            if undo.captured.is_some() {
                self.put_piece(undo.captured, to);
            }
        } else {
            self.move_piece(to, from);
            if undo.captured.is_some() {
                self.put_piece(undo.captured, to);
            }
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
    }

    pub fn make_null_move(&mut self) -> (Square, u64) {
        let k = zobrist::keys();
        let prev_ep = self.ep_sq;
        let prev_hash = self.hash;
        self.history.push(Undo {
            captured: Piece::None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
        });
        if self.ep_sq.is_valid() {
            self.hash ^= k.ep_file[self.ep_sq.file() as usize];
            self.ep_sq = Square::NONE;
        }
        self.side = self.side.flip();
        self.hash ^= k.side;
        self.halfmove += 1;
        self.ply_from_null = 0;
        (prev_ep, prev_hash)
    }

    pub fn unmake_null_move(&mut self) {
        let undo = self.history.pop().expect("null undo underflow");
        self.side = self.side.flip();
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.castling = undo.castling;
    }

    /// Returns true if the current position has occurred before within the 50-move window.
    pub fn is_repetition(&self) -> bool {
        let len = self.history.len();
        let limit = (self.halfmove as usize).min(len);
        let mut i = 2;
        while i <= limit {
            if self.history[len - i].hash == self.hash {
                return true;
            }
            i += 2;
        }
        false
    }

    pub fn is_draw(&self) -> bool {
        if self.halfmove >= 100 {
            return true;
        }
        if self.is_repetition() {
            return true;
        }
        self.is_insufficient_material()
    }

    pub fn is_insufficient_material(&self) -> bool {
        // Any pawn, rook, or queen means sufficient mating material
        let major_or_pawn = self.piece_bb(Color::White, PieceType::Pawn)
            | self.piece_bb(Color::Black, PieceType::Pawn)
            | self.piece_bb(Color::White, PieceType::Rook)
            | self.piece_bb(Color::Black, PieceType::Rook)
            | self.piece_bb(Color::White, PieceType::Queen)
            | self.piece_bb(Color::Black, PieceType::Queen);
        if major_or_pawn != 0 {
            return false;
        }
        let wn = self.piece_bb(Color::White, PieceType::Knight).count_ones();
        let bn = self.piece_bb(Color::Black, PieceType::Knight).count_ones();
        let wb = self.piece_bb(Color::White, PieceType::Bishop);
        let bb = self.piece_bb(Color::Black, PieceType::Bishop);
        let minors = wn + bn + wb.count_ones() + bb.count_ones();
        if minors <= 1 {
            return true;
        }
        // KB vs KB with same-color bishops
        if wn == 0 && bn == 0 && wb.count_ones() == 1 && bb.count_ones() == 1 {
            let w_light = (wb & LIGHT_SQUARES) != 0;
            let b_light = (bb & LIGHT_SQUARES) != 0;
            if w_light == b_light {
                return true;
            }
            let _ = DARK_SQUARES;
        }
        false
    }

    #[inline]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        (self.piece_bb(color, PieceType::Knight)
            | self.piece_bb(color, PieceType::Bishop)
            | self.piece_bb(color, PieceType::Rook)
            | self.piece_bb(color, PieceType::Queen))
            != 0
    }

    #[inline]
    pub fn is_capture(&self, mv: Move) -> bool {
        mv.is_ep() || self.board[mv.to_sq().0 as usize].is_some()
    }

    #[inline]
    pub fn is_tactical(&self, mv: Move) -> bool {
        self.is_capture(mv) || mv.is_promo()
    }

    #[inline]
    pub fn captured_piece_type(&self, mv: Move) -> Option<PieceType> {
        if mv.is_ep() {
            Some(PieceType::Pawn)
        } else {
            let p = self.board[mv.to_sq().0 as usize];
            if p.is_some() {
                Some(p.piece_type())
            } else {
                None
            }
        }
    }

    /// Static Exchange Evaluation: returns true if `mv` achieves material >= `threshold`.
    pub fn see_ge(&self, mv: Move, threshold: i32) -> bool {
        if mv.is_castle() {
            return threshold <= 0;
        }
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = self.board[from.0 as usize];
        if !moving.is_some() {
            return false;
        }

        let mut gain = match self.captured_piece_type(mv) {
            Some(pt) => SEE_VALUE[pt as usize],
            None => 0,
        };
        if mv.is_promo() {
            gain += SEE_VALUE[mv.promo_piece() as usize] - SEE_VALUE[PieceType::Pawn as usize];
        }

        let mut balance = gain - threshold;
        if balance < 0 {
            return false;
        }

        let next_victim = if mv.is_promo() {
            mv.promo_piece()
        } else {
            moving.piece_type()
        };
        balance -= SEE_VALUE[next_victim as usize];
        if balance >= 0 {
            return true;
        }

        let mut occ = self.occupancy() ^ sq_bb(from) ^ sq_bb(to);
        if mv.is_ep() {
            let cap_sq = if self.side == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            occ ^= sq_bb(cap_sq);
        }

        let bishops = self.piece_bb(Color::White, PieceType::Bishop)
            | self.piece_bb(Color::Black, PieceType::Bishop)
            | self.piece_bb(Color::White, PieceType::Queen)
            | self.piece_bb(Color::Black, PieceType::Queen);
        let rooks = self.piece_bb(Color::White, PieceType::Rook)
            | self.piece_bb(Color::Black, PieceType::Rook)
            | self.piece_bb(Color::White, PieceType::Queen)
            | self.piece_bb(Color::Black, PieceType::Queen);

        let mut attackers = self.attackers_to(to, occ);
        let mut stm = self.side.flip();

        loop {
            attackers &= occ;
            let my_attackers = attackers & self.colors[stm as usize];
            if my_attackers == 0 {
                break;
            }

            // Pick least valuable attacker
            let mut lva_pt = PieceType::King;
            let mut lva_bb = 0u64;
            for pt in PieceType::ALL {
                let bb = my_attackers & self.piece_bb(stm, pt);
                if bb != 0 {
                    lva_pt = pt;
                    lva_bb = bb & bb.wrapping_neg();
                    break;
                }
            }

            occ ^= lva_bb;
            // Reveal x-ray sliders behind removed piece
            if matches!(lva_pt, PieceType::Pawn | PieceType::Bishop | PieceType::Queen) {
                attackers |= bishop_attacks(to, occ) & bishops;
            }
            if matches!(lva_pt, PieceType::Rook | PieceType::Queen) {
                attackers |= rook_attacks(to, occ) & rooks;
            }

            stm = stm.flip();
            balance = -balance - 1 - SEE_VALUE[lva_pt as usize];
            if balance >= 0 {
                // If king captures and opponent still has an attacker, the king capture is illegal
                if lva_pt == PieceType::King && (attackers & self.colors[stm as usize]) != 0 {
                    stm = stm.flip();
                }
                break;
            }
        }

        stm != self.side
    }

    /// Lightweight legality sanity check for moves fetched from TT/killer/countermove tables.
    pub fn is_pseudo_legal(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }
        let from = mv.from_sq();
        let to = mv.to_sq();
        let p = self.board[from.0 as usize];
        if !p.is_some() || p.color() != self.side {
            return false;
        }
        let dst = self.board[to.0 as usize];
        if dst.is_some() && dst.color() == self.side {
            return false;
        }
        if dst.is_some() && dst.piece_type() == PieceType::King {
            return false;
        }
        let us = self.side;
        let pt = p.piece_type();
        let occ = self.occupancy();

        if mv.is_castle() {
            if pt != PieceType::King {
                return false;
            }
            if self.in_check() {
                return false;
            }
            if us == Color::White && from == Square::E1 {
                if to == Square::G1 && (self.castling & WK_CASTLE) != 0 {
                    return (occ & (sq_bb(Square::F1) | sq_bb(Square::G1))) == 0
                        && !self.is_attacked(Square::F1, Color::Black)
                        && !self.is_attacked(Square::G1, Color::Black)
                        && self.board[Square::H1.index()] == Piece::WR;
                }
                if to == Square::C1 && (self.castling & WQ_CASTLE) != 0 {
                    return (occ & (sq_bb(Square::B1) | sq_bb(Square::C1) | sq_bb(Square::D1))) == 0
                        && !self.is_attacked(Square::D1, Color::Black)
                        && !self.is_attacked(Square::C1, Color::Black)
                        && self.board[Square::A1.index()] == Piece::WR;
                }
            } else if us == Color::Black && from == Square::E8 {
                if to == Square::G8 && (self.castling & BK_CASTLE) != 0 {
                    return (occ & (sq_bb(Square::F8) | sq_bb(Square::G8))) == 0
                        && !self.is_attacked(Square::F8, Color::White)
                        && !self.is_attacked(Square::G8, Color::White)
                        && self.board[Square::H8.index()] == Piece::BR;
                }
                if to == Square::C8 && (self.castling & BQ_CASTLE) != 0 {
                    return (occ & (sq_bb(Square::B8) | sq_bb(Square::C8) | sq_bb(Square::D8))) == 0
                        && !self.is_attacked(Square::D8, Color::White)
                        && !self.is_attacked(Square::C8, Color::White)
                        && self.board[Square::A8.index()] == Piece::BR;
                }
            }
            return false;
        }

        if mv.is_ep() {
            if pt != PieceType::Pawn || to != self.ep_sq {
                return false;
            }
            return (pawn_attacks(us, from) & sq_bb(to)) != 0;
        }

        if pt == PieceType::Pawn {
            let promo_rank = if us == Color::White { 7 } else { 0 };
            if (to.rank() == promo_rank) != mv.is_promo() {
                return false;
            }
            if dst.is_some() {
                return (pawn_attacks(us, from) & sq_bb(to)) != 0;
            }
            let dir: i8 = if us == Color::White { 8 } else { -8 };
            let start_rank = if us == Color::White { 1 } else { 6 };
            if from.0 as i8 + dir == to.0 as i8 {
                return true;
            }
            if from.rank() == start_rank && from.0 as i8 + 2 * dir == to.0 as i8 {
                let mid = Square((from.0 as i8 + dir) as u8);
                return !self.board[mid.0 as usize].is_some();
            }
            return false;
        }

        if mv.is_promo() {
            return false;
        }

        let attacks = match pt {
            PieceType::Knight => knight_attacks(from),
            PieceType::Bishop => bishop_attacks(from, occ),
            PieceType::Rook => rook_attacks(from, occ),
            PieceType::Queen => queen_attacks(from, occ),
            PieceType::King => king_attacks(from),
            PieceType::Pawn => unreachable!(),
        };
        (attacks & sq_bb(to)) != 0
    }

    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let mut moves = crate::movegen::MoveList::new();
        crate::movegen::generate_legal(self, &mut moves);
        for &mv in moves.as_slice() {
            if mv.to_uci() == s {
                return Some(mv);
            }
        }
        None
    }

    /// Helper: returns bitboard of all enemy pieces attacking `sq` (ignoring x-rays).
    #[inline]
    pub fn king_attackers(&self, sq: Square, by: Color) -> u64 {
        let occ = self.occupancy();
        let them = by as usize * 6;
        let b_atk = bishop_attacks(sq, occ);
        let r_atk = rook_attacks(sq, occ);
        (pawn_attacks(by.flip(), sq) & self.pieces[them])
            | (knight_attacks(sq) & self.pieces[them + 1])
            | (b_atk & (self.pieces[them + 2] | self.pieces[them + 4]))
            | (r_atk & (self.pieces[them + 3] | self.pieces[them + 4]))
    }

    /// Helper to iterate occupied squares of a piece type.
    #[inline]
    pub fn for_each_piece<F: FnMut(Square)>(&self, color: Color, pt: PieceType, mut f: F) {
        let mut bb = self.piece_bb(color, pt);
        while bb != 0 {
            f(pop_lsb(&mut bb));
        }
    }
}
