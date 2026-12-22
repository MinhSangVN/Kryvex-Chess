//! Core chess primitive types for Kryvex.

use std::fmt;

pub type Score = i32;
pub type Depth = i32;

pub const INF: Score = 32_000;
pub const MATE_SCORE: Score = 31_000;
pub const MATE_BOUND: Score = 30_000;
pub const DRAW_SCORE: Score = 0;
pub const MAX_PLY: usize = 128;

#[inline]
pub fn mate_in(ply: usize) -> Score {
    MATE_SCORE - ply as Score
}

#[inline]
pub fn mated_in(ply: usize) -> Score {
    -MATE_SCORE + ply as Score
}

#[inline]
pub fn is_mate_score(score: Score) -> bool {
    score.abs() >= MATE_BOUND
}

#[inline]
pub fn score_to_tt(score: Score, ply: usize) -> i16 {
    let s = if score >= MATE_BOUND {
        score + ply as Score
    } else if score <= -MATE_BOUND {
        score - ply as Score
    } else {
        score
    };
    s.clamp(i16::MIN as Score, i16::MAX as Score) as i16
}

#[inline]
pub fn score_from_tt(score: i16, ply: usize) -> Score {
    let s = score as Score;
    if s >= MATE_BOUND {
        s - ply as Score
    } else if s <= -MATE_BOUND {
        s + ply as Score
    } else {
        s
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    pub const ALL: [Color; 2] = [Color::White, Color::Black];

    #[inline]
    pub fn flip(self) -> Color {
        if self == Color::White {
            Color::Black
        } else {
            Color::White
        }
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Hash)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[inline]
    pub fn from_index(idx: usize) -> PieceType {
        match idx {
            0 => PieceType::Pawn,
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            _ => PieceType::King,
        }
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn to_char(self) -> char {
        match self {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        }
    }

    #[inline]
    pub fn from_char(c: char) -> Option<PieceType> {
        match c.to_ascii_lowercase() {
            'p' => Some(PieceType::Pawn),
            'n' => Some(PieceType::Knight),
            'b' => Some(PieceType::Bishop),
            'r' => Some(PieceType::Rook),
            'q' => Some(PieceType::Queen),
            'k' => Some(PieceType::King),
            _ => None,
        }
    }

    #[inline]
    pub fn phase_weight(self) -> i32 {
        match self {
            PieceType::Pawn => 0,
            PieceType::Knight => 1,
            PieceType::Bishop => 1,
            PieceType::Rook => 2,
            PieceType::Queen => 4,
            PieceType::King => 0,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug, Hash)]
#[repr(u8)]
pub enum Piece {
    WP = 0,
    WN = 1,
    WB = 2,
    WR = 3,
    WQ = 4,
    WK = 5,
    BP = 6,
    BN = 7,
    BB = 8,
    BR = 9,
    BQ = 10,
    BK = 11,
    None = 12,
}

impl Piece {
    #[inline]
    pub fn new(color: Color, pt: PieceType) -> Piece {
        unsafe { std::mem::transmute((color as u8) * 6 + (pt as u8)) }
    }

    #[inline]
    pub fn is_some(self) -> bool {
        (self as u8) < 12
    }

    #[inline]
    pub fn color(self) -> Color {
        if (self as u8) < 6 {
            Color::White
        } else {
            Color::Black
        }
    }

    #[inline]
    pub fn piece_type(self) -> PieceType {
        PieceType::from_index((self as usize) % 6)
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn to_char(self) -> char {
        match self {
            Piece::WP => 'P',
            Piece::WN => 'N',
            Piece::WB => 'B',
            Piece::WR => 'R',
            Piece::WQ => 'Q',
            Piece::WK => 'K',
            Piece::BP => 'p',
            Piece::BN => 'n',
            Piece::BB => 'b',
            Piece::BR => 'r',
            Piece::BQ => 'q',
            Piece::BK => 'k',
            Piece::None => '.',
        }
    }

    #[inline]
    pub fn from_char(c: char) -> Option<Piece> {
        match c {
            'P' => Some(Piece::WP),
            'N' => Some(Piece::WN),
            'B' => Some(Piece::WB),
            'R' => Some(Piece::WR),
            'Q' => Some(Piece::WQ),
            'K' => Some(Piece::WK),
            'p' => Some(Piece::BP),
            'n' => Some(Piece::BN),
            'b' => Some(Piece::BB),
            'r' => Some(Piece::BR),
            'q' => Some(Piece::BQ),
            'k' => Some(Piece::BK),
            _ => None,
        }
    }
}

/// Square indexed 0 (a1) through 63 (h8).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Debug, Hash)]
#[repr(transparent)]
pub struct Square(pub u8);

impl Square {
    pub const A1: Square = Square(0);
    pub const B1: Square = Square(1);
    pub const C1: Square = Square(2);
    pub const D1: Square = Square(3);
    pub const E1: Square = Square(4);
    pub const F1: Square = Square(5);
    pub const G1: Square = Square(6);
    pub const H1: Square = Square(7);

    pub const A8: Square = Square(56);
    pub const B8: Square = Square(57);
    pub const C8: Square = Square(58);
    pub const D8: Square = Square(59);
    pub const E8: Square = Square(60);
    pub const F8: Square = Square(61);
    pub const G8: Square = Square(62);
    pub const H8: Square = Square(63);

    pub const NONE: Square = Square(64);

    #[inline]
    pub fn from_file_rank(file: u8, rank: u8) -> Square {
        Square(rank * 8 + file)
    }

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline]
    pub fn flip_rank(self) -> Square {
        Square(self.0 ^ 56)
    }

    #[inline]
    pub fn relative_to(self, color: Color) -> Square {
        if color == Color::White {
            self
        } else {
            self.flip_rank()
        }
    }

    #[inline]
    pub fn is_valid(self) -> bool {
        self.0 < 64
    }

    #[inline]
    pub fn from_str_uci(s: &str) -> Option<Square> {
        let bytes = s.as_bytes();
        if bytes.len() < 2 {
            return None;
        }
        let file = bytes[0].wrapping_sub(b'a');
        let rank = bytes[1].wrapping_sub(b'1');
        if file < 8 && rank < 8 {
            Some(Square::from_file_rank(file, rank))
        } else {
            None
        }
    }

    #[inline]
    pub fn to_uci(self) -> String {
        if !self.is_valid() {
            return "-".to_string();
        }
        let f = (b'a' + self.file()) as char;
        let r = (b'1' + self.rank()) as char;
        format!("{f}{r}")
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

/// Castling rights bitmask: WK=1, WQ=2, BK=4, BQ=8.
pub const WK_CASTLE: u8 = 1;
pub const WQ_CASTLE: u8 = 2;
pub const BK_CASTLE: u8 = 4;
pub const BQ_CASTLE: u8 = 8;

/// Compact 16-bit chess move encoding.
/// bits  0..6 : from square
/// bits  6..12: to square
/// bits 12..14: promotion piece (0=N, 1=B, 2=R, 3=Q)
/// bits 14..16: move flag (0=normal, 1=promotion, 2=en passant, 3=castling)
#[derive(Copy, Clone, Eq, PartialEq, Debug, Hash, Default)]
#[repr(transparent)]
pub struct Move(pub u16);

pub const FLAG_NORMAL: u16 = 0;
pub const FLAG_PROMO: u16 = 1;
pub const FLAG_EP: u16 = 2;
pub const FLAG_CASTLE: u16 = 3;

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub fn new(from: Square, to: Square, flag: u16) -> Move {
        Move((from.0 as u16) | ((to.0 as u16) << 6) | (flag << 14))
    }

    #[inline]
    pub fn new_promo(from: Square, to: Square, promo: PieceType) -> Move {
        let p = match promo {
            PieceType::Knight => 0,
            PieceType::Bishop => 1,
            PieceType::Rook => 2,
            PieceType::Queen => 3,
            _ => 3,
        };
        Move((from.0 as u16) | ((to.0 as u16) << 6) | (p << 12) | (FLAG_PROMO << 14))
    }

    #[inline]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn is_some(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub fn from_sq(self) -> Square {
        Square((self.0 & 0x3F) as u8)
    }

    #[inline]
    pub fn to_sq(self) -> Square {
        Square(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline]
    pub fn flag(self) -> u16 {
        self.0 >> 14
    }

    #[inline]
    pub fn is_promo(self) -> bool {
        self.flag() == FLAG_PROMO
    }

    #[inline]
    pub fn is_ep(self) -> bool {
        self.flag() == FLAG_EP
    }

    #[inline]
    pub fn is_castle(self) -> bool {
        self.flag() == FLAG_CASTLE
    }

    #[inline]
    pub fn promo_piece(self) -> PieceType {
        match (self.0 >> 12) & 3 {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => PieceType::Queen,
        }
    }

    #[inline]
    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let mut s = format!("{}{}", self.from_sq().to_uci(), self.to_sq().to_uci());
        if self.is_promo() {
            s.push(self.promo_piece().to_char());
        }
        s
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

/// Packed Middlegame + Endgame score.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub struct Tapered {
    pub mg: i32,
    pub eg: i32,
}

impl Tapered {
    #[inline]
    pub const fn new(mg: i32, eg: i32) -> Self {
        Self { mg, eg }
    }

    #[inline]
    pub fn add(&mut self, rhs: Tapered) {
        self.mg += rhs.mg;
        self.eg += rhs.eg;
    }

    #[inline]
    pub fn sub(&mut self, rhs: Tapered) {
        self.mg -= rhs.mg;
        self.eg -= rhs.eg;
    }
}

impl std::ops::Add for Tapered {
    type Output = Tapered;
    #[inline]
    fn add(self, rhs: Tapered) -> Tapered {
        Tapered {
            mg: self.mg + rhs.mg,
            eg: self.eg + rhs.eg,
        }
    }
}

impl std::ops::Sub for Tapered {
    type Output = Tapered;
    #[inline]
    fn sub(self, rhs: Tapered) -> Tapered {
        Tapered {
            mg: self.mg - rhs.mg,
            eg: self.eg - rhs.eg,
        }
    }
}

impl std::ops::AddAssign for Tapered {
    #[inline]
    fn add_assign(&mut self, rhs: Tapered) {
        self.mg += rhs.mg;
        self.eg += rhs.eg;
    }
}

impl std::ops::SubAssign for Tapered {
    #[inline]
    fn sub_assign(&mut self, rhs: Tapered) {
        self.mg -= rhs.mg;
        self.eg -= rhs.eg;
    }
}

impl std::ops::Mul<i32> for Tapered {
    type Output = Tapered;
    #[inline]
    fn mul(self, rhs: i32) -> Tapered {
        Tapered {
            mg: self.mg * rhs,
            eg: self.eg * rhs,
        }
    }
}
