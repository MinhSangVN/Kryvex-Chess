//! Quantized SCReLU Perspective NNUE for Kryvex 3.0.
//!
//! Architecture: `(768 -> 256) x 2 -> 1` (perspective-mirrored, SCReLU activation).
//! - Input features: `2 colors * 6 piece types * 64 squares = 768` per perspective.
//!   - White view: own pieces `[0..384]`, black pieces `[384..768]`, squares unflipped.
//!   - Black view: own pieces `[0..384]`, white pieces `[384..768]`, squares flipped (`sq ^ 56`).
//! - Hidden layer: `HIDDEN_SIZE = 256` `i16` accumulator lanes per perspective.
//! - Activation: SCReLU — `clamp(x, 0, QA)^2` (dramatically stronger than CReLU at small sizes).
//! - Output quantization: `QA = 255`, `QB = 64`, `EVAL_SCALE = 400`.
//! - Memory footprint: ~395 KB (fits inside L2 CPU cache).
//!
//! Binary format (`KRVN`):
//!   - magic: `[u8; 4]` = `b"KRVN"`
//!   - version: `u32` (little-endian) = `1`
//!   - hidden_size: `u32` (little-endian) = `256`
//!   - qa: `u32` = `255`
//!   - qb: `u32` = `64`
//!   - scale: `u32` = `400`
//!   - ft_weights: `[i16; 768 * 256]` (row-major: feature `f` -> `[f * HL .. (f + 1) * HL]`)
//!   - ft_bias: `[i16; 256]`
//!   - out_weights: `[i16; 512]` (stm `[0..256]`, nstm `[256..512]`)
//!   - out_bias: `i16`

use std::fs;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::{Color, Move, Piece, PieceType, Score, Square};

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 256;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const MAGIC: &[u8; 4] = b"KRVN";
pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_WEIGHTS_PATH: &str = "assets/kryvex.nnue";

/// Feature index for a given perspective (`persp`: 0=White, 1=Black).
#[inline(always)]
pub fn feature_index(persp: usize, piece: Piece, sq: Square) -> usize {
    let pc = piece.color() as usize;
    let pt = piece.piece_type() as usize;
    let rel_color = pc ^ persp;
    let rel_sq = if persp == 0 {
        sq.index()
    } else {
        sq.index() ^ 56
    };
    rel_color * 384 + pt * 64 + rel_sq
}

#[derive(Clone)]
pub struct NnueNetwork {
    /// `[feature][lane]` stored flat for contiguous cache-friendly add/sub.
    pub ft_weights: Box<[i16; INPUT_SIZE * HIDDEN_SIZE]>,
    pub ft_bias: [i16; HIDDEN_SIZE],
    /// `[0..HIDDEN_SIZE]` for side-to-move, `[HIDDEN_SIZE..2*HIDDEN_SIZE]` for opponent.
    pub out_weights: [i16; HIDDEN_SIZE * 2],
    pub out_bias: i16,
}

impl NnueNetwork {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let header_len = 4 + 5 * 4;
        let payload_i16 = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1;
        let expected_len = header_len + payload_i16 * 2;
        if data.len() != expected_len {
            return Err(format!(
                "invalid NNUE byte length: got {}, expected {}",
                data.len(),
                expected_len
            ));
        }
        if &data[0..4] != MAGIC {
            return Err("invalid NNUE magic header (expected KRVN)".to_string());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let version = read_u32(4);
        let hidden = read_u32(8) as usize;
        if version != FORMAT_VERSION {
            return Err(format!("unsupported NNUE version: {version}"));
        }
        if hidden != HIDDEN_SIZE {
            return Err(format!(
                "unsupported NNUE hidden size: {hidden} (expected {HIDDEN_SIZE})"
            ));
        }

        let mut off = header_len;
        let mut next_i16 = || -> i16 {
            let v = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
            v
        };

        let mut ft_weights = vec![0i16; INPUT_SIZE * HIDDEN_SIZE].into_boxed_slice();
        for v in ft_weights.iter_mut() {
            *v = next_i16();
        }
        let ft_weights: Box<[i16; INPUT_SIZE * HIDDEN_SIZE]> = ft_weights
            .try_into()
            .map_err(|_| "failed converting ft_weights".to_string())?;

        let mut ft_bias = [0i16; HIDDEN_SIZE];
        for v in ft_bias.iter_mut() {
            *v = next_i16();
        }
        let mut out_weights = [0i16; HIDDEN_SIZE * 2];
        for v in out_weights.iter_mut() {
            *v = next_i16();
        }
        let out_bias = next_i16();

        Ok(NnueNetwork {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let payload_i16 = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1;
        let mut out = Vec::with_capacity(24 + payload_i16 * 2);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(HIDDEN_SIZE as u32).to_le_bytes());
        out.extend_from_slice(&(QA as u32).to_le_bytes());
        out.extend_from_slice(&(QB as u32).to_le_bytes());
        out.extend_from_slice(&(EVAL_SCALE as u32).to_le_bytes());
        for &w in self.ft_weights.iter() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &b in self.ft_bias.iter() {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &w in self.out_weights.iter() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&self.out_bias.to_le_bytes());
        out
    }

    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read NNUE file {:?}: {e}", path.as_ref()))?;
        Self::from_bytes(&data)
    }

    pub fn save_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir {:?}: {e}", parent))?;
            }
        }
        fs::write(p, self.to_bytes())
            .map_err(|e| format!("failed to write NNUE file {:?}: {e}", p))
    }

    #[inline(always)]
    fn feature_row(&self, feat: usize) -> &[i16; HIDDEN_SIZE] {
        let start = feat * HIDDEN_SIZE;
        self.ft_weights[start..start + HIDDEN_SIZE]
            .try_into()
            .unwrap()
    }
}

/// Global optional loaded NNUE network (thread-safe, zero contention during search via Arc-free static clone or lock).
static DEFAULT_NET: OnceLock<Option<NnueNetwork>> = OnceLock::new();
static CUSTOM_NET: RwLock<Option<NnueNetwork>> = RwLock::new(None);

/// Returns the active NNUE network if loaded.
/// Priority: custom `EvalFile` set via UCI -> bundled `assets/kryvex.nnue` (if present on disk).
pub fn active_network() -> Option<NnueNetwork> {
    if let Ok(guard) = CUSTOM_NET.read() {
        if let Some(ref net) = *guard {
            return Some(net.clone());
        }
    }
    DEFAULT_NET
        .get_or_init(|| {
            if Path::new(DEFAULT_WEIGHTS_PATH).exists() {
                NnueNetwork::load_file(DEFAULT_WEIGHTS_PATH).ok()
            } else {
                // Also try next to the executable so community ZIP installs work from any cwd
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        let p1 = dir.join("kryvex.nnue");
                        if p1.exists() {
                            return NnueNetwork::load_file(p1).ok();
                        }
                        let p2 = dir.join("assets").join("kryvex.nnue");
                        if p2.exists() {
                            return NnueNetwork::load_file(p2).ok();
                        }
                    }
                }
                None
            }
        })
        .clone()
}

pub fn load_custom_network<P: AsRef<Path>>(path: P) -> Result<(), String> {
    let net = NnueNetwork::load_file(path)?;
    if let Ok(mut guard) = CUSTOM_NET.write() {
        *guard = Some(net);
    }
    Ok(())
}

/// Dual-perspective hidden accumulator (`[0]` = White view, `[1]` = Black view).
#[derive(Clone)]
#[repr(align(32))]
pub struct Accumulator {
    pub values: [[i16; HIDDEN_SIZE]; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator {
            values: [[0; HIDDEN_SIZE]; 2],
        }
    }
}

impl Accumulator {
    /// Recompute both perspectives completely from the given board state.
    pub fn refresh(&mut self, pos: &Position, net: &NnueNetwork) {
        self.values[0] = net.ft_bias;
        self.values[1] = net.ft_bias;
        for p_idx in 0..12 {
            let piece = unsafe { std::mem::transmute::<u8, Piece>(p_idx as u8) };
            let mut bb = pos.pieces[p_idx];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                self.add_feature(0, feature_index(0, piece, sq), net);
                self.add_feature(1, feature_index(1, piece, sq), net);
            }
        }
    }

    #[inline(always)]
    fn add_feature(&mut self, persp: usize, feat: usize, net: &NnueNetwork) {
        let row = net.feature_row(feat);
        let acc = &mut self.values[persp];
        for i in 0..HIDDEN_SIZE {
            acc[i] = acc[i].wrapping_add(row[i]);
        }
    }

    #[inline(always)]
    fn sub_feature(&mut self, persp: usize, feat: usize, net: &NnueNetwork) {
        let row = net.feature_row(feat);
        let acc = &mut self.values[persp];
        for i in 0..HIDDEN_SIZE {
            acc[i] = acc[i].wrapping_sub(row[i]);
        }
    }

    /// Incrementally update `self` from `parent` given the move `mv` made on `pos_before`.
    /// Handles normal moves, captures, promotions, en passant, and castling identically to `refresh`.
    #[inline]
    pub fn update_from_move(
        &mut self,
        parent: &Accumulator,
        pos_before: &Position,
        mv: Move,
        net: &NnueNetwork,
    ) {
        self.values = parent.values;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = pos_before.piece_at(from);
        let color = moving.color();

        // Remove moving piece from `from`
        self.sub_feature(0, feature_index(0, moving, from), net);
        self.sub_feature(1, feature_index(1, moving, from), net);

        // Handle capture (normal or en passant)
        if mv.is_ep() {
            let cap_sq = if color == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            let cap_piece = Piece::new(color.flip(), PieceType::Pawn);
            self.sub_feature(0, feature_index(0, cap_piece, cap_sq), net);
            self.sub_feature(1, feature_index(1, cap_piece, cap_sq), net);
        } else {
            let captured = pos_before.piece_at(to);
            if captured.is_some() {
                self.sub_feature(0, feature_index(0, captured, to), net);
                self.sub_feature(1, feature_index(1, captured, to), net);
            }
        }

        // Add destination piece (or promoted piece)
        let placed = if mv.is_promo() {
            Piece::new(color, mv.promo_piece())
        } else {
            moving
        };
        self.add_feature(0, feature_index(0, placed, to), net);
        self.add_feature(1, feature_index(1, placed, to), net);

        // Handle castling rook shift
        if mv.is_castle() {
            let rook = Piece::new(color, PieceType::Rook);
            let (r_from, r_to) = match to.0 {
                6 => (Square(7), Square(5)),   // White O-O
                2 => (Square(0), Square(3)),   // White O-O-O
                62 => (Square(63), Square(61)), // Black O-O
                58 => (Square(56), Square(59)), // Black O-O-O
                _ => (Square(0), Square(0)),
            };
            self.sub_feature(0, feature_index(0, rook, r_from), net);
            self.sub_feature(1, feature_index(1, rook, r_from), net);
            self.add_feature(0, feature_index(0, rook, r_to), net);
            self.add_feature(1, feature_index(1, rook, r_to), net);
        }
    }

    /// Evaluate the position from side-to-move's perspective (centipawns) using quantized SCReLU.
    #[inline]
    pub fn evaluate(&self, stm: Color, net: &NnueNetwork) -> Score {
        let us = &self.values[stm as usize];
        let them = &self.values[stm.flip() as usize];
        let mut sum: i64 = 0;

        for i in 0..HIDDEN_SIZE {
            let u = (us[i] as i32).clamp(0, QA);
            let t = (them[i] as i32).clamp(0, QA);
            sum += (u * net.out_weights[i] as i32) as i64 * u as i64;
            sum += (t * net.out_weights[HIDDEN_SIZE + i] as i32) as i64 * t as i64;
        }

        // Dequantize: sum is scaled by QA*QA*QB, out_bias is scaled by QA*QB
        let q = (sum / QA as i64) + net.out_bias as i64;
        let eval = (q * EVAL_SCALE as i64) / (QA as i64 * QB as i64);
        (eval as Score).clamp(-28_000, 28_000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_moves, MoveList};

    fn dummy_net() -> NnueNetwork {
        let mut ft_weights = Box::new([0i16; INPUT_SIZE * HIDDEN_SIZE]);
        for i in 0..ft_weights.len() {
            ft_weights[i] = (((i * 37 + 13) % 200) as i16) - 100;
        }
        let mut ft_bias = [0i16; HIDDEN_SIZE];
        for i in 0..HIDDEN_SIZE {
            ft_bias[i] = ((i * 7) % 50) as i16 - 25;
        }
        let mut out_weights = [0i16; HIDDEN_SIZE * 2];
        for i in 0..HIDDEN_SIZE * 2 {
            out_weights[i] = ((i * 11) % 80) as i16 - 40;
        }
        NnueNetwork {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias: 12,
        }
    }

    #[test]
    fn roundtrip_bytes() {
        let net = dummy_net();
        let bytes = net.to_bytes();
        let loaded = NnueNetwork::from_bytes(&bytes).expect("parse ok");
        assert_eq!(loaded.out_bias, net.out_bias);
        assert_eq!(loaded.ft_bias[5], net.ft_bias[5]);
        assert_eq!(loaded.ft_weights[12345], net.ft_weights[12345]);
        assert_eq!(loaded.out_weights[300], net.out_weights[300]);
    }

    #[test]
    fn incremental_matches_refresh_on_special_moves() {
        let net = dummy_net();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // castling & captures
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",         // en passant
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",                              // promotions
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut root_acc = Accumulator::default();
            root_acc.refresh(&pos, &net);

            let mut list = MoveList::new();
            generate_moves::<false>(&pos, &mut list);
            for i in 0..list.len() {
                let mv = list.get(i);
                let mut inc_acc = Accumulator::default();
                inc_acc.update_from_move(&root_acc, &pos, mv, &net);
                if !pos.make_move(mv) {
                    continue;
                }
                let mut ref_acc = Accumulator::default();
                ref_acc.refresh(&pos, &net);
                assert_eq!(
                    inc_acc.values, ref_acc.values,
                    "Mismatch on fen={fen} mv={}",
                    mv.to_uci()
                );
                assert_eq!(
                    inc_acc.evaluate(pos.side, &net),
                    ref_acc.evaluate(pos.side, &net)
                );
                pos.unmake_move(mv);
            }
        }
    }
}
