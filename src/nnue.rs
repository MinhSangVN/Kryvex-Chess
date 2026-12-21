//! Quantized SCReLU Perspective NNUE with AVX-512 / AVX2 SIMD & 8 Output Buckets (Kryvex 5.0).
//!
//! Architecture (Format v3): `(768 -> 512) x 2 -> 8` (piece-count output buckets).
//! - Activation: SCReLU — `clamp(x, 0, QA)^2` with `QA = 255`, `QB = 64`, `EVAL_SCALE = 400`.
//! - Optimizations:
//!   - Explicit AVX-512BW SIMD (32 x i16 lanes/op — 2x wider than AVX2, same 16 iterations!)
//!   - Automatic AVX2 fallback (16 x i16 lanes/op) and portable scalar fallback (ARM64).
//!   - Fused single-pass `add_sub` / `add_sub_sub` / `add_add_sub_sub` accumulator updates.
//!   - Compact ~795 KB weight file fitting cleanly in CPU L2 cache.

use std::fs;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::{Color, Move, Piece, PieceType, Score, Square};

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 512;
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const MAGIC: &[u8; 4] = b"KRVN";
pub const FORMAT_VERSION_V3: u32 = 3;
pub const DEFAULT_WEIGHTS_PATH: &str = "assets/kryvex.nnue";

/// Select output bucket `[0..8)` by total piece count (2..=32).
#[inline(always)]
pub fn output_bucket(piece_count: usize) -> usize {
    let divisor = (32 - 2 + OUTPUT_BUCKETS) / OUTPUT_BUCKETS; // 4
    (piece_count.saturating_sub(2) / divisor).min(OUTPUT_BUCKETS - 1)
}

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
    /// Output weights per bucket: `[bucket][0..HL]` stm, `[bucket][HL..2*HL]` nstm.
    pub out_weights: Box<[[i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS]>,
    pub out_bias: [i16; OUTPUT_BUCKETS],
}

impl NnueNetwork {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let header_len = 4 + 5 * 4;
        if data.len() < header_len {
            return Err("NNUE file too short".to_string());
        }
        if &data[0..4] != MAGIC {
            return Err("invalid NNUE magic header (expected KRVN)".to_string());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let version = read_u32(4);
        let hidden = read_u32(8) as usize;
        if version != FORMAT_VERSION_V3 {
            return Err(format!(
                "unsupported NNUE version: {version} (expected {FORMAT_VERSION_V3})"
            ));
        }
        if hidden != HIDDEN_SIZE {
            return Err(format!(
                "unsupported NNUE hidden size: {hidden} (expected {HIDDEN_SIZE})"
            ));
        }

        let payload_i16 =
            INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * (HIDDEN_SIZE * 2 + 1);
        let expected_len = header_len + payload_i16 * 2;
        if data.len() != expected_len {
            return Err(format!(
                "invalid NNUE byte length: got {}, expected {}",
                data.len(),
                expected_len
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

        let mut out_weights = Box::new([[0i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS]);
        let mut out_bias = [0i16; OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            for v in out_weights[b].iter_mut() {
                // Guarantee |w| <= 127 so mullo_epi16(u, w) NEVER overflows!
                *v = next_i16().clamp(-127, 127);
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            out_bias[b] = next_i16();
        }

        Ok(NnueNetwork {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let payload_i16 =
            INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * (HIDDEN_SIZE * 2 + 1);
        let mut out = Vec::with_capacity(24 + payload_i16 * 2);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION_V3.to_le_bytes());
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
        for b in 0..OUTPUT_BUCKETS {
            for &w in self.out_weights[b].iter() {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &ob in self.out_bias.iter() {
            out.extend_from_slice(&ob.to_le_bytes());
        }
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

static DEFAULT_NET: OnceLock<Option<NnueNetwork>> = OnceLock::new();
static CUSTOM_NET: RwLock<Option<NnueNetwork>> = RwLock::new(None);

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

// === Fused AVX-512BW / AVX2 / Scalar kernels ===

#[inline(always)]
fn add_row_inplace(acc: &mut [i16; HIDDEN_SIZE], row: &[i16; HIDDEN_SIZE]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let a = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
            let r = _mm512_loadu_si512(row.as_ptr().add(i) as *const __m512i);
            _mm512_storeu_si512(acc.as_mut_ptr().add(i) as *mut __m512i, _mm512_add_epi16(a, r));
            i += 32;
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
            let r = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, _mm256_add_epi16(a, r));
            i += 16;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..HIDDEN_SIZE {
            acc[i] = acc[i].wrapping_add(row[i]);
        }
    }
}

#[inline(always)]
fn fused_add_sub(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    add: &[i16; HIDDEN_SIZE],
    sub: &[i16; HIDDEN_SIZE],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i);
            let a = _mm512_loadu_si512(add.as_ptr().add(i) as *const __m512i);
            let b = _mm512_loadu_si512(sub.as_ptr().add(i) as *const __m512i);
            let res = _mm512_sub_epi16(_mm512_add_epi16(s, a), b);
            _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut __m512i, res);
            i += 32;
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let a = _mm256_loadu_si256(add.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(sub.as_ptr().add(i) as *const __m256i);
            let res = _mm256_sub_epi16(_mm256_add_epi16(s, a), b);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, res);
            i += 16;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..HIDDEN_SIZE {
            dst[i] = src[i].wrapping_add(add[i]).wrapping_sub(sub[i]);
        }
    }
}

#[inline(always)]
fn fused_add_sub_sub(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    add: &[i16; HIDDEN_SIZE],
    sub1: &[i16; HIDDEN_SIZE],
    sub2: &[i16; HIDDEN_SIZE],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i);
            let a = _mm512_loadu_si512(add.as_ptr().add(i) as *const __m512i);
            let b = _mm512_loadu_si512(sub1.as_ptr().add(i) as *const __m512i);
            let c = _mm512_loadu_si512(sub2.as_ptr().add(i) as *const __m512i);
            let res = _mm512_sub_epi16(_mm512_sub_epi16(_mm512_add_epi16(s, a), b), c);
            _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut __m512i, res);
            i += 32;
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let a = _mm256_loadu_si256(add.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(sub1.as_ptr().add(i) as *const __m256i);
            let c = _mm256_loadu_si256(sub2.as_ptr().add(i) as *const __m256i);
            let res = _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(s, a), b), c);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, res);
            i += 16;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..HIDDEN_SIZE {
            dst[i] = src[i]
                .wrapping_add(add[i])
                .wrapping_sub(sub1[i])
                .wrapping_sub(sub2[i]);
        }
    }
}

#[inline(always)]
fn fused_add_add_sub_sub(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    add1: &[i16; HIDDEN_SIZE],
    add2: &[i16; HIDDEN_SIZE],
    sub1: &[i16; HIDDEN_SIZE],
    sub2: &[i16; HIDDEN_SIZE],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i);
            let a1 = _mm512_loadu_si512(add1.as_ptr().add(i) as *const __m512i);
            let a2 = _mm512_loadu_si512(add2.as_ptr().add(i) as *const __m512i);
            let b1 = _mm512_loadu_si512(sub1.as_ptr().add(i) as *const __m512i);
            let b2 = _mm512_loadu_si512(sub2.as_ptr().add(i) as *const __m512i);
            let res = _mm512_sub_epi16(
                _mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(s, a1), a2), b1),
                b2,
            );
            _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut __m512i, res);
            i += 32;
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            let a1 = _mm256_loadu_si256(add1.as_ptr().add(i) as *const __m256i);
            let a2 = _mm256_loadu_si256(add2.as_ptr().add(i) as *const __m256i);
            let b1 = _mm256_loadu_si256(sub1.as_ptr().add(i) as *const __m256i);
            let b2 = _mm256_loadu_si256(sub2.as_ptr().add(i) as *const __m256i);
            let res = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(s, a1), a2), b1),
                b2,
            );
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, res);
            i += 16;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..HIDDEN_SIZE {
            dst[i] = src[i]
                .wrapping_add(add1[i])
                .wrapping_add(add2[i])
                .wrapping_sub(sub1[i])
                .wrapping_sub(sub2[i]);
        }
    }
}

#[inline(always)]
fn screlu_dot(
    us: &[i16; HIDDEN_SIZE],
    them: &[i16; HIDDEN_SIZE],
    weights: &[i16; HIDDEN_SIZE * 2],
) -> i64 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm512_setzero_si512();
        let qa_v = _mm512_set1_epi16(QA as i16);
        let mut acc = _mm512_setzero_si512();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let u = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(us.as_ptr().add(i) as *const __m512i), zero),
                qa_v,
            );
            let wu = _mm512_loadu_si512(weights.as_ptr().add(i) as *const __m512i);
            let p_u = _mm512_madd_epi16(_mm512_mullo_epi16(u, wu), u);

            let t = _mm512_min_epi16(
                _mm512_max_epi16(
                    _mm512_loadu_si512(them.as_ptr().add(i) as *const __m512i),
                    zero,
                ),
                qa_v,
            );
            let wt = _mm512_loadu_si512(weights.as_ptr().add(HIDDEN_SIZE + i) as *const __m512i);
            let p_t = _mm512_madd_epi16(_mm512_mullo_epi16(t, wt), t);

            acc = _mm512_add_epi32(acc, _mm512_add_epi32(p_u, p_t));
            i += 32;
        }
        let mut lanes = [0i32; 16];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
        let mut sum = 0i64;
        for &v in &lanes {
            sum += v as i64;
        }
        return sum;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let qa_v = _mm256_set1_epi16(QA as i16);
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let u = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(us.as_ptr().add(i) as *const __m256i), zero),
                qa_v,
            );
            let wu = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
            let p_u = _mm256_madd_epi16(_mm256_mullo_epi16(u, wu), u);

            let t = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(them.as_ptr().add(i) as *const __m256i),
                    zero,
                ),
                qa_v,
            );
            let wt = _mm256_loadu_si256(weights.as_ptr().add(HIDDEN_SIZE + i) as *const __m256i);
            let p_t = _mm256_madd_epi16(_mm256_mullo_epi16(t, wt), t);

            acc = _mm256_add_epi32(acc, _mm256_add_epi32(p_u, p_t));
            i += 16;
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        let mut sum = 0i64;
        for &v in &lanes {
            sum += v as i64;
        }
        return sum;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut sum: i64 = 0;
        for i in 0..HIDDEN_SIZE {
            let u = (us[i] as i32).clamp(0, QA);
            let t = (them[i] as i32).clamp(0, QA);
            sum += (u * weights[i] as i32) as i64 * u as i64;
            sum += (t * weights[HIDDEN_SIZE + i] as i32) as i64 * t as i64;
        }
        sum
    }
}

/// Dual-perspective hidden accumulator (`[0]` = White view, `[1]` = Black view).
#[derive(Clone)]
#[repr(align(64))]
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
    pub fn refresh(&mut self, pos: &Position, net: &NnueNetwork) {
        self.values[0] = net.ft_bias;
        self.values[1] = net.ft_bias;
        for p_idx in 0..12 {
            let piece = unsafe { std::mem::transmute::<u8, Piece>(p_idx as u8) };
            let mut bb = pos.pieces[p_idx];
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                add_row_inplace(&mut self.values[0], net.feature_row(feature_index(0, piece, sq)));
                add_row_inplace(&mut self.values[1], net.feature_row(feature_index(1, piece, sq)));
            }
        }
    }

    #[inline]
    pub fn update_from_move(
        &mut self,
        parent: &Accumulator,
        pos_before: &Position,
        mv: Move,
        net: &NnueNetwork,
    ) {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = pos_before.piece_at(from);
        let color = moving.color();
        let placed = if mv.is_promo() {
            Piece::new(color, mv.promo_piece())
        } else {
            moving
        };

        if mv.is_castle() {
            let rook = Piece::new(color, PieceType::Rook);
            let (r_from, r_to) = match to.0 {
                6 => (Square(7), Square(5)),
                2 => (Square(0), Square(3)),
                62 => (Square(63), Square(61)),
                58 => (Square(56), Square(59)),
                _ => (Square(0), Square(0)),
            };
            for p in 0..2 {
                fused_add_add_sub_sub(
                    &mut self.values[p],
                    &parent.values[p],
                    net.feature_row(feature_index(p, placed, to)),
                    net.feature_row(feature_index(p, rook, r_to)),
                    net.feature_row(feature_index(p, moving, from)),
                    net.feature_row(feature_index(p, rook, r_from)),
                );
            }
            return;
        }

        if mv.is_ep() {
            let cap_sq = if color == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            let cap_piece = Piece::new(color.flip(), PieceType::Pawn);
            for p in 0..2 {
                fused_add_sub_sub(
                    &mut self.values[p],
                    &parent.values[p],
                    net.feature_row(feature_index(p, placed, to)),
                    net.feature_row(feature_index(p, moving, from)),
                    net.feature_row(feature_index(p, cap_piece, cap_sq)),
                );
            }
            return;
        }

        let captured = pos_before.piece_at(to);
        if captured.is_some() {
            for p in 0..2 {
                fused_add_sub_sub(
                    &mut self.values[p],
                    &parent.values[p],
                    net.feature_row(feature_index(p, placed, to)),
                    net.feature_row(feature_index(p, moving, from)),
                    net.feature_row(feature_index(p, captured, to)),
                );
            }
        } else {
            for p in 0..2 {
                fused_add_sub(
                    &mut self.values[p],
                    &parent.values[p],
                    net.feature_row(feature_index(p, placed, to)),
                    net.feature_row(feature_index(p, moving, from)),
                );
            }
        }
    }

    #[inline]
    pub fn evaluate(&self, stm: Color, piece_count: usize, net: &NnueNetwork) -> Score {
        let bucket = output_bucket(piece_count);
        let us = &self.values[stm as usize];
        let them = &self.values[stm.flip() as usize];
        let sum = screlu_dot(us, them, &net.out_weights[bucket]);
        let q = (sum / QA as i64) + net.out_bias[bucket] as i64;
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
        let mut out_weights = Box::new([[0i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS]);
        let mut out_bias = [0i16; OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            for i in 0..HIDDEN_SIZE * 2 {
                out_weights[b][i] = (((i * 11 + b * 17) % 80) as i16) - 40;
            }
            out_bias[b] = 12 + b as i16;
        }
        NnueNetwork {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        }
    }

    #[test]
    fn roundtrip_bytes() {
        let net = dummy_net();
        let bytes = net.to_bytes();
        let loaded = NnueNetwork::from_bytes(&bytes).expect("parse v3 ok");
        assert_eq!(loaded.out_bias, net.out_bias);
        assert_eq!(loaded.ft_bias[5], net.ft_bias[5]);
        assert_eq!(loaded.ft_weights[12345], net.ft_weights[12345]);
        assert_eq!(loaded.out_weights[5][600], net.out_weights[5][600]);
    }

    #[test]
    fn simd_matches_scalar_exact() {
        let net = dummy_net();
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let mut acc = Accumulator::default();
        acc.refresh(&pos, &net);
        let b = output_bucket(pos.occupancy().count_ones() as usize);
        let simd = screlu_dot(&acc.values[0], &acc.values[1], &net.out_weights[b]);
        let mut scalar = 0i64;
        for i in 0..HIDDEN_SIZE {
            let u = (acc.values[0][i] as i32).clamp(0, QA);
            let t = (acc.values[1][i] as i32).clamp(0, QA);
            scalar += (u * net.out_weights[b][i] as i32) as i64 * u as i64;
            scalar += (t * net.out_weights[b][HIDDEN_SIZE + i] as i32) as i64 * t as i64;
        }
        assert_eq!(simd, scalar);
    }

    #[test]
    fn incremental_matches_refresh_on_special_moves() {
        let net = dummy_net();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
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
                let pc = pos.occupancy().count_ones() as usize;
                assert_eq!(
                    inc_acc.evaluate(pos.side, pc, &net),
                    ref_acc.evaluate(pos.side, pc, &net)
                );
                pos.unmake_move(mv);
            }
        }
    }
}
