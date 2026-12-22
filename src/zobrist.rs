//! Deterministic Zobrist hashing tables for positions and pawn structures.

use std::sync::OnceLock;

pub struct ZobristKeys {
    pub pieces: [[u64; 64]; 12],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

static KEYS: OnceLock<ZobristKeys> = OnceLock::new();

#[inline]
fn next_rand(state: &mut u64) -> u64 {
    // SplitMix64 deterministic generator
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn keys() -> &'static ZobristKeys {
    KEYS.get_or_init(|| {
        let mut rng = 0x4B52_5956_4558_2026u64; // "KRYVEX" seed
        let mut pieces = [[0u64; 64]; 12];
        for p in &mut pieces {
            for sq in p.iter_mut() {
                *sq = next_rand(&mut rng);
            }
        }
        let side = next_rand(&mut rng);
        let mut castling = [0u64; 16];
        for c in &mut castling {
            *c = next_rand(&mut rng);
        }
        let mut ep_file = [0u64; 8];
        for ep in &mut ep_file {
            *ep = next_rand(&mut rng);
        }
        ZobristKeys {
            pieces,
            side,
            castling,
            ep_file,
        }
    })
}
