//! Lockless 2-bucket cache-aligned Transposition Table (32 bytes per cluster).
//!
//! Each cluster holds 2 packed atomic (key, data) pairs inside half a cache
//! line, cutting hash collisions while staying fast at every probe/store.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{Move, Score, MATE_BOUND};

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2; // beta cutoff (fail-high)
pub const BOUND_UPPER: u8 = 3; // alpha (fail-low)

const CLUSTER_SIZE: usize = 2;

#[derive(Copy, Clone, Debug, Default)]
pub struct TTEntry {
    pub key: u64,
    pub mv: Move,
    pub score: i16,
    pub static_eval: i16,
    pub depth: i8,
    pub bound: u8,
    pub age: u8,
    pub is_pv: bool,
}

/// Packed payload stored atomically alongside XOR-folded key for tear-free reads/writes:
/// bits  0..16: move (u16)
/// bits 16..32: score (i16)
/// bits 32..48: static_eval (i16)
/// bits 48..56: depth (i8)
/// bits 56..58: bound (u8)
/// bits 58..59: is_pv (1 bit)
/// bits 59..64: age (5 bits)
#[inline]
fn pack(mv: Move, score: i16, eval: i16, depth: i8, bound: u8, age: u8, is_pv: bool) -> u64 {
    let pv_bit = if is_pv { 1u64 } else { 0u64 };
    (mv.0 as u64)
        | ((score as u16 as u64) << 16)
        | ((eval as u16 as u64) << 32)
        | ((depth as u8 as u64) << 48)
        | (((bound & 3) as u64) << 56)
        | (pv_bit << 58)
        | (((age & 0x1F) as u64) << 59)
}

#[inline]
fn unpack(key: u64, data: u64) -> TTEntry {
    TTEntry {
        key,
        mv: Move((data & 0xFFFF) as u16),
        score: ((data >> 16) & 0xFFFF) as u16 as i16,
        static_eval: ((data >> 32) & 0xFFFF) as u16 as i16,
        depth: ((data >> 48) & 0xFF) as u8 as i8,
        bound: ((data >> 56) & 3) as u8,
        is_pv: ((data >> 58) & 1) != 0,
        age: ((data >> 59) & 0x1F) as u8,
    }
}

struct Slot {
    key: AtomicU64,
    data: AtomicU64,
}

#[repr(align(32))]
struct Cluster {
    slots: [Slot; CLUSTER_SIZE],
}

pub struct TranspositionTable {
    clusters: Vec<Cluster>,
    age: u8,
}

unsafe impl Sync for TranspositionTable {}
unsafe impl Send for TranspositionTable {}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mut tt = TranspositionTable {
            clusters: Vec::new(),
            age: 0,
        };
        tt.resize(mb);
        tt
    }

    pub fn resize(&mut self, mb: usize) {
        let bytes = mb.max(1) * 1024 * 1024;
        let cluster_bytes = std::mem::size_of::<Cluster>();
        let mut count = (bytes / cluster_bytes).max(256);
        count = 1usize << (usize::BITS - 1 - count.leading_zeros());
        self.clusters = (0..count)
            .map(|_| Cluster {
                slots: [
                    Slot { key: AtomicU64::new(0), data: AtomicU64::new(0) },
                    Slot { key: AtomicU64::new(0), data: AtomicU64::new(0) },
                ],
            })
            .collect();
        self.age = 0;
    }

    pub fn clear(&self) {
        for c in &self.clusters {
            for s in &c.slots {
                s.key.store(0, Ordering::Relaxed);
                s.data.store(0, Ordering::Relaxed);
            }
        }
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1) & 0x1F;
    }

    #[inline]
    pub fn current_age(&self) -> u8 {
        self.age
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * (self.clusters.len() as u128)) >> 64) as usize
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let idx = self.index(key);
        let cluster = unsafe { self.clusters.get_unchecked(idx) };
        for s in &cluster.slots {
            let k = s.key.load(Ordering::Relaxed);
            let d = s.data.load(Ordering::Relaxed);
            if d != 0 && (k ^ d) == key {
                return Some(unpack(key, d));
            }
        }
        None
    }

    #[inline]
    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: i16,
        static_eval: i16,
        depth: i8,
        bound: u8,
        is_pv: bool,
    ) {
        let idx = self.index(key);
        let cluster = unsafe { self.clusters.get_unchecked(idx) };

        let mut replace_idx = 0usize;
        let mut worst_score = i32::MAX;
        let mut old_mv = Move::NONE;
        let mut found_same = false;

        for (i, s) in cluster.slots.iter().enumerate() {
            let k = s.key.load(Ordering::Relaxed);
            let d = s.data.load(Ordering::Relaxed);
            if d == 0 {
                replace_idx = i;
                break;
            }
            if (k ^ d) == key {
                let old_entry = unpack(key, d);
                old_mv = old_entry.mv;
                found_same = true;
                replace_idx = i;
                // Keep deeper exact/PV entries unless new info is exact or sufficiently deep
                if bound != BOUND_EXACT
                    && old_entry.bound == BOUND_EXACT
                    && (depth as i32) + 3 < old_entry.depth as i32
                {
                    return;
                }
                if bound != BOUND_EXACT
                    && (depth as i32) + 4 < old_entry.depth as i32
                    && old_entry.age == self.age
                {
                    return;
                }
                break;
            }
            let e_depth = ((d >> 48) & 0xFF) as u8 as i8 as i32;
            let e_bound = ((d >> 56) & 0x3) as u8;
            let e_pv = ((d >> 58) & 0x1) != 0;
            let e_age = ((d >> 59) & 0x1F) as u8;
            let age_diff = ((self.age.wrapping_sub(e_age)) & 0x1F) as i32;
            let value = e_depth * 2
                - age_diff * 8
                + if e_pv { 4 } else { 0 }
                + if e_bound == BOUND_EXACT { 2 } else { 0 };
            if value < worst_score {
                worst_score = value;
                replace_idx = i;
            }
        }

        let keep_mv = if mv.is_some() {
            mv
        } else if found_same {
            old_mv
        } else {
            Move::NONE
        };

        let d = pack(keep_mv, score, static_eval, depth, bound, self.age, is_pv);
        let slot = &cluster.slots[replace_idx];
        slot.key.store(key ^ d, Ordering::Relaxed);
        slot.data.store(d, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let sample = self.clusters.len().min(250);
        if sample == 0 {
            return 0;
        }
        let mut used = 0usize;
        for c in &self.clusters[..sample] {
            for s in &c.slots {
                let d = s.data.load(Ordering::Relaxed);
                if d != 0 && (((d >> 59) & 0x1F) as u8) == self.age {
                    used += 1;
                }
            }
        }
        (used * 1000) / (sample * CLUSTER_SIZE)
    }

    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let idx = self.index(key);
            let ptr = self.clusters.as_ptr().add(idx) as *const i8;
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
}

#[inline]
pub fn is_valid_tt_cutoff(entry: &TTEntry, depth: i32, alpha: Score, beta: Score, ply: usize) -> Option<Score> {
    if (entry.depth as i32) < depth {
        return None;
    }
    let score = crate::types::score_from_tt(entry.score, ply);
    match entry.bound {
        BOUND_EXACT => Some(score),
        BOUND_LOWER if score >= beta => Some(score),
        BOUND_UPPER if score <= alpha => Some(score),
        _ => None,
    }
}

pub const _KEEP_MATE_BOUND: Score = MATE_BOUND;
