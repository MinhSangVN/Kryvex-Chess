//! Lockless generation-aware Transposition Table (shared across Lazy SMP threads).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{Move, Score, MATE_BOUND};

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2; // beta cutoff (fail-high)
pub const BOUND_UPPER: u8 = 3; // alpha (fail-low)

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

#[repr(align(16))]
struct Slot {
    key: AtomicU64,
    data: AtomicU64,
}

pub struct TranspositionTable {
    slots: Vec<Slot>,
    mask: usize,
    age: u8,
}

unsafe impl Sync for TranspositionTable {}
unsafe impl Send for TranspositionTable {}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mut tt = TranspositionTable {
            slots: Vec::new(),
            mask: 0,
            age: 0,
        };
        tt.resize(mb);
        tt
    }

    pub fn resize(&mut self, mb: usize) {
        let bytes = mb.max(1) * 1024 * 1024;
        let slot_size = std::mem::size_of::<Slot>();
        let mut count = (bytes / slot_size).max(1024);
        // Round down to power of two for fast bitmask indexing
        count = 1usize << (usize::BITS - 1 - count.leading_zeros());
        self.slots = (0..count)
            .map(|_| Slot {
                key: AtomicU64::new(0),
                data: AtomicU64::new(0),
            })
            .collect();
        self.mask = count - 1;
        self.age = 0;
    }

    pub fn clear(&self) {
        for s in &self.slots {
            s.key.store(0, Ordering::Relaxed);
            s.data.store(0, Ordering::Relaxed);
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
        // Fast Fibonacci/high-bit mix
        ((key as u128 * (self.mask as u128 + 1)) >> 64) as usize
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let idx = self.index(key);
        let slot = unsafe { self.slots.get_unchecked(idx) };
        let k = slot.key.load(Ordering::Relaxed);
        let d = slot.data.load(Ordering::Relaxed);
        if (k ^ d) == key && d != 0 {
            Some(unpack(key, d))
        } else {
            None
        }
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
        let slot = unsafe { self.slots.get_unchecked(idx) };
        let old_k = slot.key.load(Ordering::Relaxed);
        let old_d = slot.data.load(Ordering::Relaxed);
        let same_pos = (old_k ^ old_d) == key && old_d != 0;

        let keep_mv = if mv.is_some() {
            mv
        } else if same_pos {
            Move((old_d & 0xFFFF) as u16)
        } else {
            Move::NONE
        };

        let replace = if !same_pos {
            let old_entry = unpack(old_k ^ old_d, old_d);
            old_d == 0
                || old_entry.age != self.age
                || bound == BOUND_EXACT
                || depth as i32 + 2 >= old_entry.depth as i32
        } else {
            let old_depth = ((old_d >> 48) & 0xFF) as u8 as i8;
            bound == BOUND_EXACT || depth + 3 >= old_depth
        };

        if replace {
            let d = pack(keep_mv, score, static_eval, depth, bound, self.age, is_pv);
            slot.key.store(key ^ d, Ordering::Relaxed);
            slot.data.store(d, Ordering::Relaxed);
        }
    }

    pub fn hashfull(&self) -> usize {
        let sample = self.slots.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let mut used = 0usize;
        for s in &self.slots[..sample] {
            let d = s.data.load(Ordering::Relaxed);
            if d != 0 && (((d >> 59) & 0x1F) as u8) == self.age {
                used += 1;
            }
        }
        (used * 1000) / sample
    }

    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let idx = self.index(key);
            let ptr = self.slots.as_ptr().add(idx) as *const i8;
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
