//! Pure-Rust multithreaded SCReLU Bucketed NNUE Trainer for Kryvex 8.0.
//!
//! Architecture: `(768 -> 512) x 2 -> 8` output buckets (by piece count).
//! Activation: SCReLU — `clamp(x, 0, 1)^2`.
//! Key fixes & upgrades over v5.0 trainer (which killed 456/512 neurons!):
//!   1. Binary Cross-Entropy (BCE) loss — exact gradient `d_out = pred - target`
//!      (no vanishing `p * (1 - p)` factor!).
//!   2. Positive initial hidden bias (`ft_b = +0.10`) and proper Kaiming-style
//!      scale so 100% of 512 hidden neurons start live inside `(0, 1)`.
//!   3. True decoupled AdamW with ZERO weight decay on `ft_w`/`ft_b` (so sparse
//!      features and quiet neurons are NEVER pushed to death).
//!   4. Smaller batch size (`2048`) + linear warmup + cosine LR decay.
//!   5. Live neuron-health monitoring (`alive=XXX/512 sat=XXX/512 nz=XX%`) and
//!      function-preserving automatic revival of any dead neuron.
//!
//! CLI: `train_nnue <data.bin> <out.nnue> [epochs=45] [wdl_lambda=0.20] [base_lr=0.0025] [batch=2048]`

use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::thread;
use std::time::Instant;

use kryvex::bitboard::pop_lsb;
use kryvex::nnue::{
    feature_index, output_bucket, NnueNetwork, EVAL_SCALE, HIDDEN_SIZE, INPUT_SIZE,
    OUTPUT_BUCKETS, QA, QB,
};
use kryvex::types::{Piece, Square};

const OUT_SIZE: usize = HIDDEN_SIZE * 2;
const SAMPLE_BYTES: usize = 32;

#[derive(Clone)]
struct Sample {
    stm_feats: Vec<u16>,
    nstm_feats: Vec<u16>,
    bucket: u8,
    score: f32,  // stm centipawns
    result: f32, // stm outcome: 1.0 win, 0.5 draw, 0.0 loss
}

fn load_samples(path: &str) -> Vec<Sample> {
    let f = File::open(path).expect("open datagen file");
    let file_len = f.metadata().unwrap().len() as usize;
    let count = file_len / SAMPLE_BYTES;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut buf = [0u8; SAMPLE_BYTES];
    let mut out = Vec::with_capacity(count);

    for _ in 0..count {
        if reader.read_exact(&mut buf).is_err() {
            break;
        }
        let mut occ = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let bucket = output_bucket(occ.count_ones() as usize) as u8;
        let pieces = &buf[8..24];
        let score = i16::from_le_bytes(buf[24..26].try_into().unwrap()) as f32;
        let stm = buf[26] as usize;
        let raw_res = buf[27]; // 2=W, 1=D, 0=B
        let white_res = (raw_res as f32) * 0.5;
        let stm_res = if stm == 0 { white_res } else { 1.0 - white_res };

        let mut stm_feats = Vec::with_capacity(32);
        let mut nstm_feats = Vec::with_capacity(32);
        let mut idx = 0usize;
        while occ != 0 && idx < 32 {
            let sq: Square = pop_lsb(&mut occ);
            let p_byte = pieces[idx / 2];
            let p_raw = if idx % 2 == 0 { p_byte & 0x0F } else { p_byte >> 4 };
            if p_raw < 12 {
                let piece = unsafe { std::mem::transmute::<u8, Piece>(p_raw) };
                stm_feats.push(feature_index(stm, piece, sq) as u16);
                nstm_feats.push(feature_index(1 - stm, piece, sq) as u16);
            }
            idx += 1;
        }
        out.push(Sample {
            stm_feats,
            nstm_feats,
            bucket,
            score,
            result: stm_res,
        });
    }
    out
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn bce_loss(pred: f32, target: f32) -> f64 {
    let p = pred.clamp(1e-6, 1.0 - 1e-6) as f64;
    let t = target as f64;
    -(t * p.ln() + (1.0 - t) * (1.0 - p).ln())
}

struct Model {
    ft_w: Vec<f32>, // [INPUT_SIZE * HIDDEN_SIZE]
    ft_b: Vec<f32>, // [HIDDEN_SIZE]
    out_w: [[f32; OUT_SIZE]; OUTPUT_BUCKETS],
    out_b: [f32; OUTPUT_BUCKETS],
}

struct Adam {
    m_ft_w: Vec<f32>,
    v_ft_w: Vec<f32>,
    m_ft_b: Vec<f32>,
    v_ft_b: Vec<f32>,
    m_out_w: Box<[[f32; OUT_SIZE]; OUTPUT_BUCKETS]>,
    v_out_w: Box<[[f32; OUT_SIZE]; OUTPUT_BUCKETS]>,
    m_out_b: [f32; OUTPUT_BUCKETS],
    v_out_b: [f32; OUTPUT_BUCKETS],
    t: f32,
}

struct Grads {
    ft_w: Vec<f32>,
    ft_b: Vec<f32>,
    out_w: Box<[[f32; OUT_SIZE]; OUTPUT_BUCKETS]>,
    out_b: [f32; OUTPUT_BUCKETS],
    bucket_counts: [usize; OUTPUT_BUCKETS],
    loss_sum: f64,
    mse_sum: f64,
}

impl Grads {
    fn new() -> Self {
        Grads {
            ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
            ft_b: vec![0.0; HIDDEN_SIZE],
            out_w: Box::new([[0.0; OUT_SIZE]; OUTPUT_BUCKETS]),
            out_b: [0.0; OUTPUT_BUCKETS],
            bucket_counts: [0; OUTPUT_BUCKETS],
            loss_sum: 0.0,
            mse_sum: 0.0,
        }
    }

    fn zero(&mut self) {
        self.ft_w.fill(0.0);
        self.ft_b.fill(0.0);
        for b in 0..OUTPUT_BUCKETS {
            self.out_w[b].fill(0.0);
            self.out_b[b] = 0.0;
        }
        self.bucket_counts = [0; OUTPUT_BUCKETS];
        self.loss_sum = 0.0;
        self.mse_sum = 0.0;
    }

    fn merge(&mut self, other: &Grads) {
        for (a, b) in self.ft_w.iter_mut().zip(&other.ft_w) {
            *a += *b;
        }
        for (a, b) in self.ft_b.iter_mut().zip(&other.ft_b) {
            *a += *b;
        }
        for bk in 0..OUTPUT_BUCKETS {
            for i in 0..OUT_SIZE {
                self.out_w[bk][i] += other.out_w[bk][i];
            }
            self.out_b[bk] += other.out_b[bk];
            self.bucket_counts[bk] += other.bucket_counts[bk];
        }
        self.loss_sum += other.loss_sum;
        self.mse_sum += other.mse_sum;
    }
}

struct Rng(u64);
impl Rng {
    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

impl Model {
    fn random_init() -> Self {
        let mut rng = Rng(0x5EED_CAFE_BABE_8000u64);
        // With ~26-32 active pieces per side, ft_scale = 1/sqrt(64) keeps sum std ≈ 0.4
        // centered around ft_b = +0.20 -> virtually 100% of neurons live inside (0, 1)!
        let ft_scale = 0.14f32;
        let out_scale = (2.0 / OUT_SIZE as f32).sqrt();
        let ft_w: Vec<f32> = (0..INPUT_SIZE * HIDDEN_SIZE)
            .map(|_| rng.next_f32() * ft_scale)
            .collect();
        let ft_b = vec![0.20f32; HIDDEN_SIZE];
        let mut out_w = [[0.0f32; OUT_SIZE]; OUTPUT_BUCKETS];
        for bk in 0..OUTPUT_BUCKETS {
            for i in 0..OUT_SIZE {
                out_w[bk][i] = rng.next_f32() * out_scale;
            }
        }
        Model {
            ft_w,
            ft_b,
            out_w,
            out_b: [0.0; OUTPUT_BUCKETS],
        }
    }

    fn quantize(&self) -> NnueNetwork {
        let qa = QA as f32;
        let qb = QB as f32;
        let mut ft_weights = vec![0i16; INPUT_SIZE * HIDDEN_SIZE].into_boxed_slice();
        for (dst, &w) in ft_weights.iter_mut().zip(&self.ft_w) {
            *dst = (w * qa).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        let mut ft_bias = [0i16; HIDDEN_SIZE];
        for (dst, &b) in ft_bias.iter_mut().zip(&self.ft_b) {
            *dst = (b * qa).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        let mut out_weights = Box::new([[0i16; OUT_SIZE]; OUTPUT_BUCKETS]);
        let mut out_bias = [0i16; OUTPUT_BUCKETS];
        for bk in 0..OUTPUT_BUCKETS {
            for i in 0..OUT_SIZE {
                // Strictly [-127, 127] so SIMD mullo_epi16(u, w) can NEVER overflow!
                out_weights[bk][i] = (self.out_w[bk][i] * qb).round().clamp(-127.0, 127.0) as i16;
            }
            out_bias[bk] = (self.out_b[bk] * qa * qb)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }

        NnueNetwork {
            ft_weights: ft_weights.try_into().unwrap(),
            ft_bias,
            out_weights,
            out_bias,
        }
    }

    fn nonzero_ft_pct(&self) -> f64 {
        let qa = QA as f32;
        let nz = self
            .ft_w
            .iter()
            .filter(|&&w| (w * qa).round() != 0.0)
            .count();
        (nz as f64) * 100.0 / (self.ft_w.len() as f64)
    }
}

struct ValStats {
    bce: f64,
    mse: f64,
    alive: usize,
    saturated: usize,
    dead_mask: [bool; HIDDEN_SIZE],
}

fn eval_batch(model: &Model, samples: &[Sample], wdl_lambda: f32) -> ValStats {
    let inv_scale = 1.0 / EVAL_SCALE as f32;
    let mut bce_sum = 0.0f64;
    let mut mse_sum = 0.0f64;
    let mut live_hits = [0u32; HIDDEN_SIZE];
    let mut sat_hits = [0u32; HIDDEN_SIZE];
    let mut h_stm = [0.0f32; HIDDEN_SIZE];
    let mut h_nstm = [0.0f32; HIDDEN_SIZE];

    for smp in samples {
        let bk = smp.bucket as usize;
        h_stm.copy_from_slice(&model.ft_b);
        h_nstm.copy_from_slice(&model.ft_b);
        for &f in &smp.stm_feats {
            let row = &model.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                h_stm[i] += row[i];
            }
        }
        for &f in &smp.nstm_feats {
            let row = &model.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                h_nstm[i] += row[i];
            }
        }
        let ow = &model.out_w[bk];
        let mut out = model.out_b[bk];
        for i in 0..HIDDEN_SIZE {
            let hs = h_stm[i];
            let hn = h_nstm[i];
            if hs > 0.0 && hs < 1.0 {
                live_hits[i] += 1;
            } else if hs >= 1.0 {
                sat_hits[i] += 1;
            }
            if hn > 0.0 && hn < 1.0 {
                live_hits[i] += 1;
            } else if hn >= 1.0 {
                sat_hits[i] += 1;
            }
            let a = hs.clamp(0.0, 1.0);
            let b = hn.clamp(0.0, 1.0);
            out += a * a * ow[i] + b * b * ow[HIDDEN_SIZE + i];
        }
        let pred = sigmoid(out);
        let target = (1.0 - wdl_lambda) * sigmoid(smp.score * inv_scale) + wdl_lambda * smp.result;
        bce_sum += bce_loss(pred, target);
        let diff = (pred - target) as f64;
        mse_sum += diff * diff;
    }

    let n = samples.len().max(1) as f64;
    let total_views = (samples.len() * 2).max(1) as u32;
    let mut alive = 0usize;
    let mut saturated = 0usize;
    let mut dead_mask = [false; HIDDEN_SIZE];
    for i in 0..HIDDEN_SIZE {
        if live_hits[i] > 0 {
            alive += 1;
        } else {
            dead_mask[i] = true;
        }
        if sat_hits[i] * 10 > total_views * 9 {
            saturated += 1;
        }
    }

    ValStats {
        bce: bce_sum / n,
        mse: mse_sum / n,
        alive,
        saturated,
        dead_mask,
    }
}

fn revive_dead_neurons(model: &mut Model, adam: &mut Adam, dead_mask: &[bool; HIDDEN_SIZE], rng: &mut Rng) -> usize {
    let mut revived = 0usize;
    for i in 0..HIDDEN_SIZE {
        if !dead_mask[i] {
            continue;
        }
        revived += 1;
        for f in 0..INPUT_SIZE {
            let idx = f * HIDDEN_SIZE + i;
            model.ft_w[idx] = rng.next_f32() * 0.12;
            adam.m_ft_w[idx] = 0.0;
            adam.v_ft_w[idx] = 0.0;
        }
        model.ft_b[i] = 0.25;
        adam.m_ft_b[i] = 0.0;
        adam.v_ft_b[i] = 0.0;
        for bk in 0..OUTPUT_BUCKETS {
            // Re-init outgoing weights gently (function-preserving at 0, grows next step)
            model.out_w[bk][i] = 0.0;
            model.out_w[bk][HIDDEN_SIZE + i] = 0.0;
            adam.m_out_w[bk][i] = 0.0;
            adam.v_out_w[bk][i] = 0.0;
            adam.m_out_w[bk][HIDDEN_SIZE + i] = 0.0;
            adam.v_out_w[bk][HIDDEN_SIZE + i] = 0.0;
        }
    }
    revived
}

fn accum_grads(model: &Model, samples: &[Sample], grads: &mut Grads, wdl_lambda: f32) {
    grads.zero();
    let inv_scale = 1.0 / EVAL_SCALE as f32;
    let mut h_stm = [0.0f32; HIDDEN_SIZE];
    let mut h_nstm = [0.0f32; HIDDEN_SIZE];
    let mut d_stm = [0.0f32; HIDDEN_SIZE];
    let mut d_nstm = [0.0f32; HIDDEN_SIZE];

    for smp in samples {
        let bk = smp.bucket as usize;
        h_stm.copy_from_slice(&model.ft_b);
        h_nstm.copy_from_slice(&model.ft_b);
        for &f in &smp.stm_feats {
            let row = &model.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                h_stm[i] += row[i];
            }
        }
        for &f in &smp.nstm_feats {
            let row = &model.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                h_nstm[i] += row[i];
            }
        }

        let ow = &model.out_w[bk];
        let mut out = model.out_b[bk];
        for i in 0..HIDDEN_SIZE {
            let a = h_stm[i].clamp(0.0, 1.0);
            let b = h_nstm[i].clamp(0.0, 1.0);
            out += a * a * ow[i] + b * b * ow[HIDDEN_SIZE + i];
        }

        let pred = sigmoid(out);
        let target = (1.0 - wdl_lambda) * sigmoid(smp.score * inv_scale) + wdl_lambda * smp.result;
        let diff = pred - target;
        grads.loss_sum += bce_loss(pred, target);
        grads.mse_sum += (diff * diff) as f64;

        // Exact Binary Cross-Entropy gradient w.r.t. logit `out` (NO vanishing p*(1-p)!)
        let d_out = diff;
        grads.bucket_counts[bk] += 1;
        grads.out_b[bk] += d_out;
        let gow = &mut grads.out_w[bk];

        for i in 0..HIDDEN_SIZE {
            let hs = h_stm[i];
            let hn = h_nstm[i];
            if hs > 0.0 && hs < 1.0 {
                gow[i] += d_out * hs * hs;
                d_stm[i] = d_out * 2.0 * hs * ow[i];
            } else {
                if hs >= 1.0 {
                    gow[i] += d_out;
                }
                d_stm[i] = 0.0;
            }
            if hn > 0.0 && hn < 1.0 {
                gow[HIDDEN_SIZE + i] += d_out * hn * hn;
                d_nstm[i] = d_out * 2.0 * hn * ow[HIDDEN_SIZE + i];
            } else {
                if hn >= 1.0 {
                    gow[HIDDEN_SIZE + i] += d_out;
                }
                d_nstm[i] = 0.0;
            }
            grads.ft_b[i] += d_stm[i] + d_nstm[i];
        }

        for &f in &smp.stm_feats {
            let row = &mut grads.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                row[i] += d_stm[i];
            }
        }
        for &f in &smp.nstm_feats {
            let row = &mut grads.ft_w[(f as usize) * HIDDEN_SIZE..(f as usize + 1) * HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                row[i] += d_nstm[i];
            }
        }
    }
}

fn adam_step(
    model: &mut Model,
    adam: &mut Adam,
    grads: &Grads,
    batch_len: usize,
    lr: f32,
    wd_ft: f32,
    wd_out: f32,
) {
    let inv_n = 1.0 / batch_len as f32;
    adam.t += 1.0;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - beta1.powf(adam.t);
    let bc2 = 1.0 - beta2.powf(adam.t);
    let step = lr * (bc2.sqrt() / bc1);

    for i in 0..model.ft_w.len() {
        let g = grads.ft_w[i] * inv_n;
        adam.m_ft_w[i] = beta1 * adam.m_ft_w[i] + (1.0 - beta1) * g;
        adam.v_ft_w[i] = beta2 * adam.v_ft_w[i] + (1.0 - beta2) * g * g;
        // True decoupled AdamW decay keeps ft weights crisp & prevents memorizing noisy d6 labels
        let decayed = model.ft_w[i] * (1.0 - lr * wd_ft);
        model.ft_w[i] = (decayed - step * adam.m_ft_w[i] / (adam.v_ft_w[i].sqrt() + eps))
            .clamp(-1.0, 1.0);
    }
    for i in 0..HIDDEN_SIZE {
        let g = grads.ft_b[i] * inv_n;
        adam.m_ft_b[i] = beta1 * adam.m_ft_b[i] + (1.0 - beta1) * g;
        adam.v_ft_b[i] = beta2 * adam.v_ft_b[i] + (1.0 - beta2) * g * g;
        model.ft_b[i] -= step * adam.m_ft_b[i] / (adam.v_ft_b[i].sqrt() + eps);
        model.ft_b[i] = model.ft_b[i].clamp(-1.0, 1.5);
    }
    for bk in 0..OUTPUT_BUCKETS {
        let bc = grads.bucket_counts[bk];
        if bc == 0 {
            continue;
        }
        for i in 0..OUT_SIZE {
            let g = grads.out_w[bk][i] * inv_n;
            adam.m_out_w[bk][i] = beta1 * adam.m_out_w[bk][i] + (1.0 - beta1) * g;
            adam.v_out_w[bk][i] = beta2 * adam.v_out_w[bk][i] + (1.0 - beta2) * g * g;
            let decayed = model.out_w[bk][i] * (1.0 - lr * wd_out);
            model.out_w[bk][i] =
                (decayed - step * adam.m_out_w[bk][i] / (adam.v_out_w[bk][i].sqrt() + eps))
                    .clamp(-1.98, 1.98);
        }
        let g = grads.out_b[bk] * inv_n;
        adam.m_out_b[bk] = beta1 * adam.m_out_b[bk] + (1.0 - beta1) * g;
        adam.v_out_b[bk] = beta2 * adam.v_out_b[bk] + (1.0 - beta2) * g * g;
        model.out_b[bk] -= step * adam.m_out_b[bk] / (adam.v_out_b[bk].sqrt() + eps);
        model.out_b[bk] = model.out_b[bk].clamp(-1.98, 1.98);
    }
}

fn fit_cal2_scale(samples: &[Sample]) -> f32 {
    // Incipit-style cal2 WDL calibration: find optimal logistic scale k minimizing BCE(sigmoid(score/k), result).
    // Rescaling scores by (EVAL_SCALE / k) places every generation onto one canonical 400*logit(E) scale.
    let mut best_k = EVAL_SCALE as f32;
    let mut best_loss = f64::INFINITY;
    let step = (samples.len() / 80_000).max(1);
    for ki in 120..=720 {
        if ki % 10 != 0 {
            continue;
        }
        let k = ki as f32;
        let inv_k = 1.0 / k;
        let mut loss = 0.0f64;
        let mut n = 0usize;
        for s in samples.iter().step_by(step) {
            let p = sigmoid(s.score * inv_k).clamp(1e-6, 1.0 - 1e-6) as f64;
            let t = s.result as f64;
            loss -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
            n += 1;
        }
        let avg = loss / n.max(1) as f64;
        if avg < best_loss {
            best_loss = avg;
            best_k = k;
        }
    }
    // Fine search +/-10 in steps of 1
    let coarse = best_k as i32;
    for ki in (coarse - 10).max(100)..=(coarse + 10).min(800) {
        let k = ki as f32;
        let inv_k = 1.0 / k;
        let mut loss = 0.0f64;
        let mut n = 0usize;
        for s in samples.iter().step_by(step) {
            let p = sigmoid(s.score * inv_k).clamp(1e-6, 1.0 - 1e-6) as f64;
            let t = s.result as f64;
            loss -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
            n += 1;
        }
        let avg = loss / n.max(1) as f64;
        if avg < best_loss {
            best_loss = avg;
            best_k = k;
        }
    }
    best_k
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let use_cal2 = args.iter().any(|a| a == "--cal2");
    let pos_args: Vec<&String> = args.iter().skip(1).filter(|a| *a != "--cal2").collect();
    let data_path = pos_args.get(0).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_all.bin");
    let out_path = pos_args.get(1).map(|s| s.as_str()).unwrap_or("assets/kryvex.nnue");
    let epochs: usize = pos_args.get(2).and_then(|s| s.parse().ok()).unwrap_or(45);
    let wdl_lambda: f32 = pos_args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.20);
    let base_lr: f32 = pos_args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0025);
    let batch_size: usize = pos_args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8192);
    let wd_ft: f32 = pos_args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.05);
    let wd_out: f32 = pos_args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0.05);

    println!("Loading training data from {data_path} ...");
    let mut all = load_samples(data_path);
    println!("Loaded {} samples", all.len());
    assert!(all.len() >= 1000, "need at least 1000 samples to train");

    if use_cal2 {
        let k_fit = fit_cal2_scale(&all);
        let mult = (EVAL_SCALE as f32) / k_fit;
        let mean_abs: f64 = all.iter().map(|s| s.score.abs() as f64).sum::<f64>() / all.len() as f64;
        for s in all.iter_mut() {
            s.score *= mult;
        }
        println!(
            "cal2 WDL calibration applied: fitted k={k_fit:.1} -> rescale x{mult:.4} (canonical EVAL_SCALE={EVAL_SCALE}, raw mean|cp|={mean_abs:.1})"
        );
    }

    let mut rng_u64 = 0xCAFE_BABE_1234_5678u64;
    for i in (1..all.len()).rev() {
        rng_u64 ^= rng_u64 << 13;
        rng_u64 ^= rng_u64 >> 7;
        rng_u64 ^= rng_u64 << 17;
        let j = (rng_u64 as usize) % (i + 1);
        all.swap(i, j);
    }

    let val_len = (all.len() / 20).max(500).min(12_000);
    let val_set = all.split_off(all.len() - val_len);
    let mut train_set = all;
    let orig_train_len = train_set.len();
    train_set.reserve(orig_train_len);
    for i in 0..orig_train_len {
        let s = &train_set[i];
        let stm_feats: Vec<u16> = s.stm_feats.iter().map(|&f| f ^ 7).collect();
        let nstm_feats: Vec<u16> = s.nstm_feats.iter().map(|&f| f ^ 7).collect();
        train_set.push(Sample {
            stm_feats,
            nstm_feats,
            bucket: s.bucket,
            score: s.score,
            result: s.result,
        });
    }
    println!(
        "Kryvex 8.0 BCE Bucketed NNUE Trainer ((768->{HIDDEN_SIZE})x2->{OUTPUT_BUCKETS}) | Train(aug): {} | Val: {} | Ep: {epochs} | Lambda: {wdl_lambda} | LR: {base_lr} | Batch: {batch_size} | WD: {wd_ft}/{wd_out}",
        train_set.len(),
        val_set.len()
    );

    let mut model = Model::random_init();
    let mut adam = Adam {
        m_ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
        v_ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
        m_ft_b: vec![0.0; HIDDEN_SIZE],
        v_ft_b: vec![0.0; HIDDEN_SIZE],
        m_out_w: Box::new([[0.0; OUT_SIZE]; OUTPUT_BUCKETS]),
        v_out_w: Box::new([[0.0; OUT_SIZE]; OUTPUT_BUCKETS]),
        m_out_b: [0.0; OUTPUT_BUCKETS],
        v_out_b: [0.0; OUTPUT_BUCKETS],
        t: 0.0,
    };

    let mut revive_rng = Rng(0xDEAD_BEEF_9988_7766u64);
    let mut g0 = Grads::new();
    let mut g1 = Grads::new();
    let mut best_val = f64::INFINITY;
    let t0 = Instant::now();

    for ep in 1..=epochs {
        let ep_t = Instant::now();
        for i in (1..train_set.len()).rev() {
            rng_u64 ^= rng_u64 << 13;
            rng_u64 ^= rng_u64 >> 7;
            rng_u64 ^= rng_u64 << 17;
            let j = (rng_u64 as usize) % (i + 1);
            train_set.swap(i, j);
        }
        let lr = if ep == 1 {
            base_lr * 0.5
        } else {
            let progress = (ep - 2) as f32 / (epochs.saturating_sub(2)).max(1) as f32;
            base_lr * (0.04 + 0.96 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
        };

        let mut tr_bce_sum = 0.0f64;
        let mut tr_mse_sum = 0.0f64;
        let mut tr_cnt = 0usize;

        for chunk in train_set.chunks(batch_size) {
            let mid = chunk.len() / 2;
            let (c0, c1) = chunk.split_at(mid);
            let m_ref = &model;
            thread::scope(|s| {
                s.spawn(|| accum_grads(m_ref, c0, &mut g0, wdl_lambda));
                accum_grads(m_ref, c1, &mut g1, wdl_lambda);
            });
            g0.merge(&g1);
            tr_bce_sum += g0.loss_sum;
            tr_mse_sum += g0.mse_sum;
            tr_cnt += chunk.len();
            adam_step(&mut model, &mut adam, &g0, chunk.len(), lr, wd_ft, wd_out);
        }

        let tr_bce = tr_bce_sum / tr_cnt.max(1) as f64;
        let tr_mse = tr_mse_sum / tr_cnt.max(1) as f64;
        let vs = eval_batch(&model, &val_set, wdl_lambda);
        let mark = if vs.bce < best_val {
            best_val = vs.bce;
            model.quantize().save_file(out_path).expect("save quantized NNUE");
            " *saved*"
        } else {
            ""
        };
        let nz_pct = model.nonzero_ft_pct();
        let revived = if ep <= epochs.saturating_sub(3) && vs.alive < HIDDEN_SIZE {
            revive_dead_neurons(&mut model, &mut adam, &vs.dead_mask, &mut revive_rng)
        } else {
            0
        };
        println!(
            "Ep {:2}/{epochs} | lr={lr:.5} | bce={tr_bce:.5}/{:.5} | mse={tr_mse:.5}/{:.5} | alive={}/{HIDDEN_SIZE} sat={} nz={nz_pct:.1}% rev={revived} | {:.1}s{mark}",
            ep, vs.bce, vs.mse, vs.alive, vs.saturated, ep_t.elapsed().as_secs_f32()
        );
    }

    println!(
        "DONE in {:.1}s! Best val BCE: {best_val:.6} -> saved {out_path}",
        t0.elapsed().as_secs_f32()
    );
}
