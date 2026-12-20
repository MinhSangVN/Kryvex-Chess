//! Pure-Rust multithreaded SCReLU NNUE Trainer for Kryvex 3.0.
//!
//! Architecture trained: `(768 -> 256) x 2 -> 1`, SCReLU activation (`clamp(x, 0, 1)^2`).
//! Loss: WDL-sigmoid MSE blending search eval + true game outcome:
//!   `target = (1 - wdl_lambda) * sigmoid(score / 400.0) + wdl_lambda * game_result`
//! Optimizer: AdamW with Cosine Annealing LR, quantization-safe weight clamping,
//! validation-split checkpointing, and direct export to quantized `KRVN` binary format.

use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::thread;
use std::time::Instant;

use kryvex::bitboard::pop_lsb;
use kryvex::nnue::{feature_index, NnueNetwork, EVAL_SCALE, HIDDEN_SIZE, INPUT_SIZE, QA, QB};
use kryvex::types::{Piece, Square};

const OUT_SIZE: usize = HIDDEN_SIZE * 2;
const SAMPLE_BYTES: usize = 32;

#[derive(Clone)]
struct Sample {
    stm_feats: Vec<u16>,
    nstm_feats: Vec<u16>,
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

struct Model {
    ft_w: Vec<f32>,   // [INPUT_SIZE * HIDDEN_SIZE]
    ft_b: Vec<f32>,   // [HIDDEN_SIZE]
    out_w: Vec<f32>,  // [OUT_SIZE]
    out_b: f32,
}

struct Adam {
    m_ft_w: Vec<f32>,
    v_ft_w: Vec<f32>,
    m_ft_b: Vec<f32>,
    v_ft_b: Vec<f32>,
    m_out_w: Vec<f32>,
    v_out_w: Vec<f32>,
    m_out_b: f32,
    v_out_b: f32,
    t: f32,
}

struct Grads {
    ft_w: Vec<f32>,
    ft_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
    loss_sum: f64,
}

impl Grads {
    fn new() -> Self {
        Grads {
            ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
            ft_b: vec![0.0; HIDDEN_SIZE],
            out_w: vec![0.0; OUT_SIZE],
            out_b: 0.0,
            loss_sum: 0.0,
        }
    }

    fn zero(&mut self) {
        self.ft_w.fill(0.0);
        self.ft_b.fill(0.0);
        self.out_w.fill(0.0);
        self.out_b = 0.0;
        self.loss_sum = 0.0;
    }

    fn merge(&mut self, other: &Grads) {
        for (a, b) in self.ft_w.iter_mut().zip(&other.ft_w) {
            *a += *b;
        }
        for (a, b) in self.ft_b.iter_mut().zip(&other.ft_b) {
            *a += *b;
        }
        for (a, b) in self.out_w.iter_mut().zip(&other.out_w) {
            *a += *b;
        }
        self.out_b += other.out_b;
        self.loss_sum += other.loss_sum;
    }
}

impl Model {
    fn random_init() -> Self {
        let mut s = 0x5EED_CAFE_BABE_1234u64;
        let mut next_f32 = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let ft_scale = (1.0 / 32.0f32).sqrt() * 0.5;
        let out_scale = (1.0 / OUT_SIZE as f32).sqrt();
        let ft_w: Vec<f32> = (0..INPUT_SIZE * HIDDEN_SIZE)
            .map(|_| next_f32() * ft_scale)
            .collect();
        let ft_b = vec![0.0f32; HIDDEN_SIZE];
        let out_w: Vec<f32> = (0..OUT_SIZE).map(|_| next_f32() * out_scale).collect();
        Model {
            ft_w,
            ft_b,
            out_w,
            out_b: 0.0,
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
        let mut out_weights = [0i16; OUT_SIZE];
        for (dst, &w) in out_weights.iter_mut().zip(&self.out_w) {
            *dst = (w * qb).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        let out_bias = (self.out_b * qa * qb)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;

        NnueNetwork {
            ft_weights: ft_weights.try_into().unwrap(),
            ft_bias,
            out_weights,
            out_bias,
        }
    }
}

fn eval_batch(model: &Model, samples: &[Sample], wdl_lambda: f32) -> f64 {
    let inv_scale = 1.0 / EVAL_SCALE as f32;
    let mut loss_sum = 0.0f64;
    let mut h_stm = [0.0f32; HIDDEN_SIZE];
    let mut h_nstm = [0.0f32; HIDDEN_SIZE];

    for smp in samples {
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
        let mut out = model.out_b;
        for i in 0..HIDDEN_SIZE {
            let a = h_stm[i].clamp(0.0, 1.0);
            let b = h_nstm[i].clamp(0.0, 1.0);
            out += a * a * model.out_w[i] + b * b * model.out_w[HIDDEN_SIZE + i];
        }
        let pred = sigmoid(out);
        let target = (1.0 - wdl_lambda) * sigmoid(smp.score * inv_scale) + wdl_lambda * smp.result;
        let diff = pred - target;
        loss_sum += (diff * diff) as f64;
    }
    loss_sum / samples.len().max(1) as f64
}

fn accum_grads(model: &Model, samples: &[Sample], grads: &mut Grads, wdl_lambda: f32) {
    grads.zero();
    let inv_scale = 1.0 / EVAL_SCALE as f32;
    let mut h_stm = [0.0f32; HIDDEN_SIZE];
    let mut h_nstm = [0.0f32; HIDDEN_SIZE];
    let mut d_stm = [0.0f32; HIDDEN_SIZE];
    let mut d_nstm = [0.0f32; HIDDEN_SIZE];

    for smp in samples {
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

        let mut out = model.out_b;
        for i in 0..HIDDEN_SIZE {
            let a = h_stm[i].clamp(0.0, 1.0);
            let b = h_nstm[i].clamp(0.0, 1.0);
            out += a * a * model.out_w[i] + b * b * model.out_w[HIDDEN_SIZE + i];
        }

        let pred = sigmoid(out);
        let target = (1.0 - wdl_lambda) * sigmoid(smp.score * inv_scale) + wdl_lambda * smp.result;
        let diff = pred - target;
        grads.loss_sum += (diff * diff) as f64;

        // d(MSE)/d(out) = 2 * (pred - target) * pred * (1 - pred)
        let d_out = 2.0 * diff * pred * (1.0 - pred);
        grads.out_b += d_out;

        for i in 0..HIDDEN_SIZE {
            let hs = h_stm[i];
            let hn = h_nstm[i];
            if hs > 0.0 && hs < 1.0 {
                let act = hs * hs;
                grads.out_w[i] += d_out * act;
                d_stm[i] = d_out * 2.0 * hs * model.out_w[i];
            } else {
                if hs >= 1.0 {
                    grads.out_w[i] += d_out;
                }
                d_stm[i] = 0.0;
            }
            if hn > 0.0 && hn < 1.0 {
                let act = hn * hn;
                grads.out_w[HIDDEN_SIZE + i] += d_out * act;
                d_nstm[i] = d_out * 2.0 * hn * model.out_w[HIDDEN_SIZE + i];
            } else {
                if hn >= 1.0 {
                    grads.out_w[HIDDEN_SIZE + i] += d_out;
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

fn adam_step(model: &mut Model, adam: &mut Adam, grads: &Grads, batch_len: usize, lr: f32) {
    let inv_n = 1.0 / batch_len as f32;
    adam.t += 1.0;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - beta1.powf(adam.t);
    let bc2 = 1.0 - beta2.powf(adam.t);
    let step = lr * (bc2.sqrt() / bc1);
    let wd_ft = 1e-4f32;
    let wd_out = 5e-4f32;

    for i in 0..model.ft_w.len() {
        let g = grads.ft_w[i] * inv_n + wd_ft * model.ft_w[i];
        adam.m_ft_w[i] = beta1 * adam.m_ft_w[i] + (1.0 - beta1) * g;
        adam.v_ft_w[i] = beta2 * adam.v_ft_w[i] + (1.0 - beta2) * g * g;
        model.ft_w[i] -= step * adam.m_ft_w[i] / (adam.v_ft_w[i].sqrt() + eps);
        model.ft_w[i] = model.ft_w[i].clamp(-1.98, 1.98);
    }
    for i in 0..HIDDEN_SIZE {
        let g = grads.ft_b[i] * inv_n;
        adam.m_ft_b[i] = beta1 * adam.m_ft_b[i] + (1.0 - beta1) * g;
        adam.v_ft_b[i] = beta2 * adam.v_ft_b[i] + (1.0 - beta2) * g * g;
        model.ft_b[i] -= step * adam.m_ft_b[i] / (adam.v_ft_b[i].sqrt() + eps);
        model.ft_b[i] = model.ft_b[i].clamp(-1.98, 1.98);
    }
    for i in 0..OUT_SIZE {
        let g = grads.out_w[i] * inv_n + wd_out * model.out_w[i];
        adam.m_out_w[i] = beta1 * adam.m_out_w[i] + (1.0 - beta1) * g;
        adam.v_out_w[i] = beta2 * adam.v_out_w[i] + (1.0 - beta2) * g * g;
        model.out_w[i] -= step * adam.m_out_w[i] / (adam.v_out_w[i].sqrt() + eps);
        model.out_w[i] = model.out_w[i].clamp(-1.98, 1.98);
    }
    let g = grads.out_b * inv_n;
    adam.m_out_b = beta1 * adam.m_out_b + (1.0 - beta1) * g;
    adam.v_out_b = beta2 * adam.v_out_b + (1.0 - beta2) * g * g;
    model.out_b -= step * adam.m_out_b / (adam.v_out_b.sqrt() + eps);
    model.out_b = model.out_b.clamp(-1.98, 1.98);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let data_path = args.get(1).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_datagen.bin");
    let out_path = args.get(2).map(|s| s.as_str()).unwrap_or("assets/kryvex.nnue");
    let epochs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(40);
    let wdl_lambda: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let base_lr: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.006);
    let batch_size: usize = 8192;

    println!("Loading training data from {data_path} ...");
    let mut all = load_samples(data_path);
    println!("Loaded {} samples", all.len());
    assert!(all.len() >= 1000, "need at least 1000 samples to train");

    // Deterministic Fisher-Yates shuffle
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for i in (1..all.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        all.swap(i, j);
    }

    let val_len = (all.len() / 20).max(500).min(10_000);
    let val_set = all.split_off(all.len() - val_len);
    let mut train_set = all;
    // Horizontal mirror augmentation (a..h <-> h..a) doubles effective position coverage
    let orig_train_len = train_set.len();
    train_set.reserve(orig_train_len);
    for i in 0..orig_train_len {
        let s = &train_set[i];
        let stm_feats: Vec<u16> = s.stm_feats.iter().map(|&f| f ^ 7).collect();
        let nstm_feats: Vec<u16> = s.nstm_feats.iter().map(|&f| f ^ 7).collect();
        train_set.push(Sample {
            stm_feats,
            nstm_feats,
            score: s.score,
            result: s.result,
        });
    }
    println!("Train (w/ mirror aug): {} | Val: {} | Epochs: {epochs} | Lambda: {wdl_lambda} | LR: {base_lr}", train_set.len(), val_set.len());

    let mut model = Model::random_init();
    let mut adam = Adam {
        m_ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
        v_ft_w: vec![0.0; INPUT_SIZE * HIDDEN_SIZE],
        m_ft_b: vec![0.0; HIDDEN_SIZE],
        v_ft_b: vec![0.0; HIDDEN_SIZE],
        m_out_w: vec![0.0; OUT_SIZE],
        v_out_w: vec![0.0; OUT_SIZE],
        m_out_b: 0.0,
        v_out_b: 0.0,
        t: 0.0,
    };

    let mut g0 = Grads::new();
    let mut g1 = Grads::new();
    let mut best_val = f64::INFINITY;
    let t0 = Instant::now();

    for ep in 1..=epochs {
        let ep_t = Instant::now();
        // Per-epoch shuffle for clean SGD convergence
        for i in (1..train_set.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            train_set.swap(i, j);
        }
        let progress = (ep - 1) as f32 / epochs.max(1) as f32;
        let lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        let mut tr_loss_sum = 0.0f64;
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
            tr_loss_sum += g0.loss_sum;
            tr_cnt += chunk.len();
            adam_step(&mut model, &mut adam, &g0, chunk.len(), lr);
        }

        let tr_loss = tr_loss_sum / tr_cnt.max(1) as f64;
        let val_loss = eval_batch(&model, &val_set, wdl_lambda);
        let mark = if val_loss < best_val {
            best_val = val_loss;
            let qnet = model.quantize();
            qnet.save_file(out_path).expect("save quantized NNUE");
            " *saved*"
        } else {
            ""
        };
        println!(
            "Epoch {:2}/{epochs} | lr={lr:.5} | train={tr_loss:.6} | val={val_loss:.6} | {:.2}s{mark}",
            ep,
            ep_t.elapsed().as_secs_f32()
        );
    }

    println!(
        "DONE in {:.1}s! Best val loss: {best_val:.6} -> saved {out_path}",
        t0.elapsed().as_secs_f32()
    );
}
