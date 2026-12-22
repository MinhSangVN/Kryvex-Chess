//! Pure-Rust AlphaZero-style prototype for Kryvex (`kryvex_az`).
//!
//! Learns strictly from the rules of chess with zero hand-crafted evaluation,
//! zero opening book, and zero external data:
//!   - Shared trunk:  768 sparse STM-relative inputs -> H=128 (ReLU)
//!   - Value head:    128 -> 1 (tanh), trained against terminal outcome z in {-1, 0, +1}
//!   - Policy head:   factorized STM-relative (from_sq, to_sq) logits masked over legal moves,
//!                    trained against MCTS visit distribution pi
//!   - Search:        PUCT Monte Carlo Tree Search with root Dirichlet noise during self-play
//!   - Loss:          l = (z - v)^2 - sum_a pi(a) * log p(a) + c * ||theta||^2
//!
//! Modes:
//!   kryvex_az train <out.az> [gens=4] [games_per_gen=160] [sims=64] [threads=2]
//!   kryvex_az uci <weights.az> [max_sims=100000]

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use kryvex::bitboard::pop_lsb;
use kryvex::movegen::{generate_moves, MoveList};
use kryvex::nnue::feature_index;
use kryvex::position::Position;
use kryvex::types::{Color, Move, PieceType};

const IN_DIM: usize = 768;
const HIDDEN: usize = 128;
const SQ_DIM: usize = 64;
const PROMO_DIM: usize = 5; // none, N, B, R, Q
const MAX_GAME_PLIES: usize = 200;

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    /// Box-Muller standard normal for lightweight Dirichlet approximation.
    fn next_gauss(&mut self) -> f32 {
        let u1 = self.next_f32().clamp(1e-6, 1.0);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    /// Marsaglia-Tsang-free simple Gamma(alpha<1) via Ahrens/boosting for Dirichlet noise.
    fn next_gamma_approx(&mut self, alpha: f32) -> f32 {
        if alpha >= 1.0 {
            let d = alpha - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();
            loop {
                let x = self.next_gauss();
                let v = (1.0 + c * x).powi(3);
                if v <= 0.0 {
                    continue;
                }
                let u = self.next_f32().max(1e-7);
                if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                    return d * v;
                }
            }
        } else {
            let u = self.next_f32().max(1e-7);
            self.next_gamma_approx(alpha + 1.0) * u.powf(1.0 / alpha)
        }
    }
}

#[derive(Clone)]
struct AzNet {
    w_in: Vec<f32>,   // [IN_DIM * HIDDEN]
    b_in: Vec<f32>,   // [HIDDEN]
    w_v: Vec<f32>,    // [HIDDEN]
    b_v: f32,
    w_from: Vec<f32>, // [SQ_DIM * HIDDEN]
    b_from: Vec<f32>, // [SQ_DIM]
    w_to: Vec<f32>,   // [SQ_DIM * HIDDEN]
    b_to: Vec<f32>,   // [SQ_DIM]
    b_promo: [f32; PROMO_DIM],
}

impl AzNet {
    fn random_init(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let s_in = 0.10;
        let s_head = (1.0 / HIDDEN as f32).sqrt();
        AzNet {
            w_in: (0..IN_DIM * HIDDEN).map(|_| rng.next_signed() * s_in).collect(),
            b_in: vec![0.05; HIDDEN],
            w_v: (0..HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_v: 0.0,
            w_from: (0..SQ_DIM * HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_from: vec![0.0; SQ_DIM],
            w_to: (0..SQ_DIM * HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_to: vec![0.0; SQ_DIM],
            b_promo: [0.0; PROMO_DIM],
        }
    }

    fn save(&self, path: &str) {
        let mut out = Vec::with_capacity(
            8 + (self.w_in.len() + self.b_in.len() + self.w_v.len() + 1 + self.w_from.len() + self.b_from.len() + self.w_to.len() + self.b_to.len() + PROMO_DIM) * 4,
        );
        out.extend_from_slice(b"KAZ1");
        out.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
        let push_slice = |buf: &mut Vec<u8>, s: &[f32]| {
            for &v in s {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_slice(&mut out, &self.w_in);
        push_slice(&mut out, &self.b_in);
        push_slice(&mut out, &self.w_v);
        out.extend_from_slice(&self.b_v.to_le_bytes());
        push_slice(&mut out, &self.w_from);
        push_slice(&mut out, &self.b_from);
        push_slice(&mut out, &self.w_to);
        push_slice(&mut out, &self.b_to);
        push_slice(&mut out, &self.b_promo);
        fs::write(path, out).expect("save .az weights");
    }

    fn load(path: &str) -> Self {
        let data = fs::read(path).expect("read .az weights");
        assert!(data.len() >= 8 && &data[0..4] == b"KAZ1", "bad .az magic");
        let h = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        assert_eq!(h, HIDDEN, "hidden mismatch");
        let mut off = 8;
        let mut read_vec = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            v
        };
        let w_in = read_vec(IN_DIM * HIDDEN);
        let b_in = read_vec(HIDDEN);
        let w_v = read_vec(HIDDEN);
        let b_v = read_vec(1)[0];
        let w_from = read_vec(SQ_DIM * HIDDEN);
        let b_from = read_vec(SQ_DIM);
        let w_to = read_vec(SQ_DIM * HIDDEN);
        let b_to = read_vec(SQ_DIM);
        let bp = read_vec(PROMO_DIM);
        let mut b_promo = [0.0; PROMO_DIM];
        b_promo.copy_from_slice(&bp);
        AzNet {
            w_in,
            b_in,
            w_v,
            b_v,
            w_from,
            b_from,
            w_to,
            b_to,
            b_promo,
        }
    }

    #[inline]
    fn forward_hidden(&self, feats: &[u16]) -> ([f32; HIDDEN], [f32; HIDDEN]) {
        let mut pre = [0.0f32; HIDDEN];
        pre.copy_from_slice(&self.b_in);
        for &f in feats {
            let row = &self.w_in[(f as usize) * HIDDEN..(f as usize + 1) * HIDDEN];
            for i in 0..HIDDEN {
                pre[i] += row[i];
            }
        }
        let mut h = [0.0f32; HIDDEN];
        for i in 0..HIDDEN {
            h[i] = pre[i].max(0.0);
        }
        (pre, h)
    }

    #[inline]
    fn eval_pos(&self, pos: &Position, legals: &[Move]) -> (Vec<f32>, f32) {
        let feats = extract_features(pos);
        let (_pre, h) = self.forward_hidden(&feats);

        let mut v_logit = self.b_v;
        for i in 0..HIDDEN {
            v_logit += h[i] * self.w_v[i];
        }
        let v = v_logit.tanh();

        let stm = pos.side as usize;
        let mut logits = Vec::with_capacity(legals.len());
        let mut max_l = f32::NEG_INFINITY;
        for &mv in legals {
            let (rf, rt, pk) = encode_move_stm(mv, stm);
            let mut l = self.b_from[rf] + self.b_to[rt] + self.b_promo[pk];
            let wf = &self.w_from[rf * HIDDEN..(rf + 1) * HIDDEN];
            let wt = &self.w_to[rt * HIDDEN..(rt + 1) * HIDDEN];
            for i in 0..HIDDEN {
                l += h[i] * (wf[i] + wt[i]);
            }
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut sum = 0.0f32;
        for l in logits.iter_mut() {
            *l = (*l - max_l).exp();
            sum += *l;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 / legals.len().max(1) as f32 };
        for p in logits.iter_mut() {
            *p *= inv;
        }
        (logits, v)
    }
}

#[inline]
fn extract_features(pos: &Position) -> Vec<u16> {
    let stm = pos.side as usize;
    let mut occ = pos.occupancy();
    let mut feats = Vec::with_capacity(32);
    while occ != 0 {
        let sq = pop_lsb(&mut occ);
        let p = pos.piece_at(sq);
        feats.push(feature_index(stm, p, sq) as u16);
    }
    feats
}

#[inline]
fn encode_move_stm(mv: Move, stm: usize) -> (usize, usize, usize) {
    let f = mv.from_sq().index();
    let t = mv.to_sq().index();
    let rf = if stm == 0 { f } else { f ^ 56 };
    let rt = if stm == 0 { t } else { t ^ 56 };
    let pk = if mv.is_promo() {
        match mv.promo_piece() {
            PieceType::Knight => 1,
            PieceType::Bishop => 2,
            PieceType::Rook => 3,
            PieceType::Queen => 4,
            _ => 0,
        }
    } else {
        0
    };
    (rf, rt, pk)
}

fn legal_moves(pos: &mut Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_moves::<false>(pos, &mut list);
    let mut out = Vec::with_capacity(list.len());
    for i in 0..list.len() {
        let mv = list.get(i);
        if pos.make_move(mv) {
            pos.unmake_move(mv);
            out.push(mv);
        }
    }
    out
}

#[derive(Clone)]
struct AzSample {
    feats: Vec<u16>,
    stm: u8,
    moves: Vec<(u8, u8, u8)>, // (rel_from, rel_to, promo_idx)
    pi: Vec<f32>,             // target policy distribution
    z: f32,                   // terminal game result from STM perspective in {-1, 0, +1}
}

struct Node {
    visits: u32,
    value_sum: f32,
    edges: Vec<(Move, f32, Option<usize>)>, // (move, prior P, child_idx)
    expanded: bool,
    terminal: Option<f32>, // from STM perspective at this node
}

impl Node {
    fn new() -> Self {
        Node {
            visits: 0,
            value_sum: 0.0,
            edges: Vec::new(),
            expanded: false,
            terminal: None,
        }
    }
}

fn expand_node(nodes: &mut Vec<Node>, idx: usize, pos: &mut Position, net: &AzNet) -> f32 {
    if pos.is_draw() {
        nodes[idx].expanded = true;
        nodes[idx].terminal = Some(0.0);
        return 0.0;
    }
    let legals = legal_moves(pos);
    if legals.is_empty() {
        let val = if pos.in_check() { -1.0 } else { 0.0 };
        nodes[idx].expanded = true;
        nodes[idx].terminal = Some(val);
        return val;
    }
    let (priors, v) = net.eval_pos(pos, &legals);
    let edges = legals
        .into_iter()
        .zip(priors.into_iter())
        .map(|(mv, p)| (mv, p, None))
        .collect();
    nodes[idx].edges = edges;
    nodes[idx].expanded = true;
    v
}

fn mcts_search(
    root_pos: &Position,
    net: &AzNet,
    sims: usize,
    c_puct: f32,
    add_noise: bool,
    rng: &mut Rng,
    deadline: Option<Instant>,
) -> (Vec<(Move, u32)>, usize, f32) {
    let mut nodes: Vec<Node> = Vec::with_capacity(sims + 2);
    nodes.push(Node::new());
    let mut p0 = root_pos.clone();
    let root_v = expand_node(&mut nodes, 0, &mut p0, net);
    nodes[0].visits = 1;
    nodes[0].value_sum = root_v;

    if nodes[0].edges.is_empty() {
        return (Vec::new(), 1, root_v);
    }

    if add_noise && nodes[0].edges.len() > 1 {
        let m = nodes[0].edges.len();
        let mut g: Vec<f32> = (0..m).map(|_| rng.next_gamma_approx(0.35)).collect();
        let gsum: f32 = g.iter().sum::<f32>().max(1e-6);
        for (i, e) in nodes[0].edges.iter_mut().enumerate() {
            g[i] /= gsum;
            e.1 = 0.75 * e.1 + 0.25 * g[i];
        }
    }

    let mut done_sims = 0usize;
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(64);
    for s in 0..sims {
        if let Some(dl) = deadline {
            if s > 0 && (s & 15) == 0 && Instant::now() >= dl {
                break;
            }
        }
        let mut pos = root_pos.clone();
        let mut cur = 0usize;
        path.clear();

        // Selection
        let leaf_v = loop {
            if let Some(tv) = nodes[cur].terminal {
                break tv;
            }
            if !nodes[cur].expanded {
                break expand_node(&mut nodes, cur, &mut pos, net);
            }
            let n_sqrt = (nodes[cur].visits as f32).max(1.0).sqrt();
            let mut best_e = 0usize;
            let mut best_u = f32::NEG_INFINITY;
            for (ei, &(_mv, prior, child_opt)) in nodes[cur].edges.iter().enumerate() {
                let (cn, cq) = if let Some(ci) = child_opt {
                    let ch = &nodes[ci];
                    let q = if ch.visits > 0 {
                        -(ch.value_sum / ch.visits as f32)
                    } else {
                        0.0
                    };
                    (ch.visits as f32, q)
                } else {
                    (0.0, 0.0)
                };
                let u = cq + c_puct * prior * n_sqrt / (1.0 + cn);
                if u > best_u {
                    best_u = u;
                    best_e = ei;
                }
            }
            let mv = nodes[cur].edges[best_e].0;
            pos.make_move(mv);
            let next_idx = if let Some(ci) = nodes[cur].edges[best_e].2 {
                ci
            } else {
                let ci = nodes.len();
                nodes.push(Node::new());
                nodes[cur].edges[best_e].2 = Some(ci);
                ci
            };
            path.push((cur, best_e));
            cur = next_idx;
            if nodes[cur].visits == 0 {
                if let Some(tv) = nodes[cur].terminal {
                    break tv;
                }
                break expand_node(&mut nodes, cur, &mut pos, net);
            }
        };

        // Backup (leaf_v is from `cur` STM perspective)
        nodes[cur].visits += 1;
        nodes[cur].value_sum += leaf_v;
        let mut v = -leaf_v;
        for &(pi, _ei) in path.iter().rev() {
            nodes[pi].visits += 1;
            nodes[pi].value_sum += v;
            v = -v;
        }
        done_sims += 1;
    }

    let dist: Vec<(Move, u32)> = nodes[0]
        .edges
        .iter()
        .map(|&(mv, _p, ci)| (mv, ci.map_or(0, |idx| nodes[idx].visits)))
        .collect();
    let avg_v = nodes[0].value_sum / nodes[0].visits.max(1) as f32;
    (dist, done_sims, avg_v)
}

fn pick_move_temp(dist: &[(Move, u32)], temp: f32, rng: &mut Rng) -> Move {
    if temp <= 0.05 {
        return dist.iter().max_by_key(|x| x.1).unwrap().0;
    }
    let inv_t = 1.0 / temp;
    let weights: Vec<f32> = dist.iter().map(|&(_, n)| (n as f32 + 1e-6).powf(inv_t)).collect();
    let sum: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return dist[i].0;
        }
    }
    dist.last().unwrap().0
}

fn play_selfplay_game(net: &AzNet, sims: usize, rng: &mut Rng) -> (Vec<AzSample>, i32) {
    let mut pos = Position::startpos();
    let mut history: Vec<AzSample> = Vec::with_capacity(64);
    let mut outcome_white: i32 = 0; // +1 W, 0 D, -1 B

    for ply in 0..MAX_GAME_PLIES {
        if pos.is_draw() {
            outcome_white = 0;
            break;
        }
        let lm = legal_moves(&mut pos);
        if lm.is_empty() {
            outcome_white = if pos.in_check() {
                if pos.side == Color::White { -1 } else { 1 }
            } else {
                0
            };
            break;
        }
        let (dist, _, _) = mcts_search(&pos, net, sims, 1.5, true, rng, None);
        if dist.is_empty() {
            break;
        }
        let total_n: f32 = dist.iter().map(|x| x.1 as f32).sum::<f32>().max(1.0);
        let stm = pos.side as usize;
        let feats = extract_features(&pos);
        let moves: Vec<(u8, u8, u8)> = dist
            .iter()
            .map(|&(mv, _)| {
                let (rf, rt, pk) = encode_move_stm(mv, stm);
                (rf as u8, rt as u8, pk as u8)
            })
            .collect();
        let pi: Vec<f32> = dist.iter().map(|&(_, n)| n as f32 / total_n).collect();
        history.push(AzSample {
            feats,
            stm: stm as u8,
            moves,
            pi,
            z: 0.0,
        });

        let temp = if ply < 16 { 1.0 } else { 0.1 };
        let mv = pick_move_temp(&dist, temp, rng);
        pos.make_move(mv);
    }

    for s in history.iter_mut() {
        s.z = if s.stm == 0 {
            outcome_white as f32
        } else {
            (-outcome_white) as f32
        };
    }
    (history, outcome_white)
}

fn eval_pair_match(net_a: &AzNet, net_b: &AzNet, games: usize, sims: usize, seed: u64) -> (f32, usize, usize, usize) {
    let mut rng = Rng(seed);
    let mut w = 0usize;
    let mut d = 0usize;
    let mut l = 0usize;
    for g in 0..games {
        let a_is_white = g % 2 == 0;
        let mut pos = Position::startpos();
        // 2 random plies for game diversity
        for _ in 0..2 {
            let lm = legal_moves(&mut pos);
            if lm.is_empty() {
                break;
            }
            let mv = lm[rng.range(lm.len())];
            pos.make_move(mv);
        }
        let mut res_w = 0i32;
        for _ in 0..MAX_GAME_PLIES {
            if pos.is_draw() {
                res_w = 0;
                break;
            }
            let lm = legal_moves(&mut pos);
            if lm.is_empty() {
                res_w = if pos.in_check() {
                    if pos.side == Color::White { -1 } else { 1 }
                } else {
                    0
                };
                break;
            }
            let a_turn = (pos.side == Color::White) == a_is_white;
            let active = if a_turn { net_a } else { net_b };
            let (dist, _, _) = mcts_search(&pos, active, sims, 1.5, false, &mut rng, None);
            let mv = dist.iter().max_by_key(|x| x.1).unwrap().0;
            pos.make_move(mv);
        }
        let a_res = if a_is_white { res_w } else { -res_w };
        if a_res > 0 {
            w += 1;
        } else if a_res < 0 {
            l += 1;
        } else {
            d += 1;
        }
    }
    (w as f32 + 0.5 * d as f32, w, d, l)
}

struct AzAdam {
    m: AzNet,
    v: AzNet,
    t: f32,
}

impl AzAdam {
    fn zeros() -> Self {
        let z = || AzNet {
            w_in: vec![0.0; IN_DIM * HIDDEN],
            b_in: vec![0.0; HIDDEN],
            w_v: vec![0.0; HIDDEN],
            b_v: 0.0,
            w_from: vec![0.0; SQ_DIM * HIDDEN],
            b_from: vec![0.0; SQ_DIM],
            w_to: vec![0.0; SQ_DIM * HIDDEN],
            b_to: vec![0.0; SQ_DIM],
            b_promo: [0.0; PROMO_DIM],
        };
        AzAdam { m: z(), v: z(), t: 0.0 }
    }
}

#[inline]
fn adam_upd(p: &mut f32, m: &mut f32, v: &mut f32, g: f32, lr: f32, wd: f32, bc1: f32, bc2: f32) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    *m = b1 * *m + (1.0 - b1) * g;
    *v = b2 * *v + (1.0 - b2) * g * g;
    let mh = *m / bc1;
    let vh = *v / bc2;
    *p = *p * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + 1e-8);
}

fn train_epoch(net: &mut AzNet, adam: &mut AzAdam, samples: &[&AzSample], lr: f32, batch_size: usize, wd: f32) -> (f64, f64) {
    let mut g_w_in = vec![0.0f32; IN_DIM * HIDDEN];
    let mut g_b_in = vec![0.0f32; HIDDEN];
    let mut g_w_v = vec![0.0f32; HIDDEN];
    let mut g_b_v: f32;
    let mut g_w_from = vec![0.0f32; SQ_DIM * HIDDEN];
    let mut g_b_from = vec![0.0f32; SQ_DIM];
    let mut g_w_to = vec![0.0f32; SQ_DIM * HIDDEN];
    let mut g_b_to = vec![0.0f32; SQ_DIM];
    let mut g_b_promo: [f32; PROMO_DIM];

    let mut v_loss_sum = 0.0f64;
    let mut p_loss_sum = 0.0f64;
    let mut cnt = 0usize;

    for chunk in samples.chunks(batch_size) {
        g_w_in.fill(0.0);
        g_b_in.fill(0.0);
        g_w_v.fill(0.0);
        g_b_v = 0.0;
        g_w_from.fill(0.0);
        g_b_from.fill(0.0);
        g_w_to.fill(0.0);
        g_b_to.fill(0.0);
        g_b_promo = [0.0; PROMO_DIM];

        for smp in chunk {
            let (pre, h) = net.forward_hidden(&smp.feats);

            // Value head: MSE (v - z)^2 with tanh
            let mut v_logit = net.b_v;
            for i in 0..HIDDEN {
                v_logit += h[i] * net.w_v[i];
            }
            let v = v_logit.tanh();
            let dv = 2.0 * (v - smp.z) * (1.0 - v * v);
            v_loss_sum += ((v - smp.z) * (v - smp.z)) as f64;

            let mut d_h = [0.0f32; HIDDEN];
            for i in 0..HIDDEN {
                g_w_v[i] += dv * h[i];
                d_h[i] += dv * net.w_v[i];
            }
            g_b_v += dv;

            // Policy head: cross-entropy -sum pi * log p
            let m = smp.moves.len();
            if m > 0 {
                let mut logits = Vec::with_capacity(m);
                let mut max_l = f32::NEG_INFINITY;
                for &(rf, rt, pk) in &smp.moves {
                    let rfi = rf as usize;
                    let rti = rt as usize;
                    let pki = pk as usize;
                    let mut l = net.b_from[rfi] + net.b_to[rti] + net.b_promo[pki];
                    let wf = &net.w_from[rfi * HIDDEN..(rfi + 1) * HIDDEN];
                    let wt = &net.w_to[rti * HIDDEN..(rti + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        l += h[i] * (wf[i] + wt[i]);
                    }
                    if l > max_l {
                        max_l = l;
                    }
                    logits.push(l);
                }
                let mut sum_e = 0.0f32;
                for l in logits.iter_mut() {
                    *l = (*l - max_l).exp();
                    sum_e += *l;
                }
                let inv_e = 1.0 / sum_e.max(1e-8);
                for (mi, &(rf, rt, pk)) in smp.moves.iter().enumerate() {
                    let p = (logits[mi] * inv_e).clamp(1e-7, 1.0);
                    let t = smp.pi[mi];
                    if t > 0.0 {
                        p_loss_sum -= (t * p.ln()) as f64;
                    }
                    let dl = p - t;
                    let rfi = rf as usize;
                    let rti = rt as usize;
                    let pki = pk as usize;
                    g_b_from[rfi] += dl;
                    g_b_to[rti] += dl;
                    g_b_promo[pki] += dl;
                    let gwf = &mut g_w_from[rfi * HIDDEN..(rfi + 1) * HIDDEN];
                    let gwt = &mut g_w_to[rti * HIDDEN..(rti + 1) * HIDDEN];
                    let wf = &net.w_from[rfi * HIDDEN..(rfi + 1) * HIDDEN];
                    let wt = &net.w_to[rti * HIDDEN..(rti + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        gwf[i] += dl * h[i];
                        gwt[i] += dl * h[i];
                        d_h[i] += dl * (wf[i] + wt[i]);
                    }
                }
            }

            // ReLU backward into trunk
            let mut d_pre = [0.0f32; HIDDEN];
            for i in 0..HIDDEN {
                if pre[i] > 0.0 {
                    d_pre[i] = d_h[i];
                    g_b_in[i] += d_pre[i];
                }
            }
            for &f in &smp.feats {
                let row = &mut g_w_in[(f as usize) * HIDDEN..(f as usize + 1) * HIDDEN];
                for i in 0..HIDDEN {
                    row[i] += d_pre[i];
                }
            }
            cnt += 1;
        }

        let inv_n = 1.0 / chunk.len() as f32;
        adam.t += 1.0;
        let bc1 = 1.0 - 0.9f32.powf(adam.t);
        let bc2 = 1.0 - 0.999f32.powf(adam.t);

        for i in 0..net.w_in.len() {
            adam_upd(&mut net.w_in[i], &mut adam.m.w_in[i], &mut adam.v.w_in[i], g_w_in[i] * inv_n, lr, wd, bc1, bc2);
        }
        for i in 0..HIDDEN {
            adam_upd(&mut net.b_in[i], &mut adam.m.b_in[i], &mut adam.v.b_in[i], g_b_in[i] * inv_n, lr, 0.0, bc1, bc2);
            adam_upd(&mut net.w_v[i], &mut adam.m.w_v[i], &mut adam.v.w_v[i], g_w_v[i] * inv_n, lr, wd, bc1, bc2);
        }
        adam_upd(&mut net.b_v, &mut adam.m.b_v, &mut adam.v.b_v, g_b_v * inv_n, lr, 0.0, bc1, bc2);
        for i in 0..net.w_from.len() {
            adam_upd(&mut net.w_from[i], &mut adam.m.w_from[i], &mut adam.v.w_from[i], g_w_from[i] * inv_n, lr, wd, bc1, bc2);
            adam_upd(&mut net.w_to[i], &mut adam.m.w_to[i], &mut adam.v.w_to[i], g_w_to[i] * inv_n, lr, wd, bc1, bc2);
        }
        for i in 0..SQ_DIM {
            adam_upd(&mut net.b_from[i], &mut adam.m.b_from[i], &mut adam.v.b_from[i], g_b_from[i] * inv_n, lr, 0.0, bc1, bc2);
            adam_upd(&mut net.b_to[i], &mut adam.m.b_to[i], &mut adam.v.b_to[i], g_b_to[i] * inv_n, lr, 0.0, bc1, bc2);
        }
        for i in 0..PROMO_DIM {
            adam_upd(&mut net.b_promo[i], &mut adam.m.b_promo[i], &mut adam.v.b_promo[i], g_b_promo[i] * inv_n, lr, 0.0, bc1, bc2);
        }
    }

    let n = cnt.max(1) as f64;
    (v_loss_sum / n, p_loss_sum / n)
}

fn cmd_train(out_path: &str, gens: usize, games_per_gen: usize, sims: usize, threads: usize) {
    println!(
        "Kryvex-AZ (AlphaZero-style RL prototype) | gens={gens} games/gen={games_per_gen} mcts_sims={sims} threads={threads}"
    );
    let base_net = AzNet::random_init(0xA1FA_2E00_0000_0001);
    let mut net = base_net.clone();
    let mut adam = AzAdam::zeros();
    let mut replay: VecDeque<AzSample> = VecDeque::with_capacity(100_000);
    let max_replay = 100_000usize;
    let mut rng = Rng(0xDEAD_C0DE_BEEF_1234);

    for g in 1..=gens {
        let t0 = Instant::now();
        let done = AtomicUsize::new(0);
        let gen_samples: Vec<(Vec<AzSample>, i32)> = thread::scope(|scope| {
            let mut handles = Vec::new();
            for tid in 0..threads {
                let net_ref = &net;
                let done_ref = &done;
                let seed = 0x1234_5678_9ABC_DEF0u64 ^ ((g as u64) << 32) ^ (tid as u64 * 0x9E37_79B9);
                handles.push(scope.spawn(move || {
                    let mut trng = Rng(seed);
                    let mut local = Vec::new();
                    loop {
                        let idx = done_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= games_per_gen {
                            break;
                        }
                        local.push(play_selfplay_game(net_ref, sims, &mut trng));
                    }
                    local
                }));
            }
            let mut all = Vec::new();
            for h in handles {
                all.extend(h.join().unwrap());
            }
            all
        });

        let sp_sec = t0.elapsed().as_secs_f32().max(0.01);
        let (mut gw, mut gd, mut gb, mut n_new) = (0usize, 0usize, 0usize, 0usize);
        for (smps, ow) in gen_samples {
            if ow > 0 { gw += 1; } else if ow < 0 { gb += 1; } else { gd += 1; }
            n_new += smps.len();
            for s in smps {
                if replay.len() >= max_replay {
                    replay.pop_front();
                }
                replay.push_back(s);
            }
        }
        let tot_sims = n_new * sims;

        let t1 = Instant::now();
        let mut refs: Vec<&AzSample> = replay.iter().collect();
        let mut vl = 0.0;
        let mut pl = 0.0;
        for _ep in 0..4 {
            for i in (1..refs.len()).rev() {
                let j = rng.range(i + 1);
                refs.swap(i, j);
            }
            let (v, p) = train_epoch(&mut net, &mut adam, &refs, 0.003, 128, 1e-4);
            vl = v;
            pl = p;
        }
        let tr_sec = t1.elapsed().as_secs_f32();

        // Evaluate Gen g vs random-init Gen 0 (20 games)
        let (sc, w, d, l) = eval_pair_match(&net, &base_net, 20, sims, 0xCAFE_0000 + g as u64);
        println!(
            "Gen {g}/{gens} | selfplay={games_per_gen}g (W:{gw} D:{gd} B:{gb}, {n_new} pos, {:.0} sims/s, {sp_sec:.1}s) | replay={} | loss v={vl:.4} p={pl:.4} ({tr_sec:.1}s) | vs Gen0: {sc:.1}/20 (W:{w} D:{d} L:{l})",
            tot_sims as f32 / sp_sec,
            replay.len()
        );
        net.save(out_path);
    }
    println!("Saved final Kryvex-AZ weights -> {out_path}");
}

fn cmd_uci(weights_path: &str, max_sims: usize) {
    let net = Arc::new(AzNet::load(weights_path));
    let mut pos = Position::startpos();
    let _stopped = Arc::new(AtomicBool::new(false));
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut rng = Rng(0x7777_8888_9999_AAAA);

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "uci" => {
                let _ = writeln!(stdout, "id name Kryvex-AZ");
                let _ = writeln!(stdout, "id author Kryvex Chess Contributors");
                let _ = writeln!(stdout, "option name Hash type spin default 64 min 1 max 1024");
                let _ = writeln!(stdout, "option name Threads type spin default 1 min 1 max 1");
                let _ = writeln!(stdout, "uciok");
                let _ = stdout.flush();
            }
            "isready" => {
                let _ = writeln!(stdout, "readyok");
                let _ = stdout.flush();
            }
            "setoption" => {}
            "ucinewgame" => {
                pos = Position::startpos();
            }
            "position" => {
                let mut i = 1;
                if i < toks.len() && toks[i] == "startpos" {
                    pos = Position::startpos();
                    i += 1;
                } else if i < toks.len() && toks[i] == "fen" {
                    i += 1;
                    let mut fen = String::new();
                    while i < toks.len() && toks[i] != "moves" {
                        if !fen.is_empty() { fen.push(' '); }
                        fen.push_str(toks[i]);
                        i += 1;
                    }
                    if let Ok(p) = Position::from_fen(&fen) {
                        pos = p;
                    }
                }
                if i < toks.len() && toks[i] == "moves" {
                    i += 1;
                    while i < toks.len() {
                        if let Some(mv) = pos.parse_uci_move(toks[i]) {
                            pos.make_move(mv);
                        }
                        i += 1;
                    }
                }
            }
            "go" => {
                let mut movetime_ms: Option<u64> = None;
                let mut i = 1;
                while i < toks.len() {
                    if toks[i] == "movetime" && i + 1 < toks.len() {
                        movetime_ms = toks[i + 1].parse().ok();
                        i += 2;
                    } else if toks[i] == "nodes" && i + 1 < toks.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                let budget_ms = movetime_ms.unwrap_or(200).saturating_sub(10).max(20);
                let t0 = Instant::now();
                let dl = t0 + Duration::from_millis(budget_ms);
                let (dist, done, avg_v) = mcts_search(&pos, &net, max_sims, 1.5, false, &mut rng, Some(dl));
                let el_ms = t0.elapsed().as_millis().max(1) as u64;
                let best = dist
                    .iter()
                    .max_by_key(|x| x.1)
                    .map(|x| x.0)
                    .unwrap_or(Move::NONE);
                let cp = (avg_v.clamp(-0.99, 0.99) * 400.0) as i32;
                let nps = (done as u64 * 1000) / el_ms;
                let _ = writeln!(
                    stdout,
                    "info depth 1 nodes {done} nps {nps} time {el_ms} score cp {cp} pv {}",
                    best.to_uci()
                );
                let _ = writeln!(stdout, "bestmove {}", best.to_uci());
                let _ = stdout.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("train");
    match mode {
        "train" => {
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_az.az");
            let gens = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let games = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(160);
            let sims = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(64);
            let threads = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            cmd_train(out, gens, games, sims, threads);
        }
        "uci" => {
            let wp = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_az.az");
            let max_sims = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000);
            cmd_uci(wp, max_sims);
        }
        _ => {
            eprintln!("Usage: kryvex_az train <out.az> [gens] [games/gen] [sims] [threads]");
            eprintln!("       kryvex_az uci <weights.az> [max_sims]");
        }
    }
}
