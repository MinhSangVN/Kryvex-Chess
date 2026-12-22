//! Pure-Rust Leela-style (LC0) RL prototype for Kryvex (`kryvex_lc0`).
//!
//! Directly tests the 4 core training upgrades Leela added over basic AlphaZero
//! under identical compute budget (20 gens x 200 games x 96 sims, same hidden size H=128):
//!   1. 3-Head Network:
//!        - WDL value head:  [P(Win), P(Draw), P(Loss)] via softmax (Q = P(W) - P(L))
//!        - Policy head:     factorized STM-relative (from_sq, to_sq, promo) masked softmax
//!        - Moves-Left head: predicts remaining plies (plies_left / 100.0) as auxiliary signal
//!   2. Q-Value Target Blending + Deblunder Repair:
//!        - Blends terminal game outcome `z_wdl` with MCTS search `root_q` target
//!        - Detects exploration blunders (root_q - played_q > 0.25) and truncates/repairs
//!          retrospective result targets back to pre-blunder `best_q` so noisy moves
//!          do not poison earlier positions
//!   3. Max-Norm Weight Constraint (instead of raw L2 decay fighting Adam)
//!   4. PUCT MCTS with root Dirichlet noise + WDL-aware draw-preference tie-break
//!
//! Modes:
//!   kryvex_lc0 train <out.lc0> [gens=20] [games_per_gen=200] [sims=96] [threads=2]
//!   kryvex_lc0 uci <weights.lc0> [max_sims=1000000]

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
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
const PROMO_DIM: usize = 5;
const MAX_GAME_PLIES: usize = 200;
const DEBLUNDER_THRESHOLD: f32 = 0.25;
const Q_BLEND_ALPHA: f32 = 0.50; // 50% deblundered terminal WDL + 50% MCTS root_q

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
    fn next_gauss(&mut self) -> f32 {
        let u1 = self.next_f32().clamp(1e-6, 1.0);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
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
struct Lc0Net {
    w_in: Vec<f32>,    // [IN_DIM * HIDDEN]
    b_in: Vec<f32>,    // [HIDDEN]
    w_wdl: Vec<f32>,   // [3 * HIDDEN] -> [W, D, L] logits
    b_wdl: [f32; 3],
    w_mlh: Vec<f32>,   // [HIDDEN] -> normalized plies left
    b_mlh: f32,
    w_from: Vec<f32>,  // [SQ_DIM * HIDDEN]
    b_from: Vec<f32>,  // [SQ_DIM]
    w_to: Vec<f32>,    // [SQ_DIM * HIDDEN]
    b_to: Vec<f32>,    // [SQ_DIM]
    b_promo: [f32; PROMO_DIM],
}

impl Lc0Net {
    fn random_init(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let s_in = 0.10;
        let s_head = (1.0 / HIDDEN as f32).sqrt();
        Lc0Net {
            w_in: (0..IN_DIM * HIDDEN).map(|_| rng.next_signed() * s_in).collect(),
            b_in: vec![0.05; HIDDEN],
            w_wdl: (0..3 * HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_wdl: [0.0, 0.2, 0.0], // mild neutral draw bias at init
            w_mlh: (0..HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_mlh: 0.6,
            w_from: (0..SQ_DIM * HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_from: vec![0.0; SQ_DIM],
            w_to: (0..SQ_DIM * HIDDEN).map(|_| rng.next_signed() * s_head).collect(),
            b_to: vec![0.0; SQ_DIM],
            b_promo: [0.0; PROMO_DIM],
        }
    }

    fn save(&self, path: &str) {
        let mut out = Vec::new();
        out.extend_from_slice(b"KLC1");
        out.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
        let push = |buf: &mut Vec<u8>, s: &[f32]| {
            for &v in s {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        push(&mut out, &self.w_in);
        push(&mut out, &self.b_in);
        push(&mut out, &self.w_wdl);
        push(&mut out, &self.b_wdl);
        push(&mut out, &self.w_mlh);
        out.extend_from_slice(&self.b_mlh.to_le_bytes());
        push(&mut out, &self.w_from);
        push(&mut out, &self.b_from);
        push(&mut out, &self.w_to);
        push(&mut out, &self.b_to);
        push(&mut out, &self.b_promo);
        fs::write(path, out).expect("save .lc0 weights");
    }

    fn load(path: &str) -> Self {
        let data = fs::read(path).expect("read .lc0 weights");
        assert!(data.len() >= 8 && &data[0..4] == b"KLC1", "bad .lc0 magic");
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
        let w_wdl = read_vec(3 * HIDDEN);
        let bw = read_vec(3);
        let mut b_wdl = [0.0; 3];
        b_wdl.copy_from_slice(&bw);
        let w_mlh = read_vec(HIDDEN);
        let b_mlh = read_vec(1)[0];
        let w_from = read_vec(SQ_DIM * HIDDEN);
        let b_from = read_vec(SQ_DIM);
        let w_to = read_vec(SQ_DIM * HIDDEN);
        let b_to = read_vec(SQ_DIM);
        let bp = read_vec(PROMO_DIM);
        let mut b_promo = [0.0; PROMO_DIM];
        b_promo.copy_from_slice(&bp);
        Lc0Net {
            w_in,
            b_in,
            w_wdl,
            b_wdl,
            w_mlh,
            b_mlh,
            w_from,
            b_from,
            w_to,
            b_to,
            b_promo,
        }
    }

    /// Enforce LC0-style per-row max-norm constraint so Adam weights cannot silently blow up.
    fn apply_max_norm(&mut self, max_row_norm: f32) {
        let clamp_rows = |w: &mut [f32], cols: usize, limit: f32| {
            let lim2 = limit * limit;
            for row in w.chunks_exact_mut(cols) {
                let n2: f32 = row.iter().map(|&x| x * x).sum();
                if n2 > lim2 {
                    let s = limit / n2.sqrt();
                    for x in row.iter_mut() {
                        *x *= s;
                    }
                }
            }
        };
        clamp_rows(&mut self.w_in, HIDDEN, max_row_norm);
        clamp_rows(&mut self.w_wdl, HIDDEN, max_row_norm);
        clamp_rows(&mut self.w_from, HIDDEN, max_row_norm);
        clamp_rows(&mut self.w_to, HIDDEN, max_row_norm);
        let n2: f32 = self.w_mlh.iter().map(|&x| x * x).sum();
        if n2 > max_row_norm * max_row_norm {
            let s = max_row_norm / n2.sqrt();
            for x in self.w_mlh.iter_mut() {
                *x *= s;
            }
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
    fn forward_wdl(&self, h: &[f32; HIDDEN]) -> [f32; 3] {
        let mut z = self.b_wdl;
        for c in 0..3 {
            let w = &self.w_wdl[c * HIDDEN..(c + 1) * HIDDEN];
            for i in 0..HIDDEN {
                z[c] += h[i] * w[i];
            }
        }
        let m = z[0].max(z[1]).max(z[2]);
        let e0 = (z[0] - m).exp();
        let e1 = (z[1] - m).exp();
        let e2 = (z[2] - m).exp();
        let inv = 1.0 / (e0 + e1 + e2).max(1e-8);
        [e0 * inv, e1 * inv, e2 * inv]
    }

    #[inline]
    fn eval_pos(&self, pos: &Position, legals: &[Move]) -> (Vec<f32>, [f32; 3], f32) {
        let feats = extract_features(pos);
        let (_pre, h) = self.forward_hidden(&feats);
        let wdl = self.forward_wdl(&h);

        let mut mlh = self.b_mlh;
        for i in 0..HIDDEN {
            mlh += h[i] * self.w_mlh[i];
        }
        let mlh_norm = mlh.max(0.0);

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
        (logits, wdl, mlh_norm)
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

#[inline]
fn q_to_wdl(q: f32, draw_base: f32) -> [f32; 3] {
    let q = q.clamp(-1.0, 1.0);
    let d = (draw_base * (1.0 - q * q)).clamp(0.0, 0.90);
    let w = (0.5 * (1.0 - d + q)).clamp(0.0, 1.0);
    let l = (0.5 * (1.0 - d - q)).clamp(0.0, 1.0);
    let s = (w + d + l).max(1e-6);
    [w / s, d / s, l / s]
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
struct Lc0Sample {
    feats: Vec<u16>,
    stm: u8,
    moves: Vec<(u8, u8, u8)>,
    pi: Vec<f32>,
    target_wdl: [f32; 3], // blended WDL target (deblundered z_wdl + MCTS root_q WDL)
    mlh_target: f32,      // remaining plies / 100.0
    #[allow(dead_code)]
    root_q: f32,
    #[allow(dead_code)]
    best_q: f32,
}

struct Node {
    visits: u32,
    w_sum: f32,
    d_sum: f32,
    l_sum: f32,
    edges: Vec<(Move, f32, Option<usize>)>,
    expanded: bool,
    terminal: Option<[f32; 3]>, // WDL from STM perspective at this node
}

impl Node {
    fn new() -> Self {
        Node {
            visits: 0,
            w_sum: 0.0,
            d_sum: 0.0,
            l_sum: 0.0,
            edges: Vec::new(),
            expanded: false,
            terminal: None,
        }
    }
    #[inline]
    fn q_stm(&self) -> f32 {
        if self.visits == 0 {
            0.0
        } else {
            (self.w_sum - self.l_sum) / self.visits as f32
        }
    }
    #[inline]
    fn d_stm(&self) -> f32 {
        if self.visits == 0 {
            0.0
        } else {
            self.d_sum / self.visits as f32
        }
    }
}

fn expand_node(nodes: &mut Vec<Node>, idx: usize, pos: &mut Position, net: &Lc0Net) -> [f32; 3] {
    if pos.is_draw() {
        let wdl = [0.0, 1.0, 0.0];
        nodes[idx].expanded = true;
        nodes[idx].terminal = Some(wdl);
        return wdl;
    }
    let legals = legal_moves(pos);
    if legals.is_empty() {
        let wdl = if pos.in_check() {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        nodes[idx].expanded = true;
        nodes[idx].terminal = Some(wdl);
        return wdl;
    }
    let (priors, wdl, _mlh) = net.eval_pos(pos, &legals);
    nodes[idx].edges = legals.into_iter().zip(priors.into_iter()).map(|(m, p)| (m, p, None)).collect();
    nodes[idx].expanded = true;
    wdl
}

struct MctsResult {
    dist: Vec<(Move, u32, f32)>, // (move, visits, child_q_from_root_stm)
    done_sims: usize,
    root_q: f32,
    root_d: f32,
    best_q: f32,
}

fn mcts_search(
    root_pos: &Position,
    net: &Lc0Net,
    sims: usize,
    c_puct: f32,
    add_noise: bool,
    rng: &mut Rng,
    deadline: Option<Instant>,
) -> MctsResult {
    let mut nodes: Vec<Node> = Vec::with_capacity(sims + 2);
    nodes.push(Node::new());
    let mut p0 = root_pos.clone();
    let root_wdl = expand_node(&mut nodes, 0, &mut p0, net);
    nodes[0].visits = 1;
    nodes[0].w_sum = root_wdl[0];
    nodes[0].d_sum = root_wdl[1];
    nodes[0].l_sum = root_wdl[2];

    if nodes[0].edges.is_empty() {
        return MctsResult {
            dist: Vec::new(),
            done_sims: 1,
            root_q: root_wdl[0] - root_wdl[2],
            root_d: root_wdl[1],
            best_q: root_wdl[0] - root_wdl[2],
        };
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
    let mut path: Vec<usize> = Vec::with_capacity(64);
    for s in 0..sims {
        if let Some(dl) = deadline {
            if s > 0 && (s & 15) == 0 && Instant::now() >= dl {
                break;
            }
        }
        let mut pos = root_pos.clone();
        let mut cur = 0usize;
        path.clear();

        // First-play urgency (FPU) reduction like LC0
        let leaf_wdl = loop {
            if let Some(tw) = nodes[cur].terminal {
                break tw;
            }
            if !nodes[cur].expanded {
                break expand_node(&mut nodes, cur, &mut pos, net);
            }
            let n_sqrt = (nodes[cur].visits as f32).max(1.0).sqrt();
            let fpu_q = nodes[cur].q_stm() - 0.15;
            let mut best_e = 0usize;
            let mut best_u = f32::NEG_INFINITY;
            for (ei, &(_mv, prior, child_opt)) in nodes[cur].edges.iter().enumerate() {
                let (cn, cq) = if let Some(ci) = child_opt {
                    let ch = &nodes[ci];
                    if ch.visits > 0 {
                        (ch.visits as f32, -ch.q_stm())
                    } else {
                        (0.0, fpu_q)
                    }
                } else {
                    (0.0, fpu_q)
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
            path.push(cur);
            cur = next_idx;
            if nodes[cur].visits == 0 {
                if let Some(tw) = nodes[cur].terminal {
                    break tw;
                }
                break expand_node(&mut nodes, cur, &mut pos, net);
            }
        };

        // Backup WDL swapping W <-> L each ply
        let mut wdl = leaf_wdl;
        nodes[cur].visits += 1;
        nodes[cur].w_sum += wdl[0];
        nodes[cur].d_sum += wdl[1];
        nodes[cur].l_sum += wdl[2];
        for &pi in path.iter().rev() {
            wdl = [wdl[2], wdl[1], wdl[0]];
            nodes[pi].visits += 1;
            nodes[pi].w_sum += wdl[0];
            nodes[pi].d_sum += wdl[1];
            nodes[pi].l_sum += wdl[2];
        }
        done_sims += 1;
    }

    let mut best_q = f32::NEG_INFINITY;
    let dist: Vec<(Move, u32, f32)> = nodes[0]
        .edges
        .iter()
        .map(|&(mv, _p, ci)| {
            let (vn, q) = ci.map_or((0, 0.0), |idx| {
                let ch = &nodes[idx];
                (ch.visits, if ch.visits > 0 { -ch.q_stm() } else { 0.0 })
            });
            if vn > 0 && q > best_q {
                best_q = q;
            }
            (mv, vn, q)
        })
        .collect();
    let root_q = nodes[0].q_stm();
    if best_q == f32::NEG_INFINITY {
        best_q = root_q;
    }
    MctsResult {
        dist,
        done_sims,
        root_q,
        root_d: nodes[0].d_stm(),
        best_q,
    }
}

fn pick_move_temp(dist: &[(Move, u32, f32)], temp: f32, rng: &mut Rng) -> usize {
    if temp <= 0.05 {
        let mut bi = 0;
        let mut bn = 0;
        for (i, &(_, n, _)) in dist.iter().enumerate() {
            if n > bn {
                bn = n;
                bi = i;
            }
        }
        return bi;
    }
    let inv_t = 1.0 / temp;
    let weights: Vec<f32> = dist.iter().map(|&(_, n, _)| (n as f32 + 1e-6).powf(inv_t)).collect();
    let sum: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    dist.len() - 1
}

struct RawPly {
    sample: Lc0Sample,
    root_q: f32,
    root_d: f32,
    best_q: f32,
    played_q: f32,
    ply: usize,
}

fn play_selfplay_game(net: &Lc0Net, sims: usize, rng: &mut Rng) -> (Vec<Lc0Sample>, i32, usize) {
    let mut pos = Position::startpos();
    let mut history: Vec<RawPly> = Vec::with_capacity(96);
    let mut outcome_white: i32 = 0;
    let mut total_plies = 0usize;

    for ply in 0..MAX_GAME_PLIES {
        total_plies = ply;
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
        let mr = mcts_search(&pos, net, sims, 1.5, true, rng, None);
        if mr.dist.is_empty() {
            break;
        }
        let total_n: f32 = mr.dist.iter().map(|x| x.1 as f32).sum::<f32>().max(1.0);
        let stm = pos.side as usize;
        let feats = extract_features(&pos);
        let moves: Vec<(u8, u8, u8)> = mr
            .dist
            .iter()
            .map(|&(mv, _, _)| {
                let (rf, rt, pk) = encode_move_stm(mv, stm);
                (rf as u8, rt as u8, pk as u8)
            })
            .collect();
        let pi: Vec<f32> = mr.dist.iter().map(|&(_, n, _)| n as f32 / total_n).collect();

        let temp = if ply < 16 { 1.0 } else { 0.1 };
        let picked_idx = pick_move_temp(&mr.dist, temp, rng);
        let (mv, _vn, played_q) = mr.dist[picked_idx];

        history.push(RawPly {
            sample: Lc0Sample {
                feats,
                stm: stm as u8,
                moves,
                pi,
                target_wdl: [0.0, 1.0, 0.0],
                mlh_target: 0.0,
                root_q: mr.root_q,
                best_q: mr.best_q,
            },
            root_q: mr.root_q,
            root_d: mr.root_d,
            best_q: mr.best_q,
            played_q,
            ply,
        });
        pos.make_move(mv);
    }

    // LC0-style backwards deblunder repair:
    // Walk backwards from game end. Maintain current running effective WDL from White's POV.
    // Whenever a move was a large exploration blunder (best_q - played_q > DEBLUNDER_THRESHOLD),
    // repair the running value back toward the pre-blunder best_q!
    let mut running_white_q = outcome_white as f32;
    let mut repairs = 0usize;
    let mut out = Vec::with_capacity(history.len());
    for rp in history.into_iter().rev() {
        let blunder_drop = rp.best_q - rp.played_q;
        let stm_is_white = rp.sample.stm == 0;
        let mut s = rp.sample;
        let z_stm_wdl = if blunder_drop > DEBLUNDER_THRESHOLD {
            repairs += 1;
            let repaired_stm_q = rp.best_q.clamp(-1.0, 1.0);
            running_white_q = if stm_is_white { repaired_stm_q } else { -repaired_stm_q };
            q_to_wdl(repaired_stm_q, rp.root_d.clamp(0.10, 0.70))
        } else {
            let eff_stm_q = if stm_is_white { running_white_q } else { -running_white_q };
            if eff_stm_q > 0.75 {
                [1.0, 0.0, 0.0]
            } else if eff_stm_q < -0.75 {
                [0.0, 0.0, 1.0]
            } else if eff_stm_q.abs() < 0.05 {
                [0.0, 1.0, 0.0]
            } else {
                q_to_wdl(eff_stm_q, rp.root_d.clamp(0.10, 0.70))
            }
        };
        let q_stm_wdl = q_to_wdl(rp.root_q, rp.root_d.clamp(0.10, 0.70));
        s.target_wdl = [
            Q_BLEND_ALPHA * z_stm_wdl[0] + (1.0 - Q_BLEND_ALPHA) * q_stm_wdl[0],
            Q_BLEND_ALPHA * z_stm_wdl[1] + (1.0 - Q_BLEND_ALPHA) * q_stm_wdl[1],
            Q_BLEND_ALPHA * z_stm_wdl[2] + (1.0 - Q_BLEND_ALPHA) * q_stm_wdl[2],
        ];
        s.mlh_target = ((total_plies.saturating_sub(rp.ply)) as f32 / 100.0).min(2.0);
        out.push(s);
    }
    out.reverse();
    (out, outcome_white, repairs)
}

fn eval_pair_match(net_a: &Lc0Net, net_b: &Lc0Net, games: usize, sims: usize, seed: u64) -> (f32, usize, usize, usize) {
    let mut rng = Rng(seed);
    let mut w = 0usize;
    let mut d = 0usize;
    let mut l = 0usize;
    for g in 0..games {
        let a_is_white = g % 2 == 0;
        let mut pos = Position::startpos();
        for _ in 0..2 {
            let lm = legal_moves(&mut pos);
            if lm.is_empty() { break; }
            let mv = lm[rng.range(lm.len())];
            pos.make_move(mv);
        }
        let mut res_w = 0i32;
        for _ in 0..MAX_GAME_PLIES {
            if pos.is_draw() { res_w = 0; break; }
            let lm = legal_moves(&mut pos);
            if lm.is_empty() {
                res_w = if pos.in_check() {
                    if pos.side == Color::White { -1 } else { 1 }
                } else { 0 };
                break;
            }
            let a_turn = (pos.side == Color::White) == a_is_white;
            let active = if a_turn { net_a } else { net_b };
            let mr = mcts_search(&pos, active, sims, 1.5, false, &mut rng, None);
            let mv = mr.dist.iter().max_by_key(|x| x.1).unwrap().0;
            pos.make_move(mv);
        }
        let a_res = if a_is_white { res_w } else { -res_w };
        if a_res > 0 { w += 1; } else if a_res < 0 { l += 1; } else { d += 1; }
    }
    (w as f32 + 0.5 * d as f32, w, d, l)
}

struct Lc0Adam {
    m: Lc0Net,
    v: Lc0Net,
    t: f32,
}

impl Lc0Adam {
    fn zeros() -> Self {
        let z = || Lc0Net {
            w_in: vec![0.0; IN_DIM * HIDDEN],
            b_in: vec![0.0; HIDDEN],
            w_wdl: vec![0.0; 3 * HIDDEN],
            b_wdl: [0.0; 3],
            w_mlh: vec![0.0; HIDDEN],
            b_mlh: 0.0,
            w_from: vec![0.0; SQ_DIM * HIDDEN],
            b_from: vec![0.0; SQ_DIM],
            w_to: vec![0.0; SQ_DIM * HIDDEN],
            b_to: vec![0.0; SQ_DIM],
            b_promo: [0.0; PROMO_DIM],
        };
        Lc0Adam { m: z(), v: z(), t: 0.0 }
    }
}

#[inline]
fn adam_upd(p: &mut f32, m: &mut f32, v: &mut f32, g: f32, lr: f32, bc1: f32, bc2: f32) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    *m = b1 * *m + (1.0 - b1) * g;
    *v = b2 * *v + (1.0 - b2) * g * g;
    let mh = *m / bc1;
    let vh = *v / bc2;
    *p -= lr * mh / (vh.sqrt() + 1e-8);
}

fn train_epoch(net: &mut Lc0Net, adam: &mut Lc0Adam, samples: &[&Lc0Sample], lr: f32, batch_size: usize) -> (f64, f64, f64) {
    let mut g_w_in = vec![0.0f32; IN_DIM * HIDDEN];
    let mut g_b_in = vec![0.0f32; HIDDEN];
    let mut g_w_wdl = vec![0.0f32; 3 * HIDDEN];
    let mut g_b_wdl: [f32; 3];
    let mut g_w_mlh = vec![0.0f32; HIDDEN];
    let mut g_b_mlh: f32;
    let mut g_w_from = vec![0.0f32; SQ_DIM * HIDDEN];
    let mut g_b_from = vec![0.0f32; SQ_DIM];
    let mut g_w_to = vec![0.0f32; SQ_DIM * HIDDEN];
    let mut g_b_to = vec![0.0f32; SQ_DIM];
    let mut g_b_promo: [f32; PROMO_DIM];

    let (mut wdl_sum, mut pol_sum, mut mlh_sum, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);

    for chunk in samples.chunks(batch_size) {
        g_w_in.fill(0.0);
        g_b_in.fill(0.0);
        g_w_wdl.fill(0.0);
        g_b_wdl = [0.0; 3];
        g_w_mlh.fill(0.0);
        g_b_mlh = 0.0;
        g_w_from.fill(0.0);
        g_b_from.fill(0.0);
        g_w_to.fill(0.0);
        g_b_to.fill(0.0);
        g_b_promo = [0.0; PROMO_DIM];

        for smp in chunk {
            let (pre, h) = net.forward_hidden(&smp.feats);
            let mut d_h = [0.0f32; HIDDEN];

            // 1. WDL head cross-entropy
            let wdl = net.forward_wdl(&h);
            for c in 0..3 {
                let t = smp.target_wdl[c];
                if t > 0.0 {
                    wdl_sum -= (t * wdl[c].clamp(1e-7, 1.0).ln()) as f64;
                }
                let dz = wdl[c] - t;
                g_b_wdl[c] += dz;
                let gw = &mut g_w_wdl[c * HIDDEN..(c + 1) * HIDDEN];
                let w = &net.w_wdl[c * HIDDEN..(c + 1) * HIDDEN];
                for i in 0..HIDDEN {
                    gw[i] += dz * h[i];
                    d_h[i] += dz * w[i];
                }
            }

            // 2. Moves-Left auxiliary head (Huber/MSE weight 0.25)
            let mut mlh = net.b_mlh;
            for i in 0..HIDDEN {
                mlh += h[i] * net.w_mlh[i];
            }
            let diff = mlh - smp.mlh_target;
            mlh_sum += (diff * diff) as f64;
            let d_mlh = 0.25 * 2.0 * diff.clamp(-1.0, 1.0);
            g_b_mlh += d_mlh;
            for i in 0..HIDDEN {
                g_w_mlh[i] += d_mlh * h[i];
                d_h[i] += d_mlh * net.w_mlh[i];
            }

            // 3. Policy head cross-entropy
            let m = smp.moves.len();
            if m > 0 {
                let mut logits = Vec::with_capacity(m);
                let mut max_l = f32::NEG_INFINITY;
                for &(rf, rt, pk) in &smp.moves {
                    let (rfi, rti, pki) = (rf as usize, rt as usize, pk as usize);
                    let mut l = net.b_from[rfi] + net.b_to[rti] + net.b_promo[pki];
                    let wf = &net.w_from[rfi * HIDDEN..(rfi + 1) * HIDDEN];
                    let wt = &net.w_to[rti * HIDDEN..(rti + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        l += h[i] * (wf[i] + wt[i]);
                    }
                    if l > max_l { max_l = l; }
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
                        pol_sum -= (t * p.ln()) as f64;
                    }
                    let dl = p - t;
                    let (rfi, rti, pki) = (rf as usize, rt as usize, pk as usize);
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
            adam_upd(&mut net.w_in[i], &mut adam.m.w_in[i], &mut adam.v.w_in[i], g_w_in[i] * inv_n, lr, bc1, bc2);
        }
        for i in 0..HIDDEN {
            adam_upd(&mut net.b_in[i], &mut adam.m.b_in[i], &mut adam.v.b_in[i], g_b_in[i] * inv_n, lr, bc1, bc2);
            adam_upd(&mut net.w_mlh[i], &mut adam.m.w_mlh[i], &mut adam.v.w_mlh[i], g_w_mlh[i] * inv_n, lr, bc1, bc2);
        }
        adam_upd(&mut net.b_mlh, &mut adam.m.b_mlh, &mut adam.v.b_mlh, g_b_mlh * inv_n, lr, bc1, bc2);
        for i in 0..net.w_wdl.len() {
            adam_upd(&mut net.w_wdl[i], &mut adam.m.w_wdl[i], &mut adam.v.w_wdl[i], g_w_wdl[i] * inv_n, lr, bc1, bc2);
        }
        for c in 0..3 {
            adam_upd(&mut net.b_wdl[c], &mut adam.m.b_wdl[c], &mut adam.v.b_wdl[c], g_b_wdl[c] * inv_n, lr, bc1, bc2);
        }
        for i in 0..net.w_from.len() {
            adam_upd(&mut net.w_from[i], &mut adam.m.w_from[i], &mut adam.v.w_from[i], g_w_from[i] * inv_n, lr, bc1, bc2);
            adam_upd(&mut net.w_to[i], &mut adam.m.w_to[i], &mut adam.v.w_to[i], g_w_to[i] * inv_n, lr, bc1, bc2);
        }
        for i in 0..SQ_DIM {
            adam_upd(&mut net.b_from[i], &mut adam.m.b_from[i], &mut adam.v.b_from[i], g_b_from[i] * inv_n, lr, bc1, bc2);
            adam_upd(&mut net.b_to[i], &mut adam.m.b_to[i], &mut adam.v.b_to[i], g_b_to[i] * inv_n, lr, bc1, bc2);
        }
        for i in 0..PROMO_DIM {
            adam_upd(&mut net.b_promo[i], &mut adam.m.b_promo[i], &mut adam.v.b_promo[i], g_b_promo[i] * inv_n, lr, bc1, bc2);
        }
        net.apply_max_norm(2.5);
    }

    let n = cnt.max(1) as f64;
    (wdl_sum / n, pol_sum / n, mlh_sum / n)
}

fn cmd_train(out_path: &str, gens: usize, games_per_gen: usize, sims: usize, threads: usize) {
    println!(
        "Kryvex-LC0 (Leela-style WDL+MLH+Deblunder+MaxNorm prototype) | gens={gens} games/gen={games_per_gen} mcts_sims={sims} threads={threads}"
    );
    let base_net = Lc0Net::random_init(0x1C00_2E00_0000_0001);
    let mut net = base_net.clone();
    let mut adam = Lc0Adam::zeros();
    let mut replay: VecDeque<Lc0Sample> = VecDeque::with_capacity(100_000);
    let max_replay = 100_000usize;
    let mut rng = Rng(0xBEEF_1C00_CAFE_4321);

    for g in 1..=gens {
        let t0 = Instant::now();
        let done = AtomicUsize::new(0);
        let gen_samples: Vec<(Vec<Lc0Sample>, i32, usize)> = thread::scope(|scope| {
            let mut handles = Vec::new();
            for tid in 0..threads {
                let net_ref = &net;
                let done_ref = &done;
                let seed = 0x9876_5432_10FE_DCBAu64 ^ ((g as u64) << 32) ^ (tid as u64 * 0x9E37_79B9);
                handles.push(scope.spawn(move || {
                    let mut trng = Rng(seed);
                    let mut local = Vec::new();
                    loop {
                        let idx = done_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= games_per_gen { break; }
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
        let (mut gw, mut gd, mut gb, mut n_new, mut tot_repairs) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for (smps, ow, rep) in gen_samples {
            if ow > 0 { gw += 1; } else if ow < 0 { gb += 1; } else { gd += 1; }
            tot_repairs += rep;
            n_new += smps.len();
            for s in smps {
                if replay.len() >= max_replay { replay.pop_front(); }
                replay.push_back(s);
            }
        }
        let tot_sims = n_new * sims;

        let t1 = Instant::now();
        let mut refs: Vec<&Lc0Sample> = replay.iter().collect();
        let (mut wl, mut pl, mut ml) = (0.0, 0.0, 0.0);
        for _ep in 0..4 {
            for i in (1..refs.len()).rev() {
                let j = rng.range(i + 1);
                refs.swap(i, j);
            }
            let (w, p, m) = train_epoch(&mut net, &mut adam, &refs, 0.003, 128);
            wl = w;
            pl = p;
            ml = m;
        }
        let tr_sec = t1.elapsed().as_secs_f32();

        let (sc, w, d, l) = eval_pair_match(&net, &base_net, 20, sims, 0xCAFE_0000 + g as u64);
        println!(
            "Gen {g}/{gens} | selfplay={games_per_gen}g (W:{gw} D:{gd} B:{gb}, {n_new} pos, repairs={tot_repairs}, {:.0} sims/s, {sp_sec:.1}s) | replay={} | loss wdl={wl:.4} p={pl:.4} mlh={ml:.4} ({tr_sec:.1}s) | vs Gen0: {sc:.1}/20 (W:{w} D:{d} L:{l})",
            tot_sims as f32 / sp_sec,
            replay.len()
        );
        net.save(out_path);
    }
    println!("Saved final Kryvex-LC0 weights -> {out_path}");
}

fn cmd_uci(weights_path: &str, max_sims: usize) {
    let net = Arc::new(Lc0Net::load(weights_path));
    let mut pos = Position::startpos();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut rng = Rng(0x5555_6666_7777_8888);

    for line in stdin.lock().lines() {
        let line = match line { Ok(l) => l, Err(_) => break };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() { continue; }
        match toks[0] {
            "uci" => {
                let _ = writeln!(stdout, "id name Kryvex-LC0");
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
            "ucinewgame" => { pos = Position::startpos(); }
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
                    if let Ok(p) = Position::from_fen(&fen) { pos = p; }
                }
                if i < toks.len() && toks[i] == "moves" {
                    i += 1;
                    while i < toks.len() {
                        if let Some(mv) = pos.parse_uci_move(toks[i]) { pos.make_move(mv); }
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
                let mr = mcts_search(&pos, &net, max_sims, 1.5, false, &mut rng, Some(dl));
                let el_ms = t0.elapsed().as_millis().max(1) as u64;
                let best = mr.dist.iter().max_by_key(|x| x.1).map(|x| x.0).unwrap_or(Move::NONE);
                let cp = (mr.root_q.clamp(-0.99, 0.99) * 400.0) as i32;
                let nps = (mr.done_sims as u64 * 1000) / el_ms;
                let _ = writeln!(
                    stdout,
                    "info depth 1 nodes {} nps {nps} time {el_ms} score cp {cp} pv {}",
                    mr.done_sims,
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
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_lc0.lc0");
            let gens = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
            let games = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(200);
            let sims = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(96);
            let threads = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            cmd_train(out, gens, games, sims, threads);
        }
        "uci" => {
            let wp = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_lc0.lc0");
            let max_sims = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
            cmd_uci(wp, max_sims);
        }
        _ => {
            eprintln!("Usage: kryvex_lc0 train <out.lc0> [gens] [games/gen] [sims] [threads]");
            eprintln!("       kryvex_lc0 uci <weights.lc0> [max_sims]");
        }
    }
}
