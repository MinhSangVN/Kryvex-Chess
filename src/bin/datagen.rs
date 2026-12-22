//! Fast multithreaded self-play data generator for Kryvex 3.0 NNUE training.
//!
//! Outputs compact 32-byte binary TrainingSample records:
//!   - occ: u64 (occupancy bitboard)
//!   - pieces: [u8; 16] (up to 32 piece indices 0..12 packed as 4-bit nibbles in LSB order)
//!   - score: i16 (side-to-move centipawn search evaluation)
//!   - stm: u8 (0=White, 1=Black)
//!   - result: u8 (2=White win, 1=Draw, 0=Black win)
//!   - pad: [u8; 4]

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use kryvex::bitboard::pop_lsb;
use kryvex::movegen::{generate_moves, MoveList};
use kryvex::position::Position;
use kryvex::search::{search, EngineOptions, SearchLimits};
use kryvex::tt::TranspositionTable;
use kryvex::types::{is_mate_score, Color, Piece};

#[derive(Copy, Clone)]
pub struct TrainingSample {
    pub occ: u64,
    pub pieces: [u8; 16],
    pub score: i16,
    pub stm: u8,
    pub result: u8,
}

impl TrainingSample {
    fn encode(pos: &Position, score: i32, result: u8) -> Self {
        let mut occ = pos.occupancy();
        let mut pieces = [0u8; 16];
        let mut idx = 0usize;
        let mut bb = occ;
        while bb != 0 && idx < 32 {
            let sq = pop_lsb(&mut bb);
            let p = pos.piece_at(sq) as u8;
            if idx % 2 == 0 {
                pieces[idx / 2] |= p & 0x0F;
            } else {
                pieces[idx / 2] |= (p & 0x0F) << 4;
            }
            idx += 1;
        }
        // Zero-safe normalization if ever > 32 pieces (impossible in legal chess)
        occ = pos.occupancy();
        TrainingSample {
            occ,
            pieces,
            score: score.clamp(-3000, 3000) as i16,
            stm: pos.side as u8,
            result,
        }
    }

    fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(&self.occ.to_le_bytes())?;
        w.write_all(&self.pieces)?;
        w.write_all(&self.score.to_le_bytes())?;
        w.write_all(&[self.stm, self.result, 0, 0, 0, 0])?;
        Ok(())
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
}

const OPENING_SEEDS: &[&str] = &[
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6",
    "e2e4 c7c5 g1f3 b8c6 f1b5",
    "e2e4 c7c5 c2c3 d7d5 e4d5 d8d5",
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4",
    "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6",
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",
    "e2e4 d7d5 e4d5 d8d5 b1c3",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 g2g3",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3",
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6",
    "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",
    "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5",
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6",
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6",
    "d2d4 g8f6 c1g5 d7d5",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6",
    "g1f3 d7d5 d2d4 g8f6 c2c4 e7e6",
    "g1f3 g8f6 g2g3 d7d5 f1g2 c7c6",
    "e2e4 e7e5 b1c3 g8f6 f1c4",
    "d2d4 d7d5 g1f3 g8f6 c2c4 c7c6",
    "e2e4 c7c5 g1f3 d7d6 f1b5 c8d7",
    "",
];

fn random_legal_move(pos: &mut Position, rng: &mut Rng) -> Option<kryvex::types::Move> {
    let mut list = MoveList::new();
    generate_moves::<false>(pos, &mut list);
    let mut legals = Vec::with_capacity(list.len());
    for i in 0..list.len() {
        let mv = list.get(i);
        if pos.make_move(mv) {
            pos.unmake_move(mv);
            legals.push(mv);
        }
    }
    if legals.is_empty() {
        None
    } else {
        Some(legals[rng.range(legals.len())])
    }
}

fn play_selfplay_game(
    tt: &mut TranspositionTable,
    opts: &EngineOptions,
    depth: i32,
    fixed_nodes: Option<u64>,
    use_genfens: bool,
    seeds: &[Vec<String>],
    rng: &mut Rng,
) -> (Vec<TrainingSample>, u8, u64, u64) {
    tt.clear();
    let mut pos = Position::startpos();
    if use_genfens {
        // Incipit-style opening diversification: 8-9 random legal plies, reject if |eval| > 500
        let mut found = false;
        for _attempt in 0..8 {
            let mut cand = Position::startpos();
            let rp = 8 + rng.range(2); // 8 or 9 random plies
            let mut ok = true;
            for _ in 0..rp {
                if let Some(mv) = random_legal_move(&mut cand, rng) {
                    cand.make_move(mv);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || cand.is_draw() {
                continue;
            }
            let check_lim = SearchLimits {
                nodes: Some(2500),
                ..Default::default()
            };
            let stopped = Arc::new(AtomicBool::new(false));
            let sr = search(&cand, tt, &check_lim, opts, None, stopped, false);
            if !is_mate_score(sr.score) && sr.score.abs() <= 500 {
                pos = cand;
                found = true;
                break;
            }
        }
        if !found {
            return (Vec::new(), 1, 0, 0);
        }
    } else if !seeds.is_empty() {
        let line = &seeds[rng.range(seeds.len())];
        for tok in line {
            if let Some(mv) = pos.parse_uci_move(tok) {
                if !pos.make_move(mv) {
                    break;
                }
            }
        }
        // Add 0..=3 random legal moves after book for richer position coverage
        let rand_plies = rng.range(4);
        for _ in 0..rand_plies {
            if let Some(mv) = random_legal_move(&mut pos, rng) {
                pos.make_move(mv);
            } else {
                return (Vec::new(), 1, 0, 0);
            }
        }
    } else {
        let seed_line = OPENING_SEEDS[rng.range(OPENING_SEEDS.len())];
        if !seed_line.is_empty() {
            for tok in seed_line.split_whitespace() {
                if let Some(mv) = pos.parse_uci_move(tok) {
                    if !pos.make_move(mv) {
                        break;
                    }
                }
            }
        }
        let rand_plies = rng.range(3);
        for _ in 0..rand_plies {
            if let Some(mv) = random_legal_move(&mut pos, rng) {
                pos.make_move(mv);
            } else {
                return (Vec::new(), 1, 0, 0);
            }
        }
    }

    let limits = if let Some(n) = fixed_nodes {
        SearchLimits {
            nodes: Some(n),
            ..Default::default()
        }
    } else {
        SearchLimits {
            depth: Some(depth),
            ..Default::default()
        }
    };

    let mut pending: Vec<(Position, i32)> = Vec::with_capacity(96);
    let mut high_score_streak = 0i32;
    let mut draw_streak = 0i32;
    let mut result: Option<u8> = None; // 2=W, 1=D, 0=B
    let mut total_nodes = 0u64;
    let mut total_moves = 0u64;

    for ply in 0..180usize {
        if pos.is_draw() {
            result = Some(1);
            break;
        }
        let mut list = MoveList::new();
        generate_moves::<false>(&pos, &mut list);
        let mut has_legal = false;
        for i in 0..list.len() {
            let mv = list.get(i);
            if pos.make_move(mv) {
                pos.unmake_move(mv);
                has_legal = true;
                break;
            }
        }
        if !has_legal {
            result = if pos.in_check() {
                Some(if pos.side == Color::White { 0 } else { 2 })
            } else {
                Some(1)
            };
            break;
        }

        let stopped = Arc::new(AtomicBool::new(false));
        let sr = search(&pos, tt, &limits, opts, None, stopped, false);
        total_nodes += sr.nodes;
        total_moves += 1;
        let mv = sr.best_move;
        if mv.is_none() || !pos.is_pseudo_legal(mv) {
            result = Some(1);
            break;
        }

        let white_score = if pos.side == Color::White {
            sr.score
        } else {
            -sr.score
        };

        // Keep only quiet, non-check, non-mate positions for crisp NNUE training
        if ply >= 2
            && !pos.in_check()
            && !pos.is_tactical(mv)
            && !is_mate_score(sr.score)
            && sr.score.abs() < 2400
        {
            pending.push((pos.clone(), sr.score));
        }

        // Fast adjudication
        if is_mate_score(sr.score) && sr.score.abs() > 29000 {
            result = Some(if white_score > 0 { 2 } else { 0 });
            break;
        }
        if white_score >= 950 {
            high_score_streak = (high_score_streak + 1).max(1);
            draw_streak = 0;
        } else if white_score <= -950 {
            high_score_streak = (high_score_streak - 1).min(-1);
            draw_streak = 0;
        } else if ply >= 60 && white_score.abs() <= 15 {
            draw_streak += 1;
            high_score_streak = 0;
        } else {
            high_score_streak = 0;
            draw_streak = 0;
        }

        if high_score_streak >= 4 {
            result = Some(2);
            break;
        }
        if high_score_streak <= -4 {
            result = Some(0);
            break;
        }
        if draw_streak >= 8 {
            result = Some(1);
            break;
        }

        if !pos.make_move(mv) {
            result = Some(1);
            break;
        }
    }

    let final_res = result.unwrap_or(1);
    let _ = Piece::None;
    let out = pending
        .into_iter()
        .map(|(p, sc)| TrainingSample::encode(&p, sc, final_res))
        .collect();
    (out, final_res, total_nodes, total_moves)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_path = args.get(1).map(|s| s.as_str()).unwrap_or("/tmp/kryvex_datagen.bin");
    let target_games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1200);
    let mode_arg = args.get(3).map(|s| s.as_str()).unwrap_or("5");
    let (depth, fixed_nodes, default_genfens) = if let Some(ns) = mode_arg.strip_prefix("nodes:") {
        let n: u64 = ns.parse().expect("invalid nodes:<N>");
        (0, Some(n), true)
    } else {
        (mode_arg.parse().unwrap_or(5), None, false)
    };
    let use_genfens = default_genfens || args.iter().any(|a| a == "--genfens");
    let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
    let use_nnue: bool = args
        .get(5)
        .map(|s| s.eq_ignore_ascii_case("true") || s == "1")
        .unwrap_or(false);
    let eval_file: Option<String> = args
        .get(6)
        .filter(|s| !s.starts_with("--"))
        .cloned();

    println!(
        "Kryvex Datagen | out={out_path} games={target_games} mode={} genfens={use_genfens} threads={threads} use_nnue={use_nnue} eval={}",
        if let Some(n) = fixed_nodes { format!("nodes:{n}") } else { format!("d{depth}") },
        eval_file.as_deref().unwrap_or("default")
    );
    let t0 = Instant::now();
    let done_games = AtomicUsize::new(0);
    let total_samples = AtomicUsize::new(0);
    let wins = AtomicUsize::new(0);
    let draws = AtomicUsize::new(0);
    let losses = AtomicUsize::new(0);
    let tot_nodes = std::sync::atomic::AtomicU64::new(0);
    let tot_moves = std::sync::atomic::AtomicU64::new(0);

    let file = File::create(out_path).expect("create datagen output");
    let writer = Mutex::new(BufWriter::with_capacity(1 << 20, file));

    if let Some(ref p) = eval_file {
        match kryvex::nnue::load_custom_network(p) {
            Ok(_) => println!("Loaded custom NNUE weights: {p}"),
            Err(e) => panic!("failed to load NNUE weights from {p}: {e}"),
        }
    }

    // Load diverse Lichess CC0 opening book lines for rich, sound self-play seeds
    let mut seeds: Vec<Vec<String>> = Vec::new();
    if let Ok(txt) = std::fs::read_to_string("assets/lichess_openings.txt") {
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((_, moves)) = line.split_once('|') {
                let toks: Vec<String> = moves.split_whitespace().map(|s| s.to_string()).collect();
                if toks.len() >= 4 {
                    seeds.push(toks);
                }
            }
        }
    }
    let seeds_arc = Arc::new(seeds);
    println!("Loaded {} diverse Lichess CC0 opening seeds", seeds_arc.len());

    let mut opts = EngineOptions::default();
    opts.own_book = false;
    opts.use_nnue = use_nnue;
    opts.hash_mb = 16;
    opts.aggression = 0; // Pure objective evaluation labels for NNUE training!
    opts.contempt = 0;
    opts.eval_file = eval_file;

    thread::scope(|scope| {
        for tid in 0..threads {
            let opts_c = opts.clone();
            let seeds_c = seeds_arc.clone();
            let done_ref = &done_games;
            let samp_ref = &total_samples;
            let wins_ref = &wins;
            let draws_ref = &draws;
            let losses_ref = &losses;
            let tn_ref = &tot_nodes;
            let tm_ref = &tot_moves;
            let w_ref = &writer;
            scope.spawn(move || {
                let mut tt = TranspositionTable::new(16);
                let mut rng = Rng(
                    0x9E37_79B9_7F4A_7C15u64
                        ^ ((tid as u64 + 1) * 0xBF58_476D_1CE4_E5B9)
                        ^ (std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos() as u64)
                            .unwrap_or(42)),
                );
                let mut local_buf: Vec<TrainingSample> = Vec::with_capacity(4096);

                loop {
                    let g = done_ref.fetch_add(1, Ordering::Relaxed);
                    if g >= target_games {
                        break;
                    }
                    let (samples, res, gn, gm) = play_selfplay_game(
                        &mut tt, &opts_c, depth, fixed_nodes, use_genfens, &seeds_c, &mut rng,
                    );
                    match res {
                        2 => { wins_ref.fetch_add(1, Ordering::Relaxed); }
                        1 => { draws_ref.fetch_add(1, Ordering::Relaxed); }
                        _ => { losses_ref.fetch_add(1, Ordering::Relaxed); }
                    }
                    tn_ref.fetch_add(gn, Ordering::Relaxed);
                    tm_ref.fetch_add(gm, Ordering::Relaxed);
                    let sc = samples.len();
                    local_buf.extend(samples);
                    samp_ref.fetch_add(sc, Ordering::Relaxed);

                    if local_buf.len() >= 2048 {
                        if let Ok(mut w) = w_ref.lock() {
                            for s in local_buf.drain(..) {
                                let _ = s.write_to(&mut *w);
                            }
                        }
                    }

                    if (g + 1) % 100 == 0 || g + 1 == target_games {
                        let s_now = samp_ref.load(Ordering::Relaxed);
                        let el = t0.elapsed().as_secs_f64().max(0.01);
                        println!(
                            "  [{:4}/{target_games}] samples={s_now} ({:.0} samp/s, {:.1}s)",
                            g + 1,
                            s_now as f64 / el,
                            el
                        );
                    }
                }

                if !local_buf.is_empty() {
                    if let Ok(mut w) = w_ref.lock() {
                        for s in local_buf.drain(..) {
                            let _ = s.write_to(&mut *w);
                        }
                    }
                }
            });
        }
    });

    writer.into_inner().unwrap().flush().unwrap();
    let el = t0.elapsed().as_secs_f64().max(0.01);
    let ts = total_samples.load(Ordering::Relaxed);
    let w = wins.load(Ordering::Relaxed);
    let d = draws.load(Ordering::Relaxed);
    let l = losses.load(Ordering::Relaxed);
    let avg_n = tot_nodes.load(Ordering::Relaxed) as f64 / tot_moves.load(Ordering::Relaxed).max(1) as f64;
    println!(
        "DONE: {target_games} games (W:{w} D:{d} B:{l}, avg_nodes={avg_n:.0}/mv) -> {ts} quiet samples in {el:.1}s ({:.0} samp/s) -> {out_path}",
        ts as f64 / el
    );
}
