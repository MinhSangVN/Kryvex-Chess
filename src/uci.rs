//! Universal Chess Interface (UCI) protocol implementation and CLI tools.

use std::io::{self, BufRead, Write};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use crate::book::{self, OpeningBook};
use crate::eval::{evaluate, PawnTable};
use crate::movegen::{perft, perft_divide};
use crate::position::Position;
use crate::search::{search, EngineOptions, SearchLimits};
use crate::tt::TranspositionTable;

pub const ENGINE_NAME: &str = "Kryvex 8.1 RECKLESS";
pub const ENGINE_AUTHOR: &str = "Kryvex Chess Contributors";

/// Standard benchmark FEN suite covering openings, sharp middlegames, tactics, and endgames.
const BENCH_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 b - - 0 7",
    "6k1/5pp1/p1p4p/1p1p4/3P4/2P1PN1P/PP3PP1/6K1 w - - 0 28",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7",
    "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1",
    "3r1k2/4npp1/1ppr3p/p6P/P2PPPP1/1NR5/5K2/2R5 w - - 0 1",
];

pub fn run_bench(depth: i32) {
    let mut tt = TranspositionTable::new(32);
    let mut opts = EngineOptions::default();
    opts.own_book = false;
    let limits = SearchLimits {
        depth: Some(depth),
        ..Default::default()
    };

    let start = Instant::now();
    let mut total_nodes = 0u64;

    for fen in BENCH_FENS {
        let pos = Position::from_fen(fen).expect("valid bench FEN");
        let stopped = Arc::new(AtomicBool::new(false));
        let res = search(&pos, &mut tt, &limits, &opts, None, stopped, false);
        total_nodes += res.nodes;
    }

    let elapsed_ms = start.elapsed().as_millis().max(1) as u64;
    let nps = (total_nodes * 1000) / elapsed_ms;
    println!("===========================");
    println!("Total time (ms) : {elapsed_ms}");
    println!("Nodes searched  : {total_nodes}");
    println!("Nodes/second    : {nps}");
}

pub fn run_uci_loop() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut pos = Position::startpos();
    let mut opts = EngineOptions::default();
    let mut tt = TranspositionTable::new(opts.hash_mb);
    let mut custom_book: Option<OpeningBook> = None;

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l.trim().to_string(),
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }

        let mut tokens = line.split_whitespace();
        let cmd = match tokens.next() {
            Some(c) => c,
            None => continue,
        };

        match cmd {
            "uci" => {
                println!("id name {ENGINE_NAME}");
                println!("id author {ENGINE_AUTHOR}");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name Clear Hash type button");
                println!("option name Move Overhead type spin default 20 min 0 max 5000");
                println!("option name OwnBook type check default true");
                println!("option name BookPath type string default <empty>");
                println!("option name UseNNUE type check default true");
                println!("option name EvalFile type string default assets/kryvex.nnue");
                println!("option name Contempt type spin default 8 min -200 max 200");
                println!("option name Aggression type spin default 25 min 0 max 100");
                println!("option name UCI_ShowWDL type check default false");
                println!("uciok");
                let _ = stdout.lock().flush();
            }
            "isready" => {
                // Ensure static tables and built-in book are warmed up cleanly
                crate::bitboard::init();
                let _ = book::builtin();
                println!("readyok");
                let _ = stdout.lock().flush();
            }
            "ucinewgame" => {
                tt.clear();
                pos = Position::startpos();
            }
            "setoption" => {
                let parts: Vec<&str> = line.split_whitespace().collect();
                handle_setoption(&parts, &mut opts, &mut tt, &mut custom_book);
            }
            "position" => {
                handle_position(&line, &mut pos);
            }
            "go" => {
                let limits = parse_go(&line);
                let stopped = Arc::new(AtomicBool::new(false));
                let res = search(
                    &pos,
                    &mut tt,
                    &limits,
                    &opts,
                    custom_book.as_ref(),
                    stopped,
                    true,
                );
                println!("bestmove {}", res.best_move.to_uci());
                let _ = stdout.lock().flush();
            }
            "stop" => {
                // Synchronous search finishes immediately before reading next line
            }
            "quit" => break,
            "d" => {
                print!("{}", pos.pretty());
                let _ = stdout.lock().flush();
            }
            "eval" => {
                let mut pt = PawnTable::default();
                let hce = evaluate(&pos, &mut pt);
                println!("HCE eval (stm): {hce} cp (phase {}/24)", pos.phase);
                if let Some(net) = crate::nnue::active_network() {
                    let mut acc = crate::nnue::Accumulator::default();
                    acc.refresh(&pos, &net);
                    let nn = acc.evaluate(pos.side, pos.occupancy().count_ones() as usize, &net);
                    println!("NNUE eval (stm): {nn} cp (active: {})", opts.use_nnue);
                } else {
                    println!("NNUE eval: <no weights loaded, using HCE>");
                }
                let _ = stdout.lock().flush();
            }
            "bench" => {
                let d = tokens.next().and_then(|s| s.parse().ok()).unwrap_or(9);
                run_bench(d);
            }
            "perft" => {
                let d = tokens.next().and_then(|s| s.parse().ok()).unwrap_or(4);
                let t0 = Instant::now();
                let (div, total) = perft_divide(&mut pos, d);
                let ms = t0.elapsed().as_millis().max(1);
                for (mv, count) in div {
                    println!("{}: {count}", mv.to_uci());
                }
                println!("\nNodes: {total}  Time: {ms}ms  NPS: {}", (total * 1000) / ms as u64);
                let _ = stdout.lock().flush();
            }
            "perft_fast" => {
                let d = tokens.next().and_then(|s| s.parse().ok()).unwrap_or(5);
                let t0 = Instant::now();
                let total = perft(&mut pos, d);
                let ms = t0.elapsed().as_millis().max(1);
                println!("Nodes: {total}  Time: {ms}ms  NPS: {}", (total * 1000) / ms as u64);
            }
            "bookinfo" => {
                let active = custom_book.as_ref().unwrap_or_else(|| book::builtin());
                println!("Book positions loaded: {}", active.entry_count());
                if let Some(m) = active.probe(&pos, 0x42) {
                    println!("Book suggestion: {}", m.to_uci());
                } else {
                    println!("Position not in book");
                }
            }
            _ => {}
        }
    }
}

fn handle_setoption(
    parts: &[&str],
    opts: &mut EngineOptions,
    tt: &mut TranspositionTable,
    custom_book: &mut Option<OpeningBook>,
) {
    let name_pos = parts.iter().position(|&p| p.eq_ignore_ascii_case("name"));
    let value_pos = parts.iter().position(|&p| p.eq_ignore_ascii_case("value"));
    let Some(ni) = name_pos else { return };

    let name = match value_pos {
        Some(vi) => parts[(ni + 1)..vi].join(" "),
        None => parts[(ni + 1)..].join(" "),
    }
    .to_ascii_lowercase();

    let value = value_pos
        .map(|vi| parts[(vi + 1)..].join(" "))
        .unwrap_or_default();

    match name.as_str() {
        "hash" => {
            if let Ok(mb) = value.parse::<usize>() {
                opts.hash_mb = mb.clamp(1, 4096);
                tt.resize(opts.hash_mb);
            }
        }
        "threads" => {
            if let Ok(t) = value.parse::<usize>() {
                opts.threads = t.clamp(1, 64);
            }
        }
        "clear hash" => {
            tt.clear();
        }
        "move overhead" => {
            if let Ok(oh) = value.parse::<u64>() {
                opts.move_overhead_ms = oh.clamp(0, 5000);
            }
        }
        "ownbook" => {
            opts.own_book = value.eq_ignore_ascii_case("true");
        }
        "usennue" => {
            opts.use_nnue = value.eq_ignore_ascii_case("true");
        }
        "evalfile" => {
            let trimmed = value.trim();
            if !trimmed.is_empty() && trimmed != "<empty>" {
                match crate::nnue::load_custom_network(trimmed) {
                    Ok(()) => {
                        println!("info string Loaded NNUE weights '{trimmed}'");
                        opts.eval_file = Some(trimmed.to_string());
                    }
                    Err(e) => println!("info string {e}"),
                }
            }
        }
        "uci_showwdl" => {
            opts.show_wdl = value.eq_ignore_ascii_case("true");
        }
        "contempt" => {
            if let Ok(c) = value.parse::<i32>() {
                opts.contempt = c.clamp(-200, 200);
            }
        }
        "aggression" => {
            if let Ok(a) = value.parse::<i32>() {
                opts.aggression = a.clamp(0, 100);
            }
        }
        "bookpath" => {
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed == "<empty>" {
                opts.book_path = None;
                *custom_book = None;
            } else {
                match OpeningBook::load_file(trimmed) {
                    Ok(b) => {
                        println!("info string Loaded custom book '{}' ({} positions)", trimmed, b.entry_count());
                        opts.book_path = Some(trimmed.to_string());
                        *custom_book = Some(b);
                    }
                    Err(e) => {
                        println!("info string {e}");
                    }
                }
            }
        }
        _ => {}
    }
}

fn handle_position(line: &str, pos: &mut Position) {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }

    let moves_idx = parts.iter().position(|&p| p == "moves");
    let mut new_pos = if parts[1] == "startpos" {
        Position::startpos()
    } else if parts[1] == "fen" {
        let end = moves_idx.unwrap_or(parts.len());
        let fen = parts[2..end].join(" ");
        match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("info string {e}");
                return;
            }
        }
    } else {
        return;
    };

    if let Some(mi) = moves_idx {
        for &m_str in &parts[(mi + 1)..] {
            if let Some(mv) = new_pos.parse_uci_move(m_str) {
                new_pos.make_move(mv);
            } else {
                eprintln!("info string Illegal move '{m_str}' ignored");
                break;
            }
        }
    }

    *pos = new_pos;
}

fn parse_go(line: &str) -> SearchLimits {
    let mut limits = SearchLimits::default();
    let parts: Vec<&str> = line.split_whitespace().collect();
    let mut i = 1;
    while i < parts.len() {
        match parts[i] {
            "depth" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.depth = Some(v);
                }
                i += 2;
            }
            "nodes" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.nodes = Some(v);
                }
                i += 2;
            }
            "movetime" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.movetime_ms = Some(v);
                }
                i += 2;
            }
            "wtime" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.wtime_ms = Some(v);
                }
                i += 2;
            }
            "btime" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.btime_ms = Some(v);
                }
                i += 2;
            }
            "winc" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.winc_ms = Some(v);
                }
                i += 2;
            }
            "binc" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.binc_ms = Some(v);
                }
                i += 2;
            }
            "movestogo" => {
                if let Some(v) = parts.get(i + 1).and_then(|s| s.parse().ok()) {
                    limits.movestogo = Some(v);
                }
                i += 2;
            }
            "infinite" => {
                limits.infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    limits
}
