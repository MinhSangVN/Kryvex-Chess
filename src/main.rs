//! Kryvex Chess Engine CLI / UCI entry point.

use kryvex::bitboard;
use kryvex::movegen::perft;
use kryvex::position::Position;
use kryvex::uci::{run_bench, run_uci_loop, ENGINE_NAME};
use std::time::Instant;

fn main() {
    bitboard::init();
    let args: Vec<String> = std::env::args().collect();

    if args.len() > 1 {
        match args[1].as_str() {
            "bench" => {
                let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(9);
                run_bench(depth);
                return;
            }
            "perft" => {
                let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
                let fen = args.get(3).map(|s| s.as_str()).unwrap_or(kryvex::position::STARTPOS_FEN);
                let mut pos = Position::from_fen(fen).expect("valid FEN");
                let t0 = Instant::now();
                let nodes = perft(&mut pos, depth);
                let ms = t0.elapsed().as_millis().max(1);
                println!("perft({depth}) = {nodes}  ({ms} ms, {} NPS)", (nodes * 1000) / ms as u64);
                return;
            }
            "--version" | "-v" => {
                println!("{ENGINE_NAME}");
                return;
            }
            _ => {}
        }
    }

    run_uci_loop();
}
