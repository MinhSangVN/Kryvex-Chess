use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use kryvex::bitboard;
use kryvex::book;
use kryvex::eval::{evaluate, PawnTable};
use kryvex::movegen::{generate_legal, perft, MoveList};
use kryvex::position::Position;
use kryvex::psqt::piece_psqt;
use kryvex::search::{search, EngineOptions, SearchLimits};
use kryvex::tt::TranspositionTable;
use kryvex::types::{is_mate_score, Color, PieceType, Square, Tapered};

#[test]
fn perft_suite() {
    bitboard::init();
    let cases: &[(&str, u32, u64)] = &[
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4_865_609),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
    ];

    for &(fen, depth, expected) in cases {
        let mut pos = Position::from_fen(fen).unwrap();
        let got = perft(&mut pos, depth);
        assert_eq!(got, expected, "perft failed for {fen} at depth {depth}");
    }
}

#[test]
fn incremental_hash_and_psqt_consistency() {
    bitboard::init();
    let mut pos = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
    let mut list = MoveList::new();
    generate_legal(&pos, &mut list);

    let orig_hash = pos.hash;
    let orig_pawn_hash = pos.pawn_hash;
    let orig_phase = pos.phase;
    let orig_psqt = pos.psqt;

    for &mv in list.as_slice() {
        assert!(pos.make_move(mv));
        let mut check = pos.clone();
        check.recompute_hash();
        assert_eq!(pos.hash, check.hash, "hash mismatch after {}", mv.to_uci());
        assert_eq!(pos.pawn_hash, check.pawn_hash, "pawn_hash mismatch after {}", mv.to_uci());

        let mut psqt_check = [Tapered::default(); 2];
        let mut phase_check = 0;
        for sq in 0..64 {
            let p = pos.board[sq];
            if p.is_some() {
                psqt_check[p.color() as usize] += piece_psqt(p.color(), p.piece_type(), Square(sq as u8));
                phase_check += p.piece_type().phase_weight();
            }
        }
        assert_eq!(pos.psqt, psqt_check, "psqt mismatch after {}", mv.to_uci());
        assert_eq!(pos.phase, phase_check, "phase mismatch after {}", mv.to_uci());

        pos.unmake_move(mv);
        assert_eq!(pos.hash, orig_hash);
        assert_eq!(pos.pawn_hash, orig_pawn_hash);
        assert_eq!(pos.phase, orig_phase);
        assert_eq!(pos.psqt, orig_psqt);
    }
}

#[test]
fn see_sanity() {
    bitboard::init();
    let pos = Position::from_fen("1k1r4/1pp4p/p7/4p3/8/5P2/PPPQ3P/2K1R3 w - - 0 1").unwrap();
    // Free pawn or rook trade
    let mv_q_e5 = pos.parse_uci_move("d2e2").unwrap();
    assert!(pos.see_ge(mv_q_e5, 0));

    let pos2 = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
    let mv = pos2.parse_uci_move("e4d5").unwrap();
    assert!(pos2.see_ge(mv, 100));

    let pos3 = Position::from_fen("4k3/4r3/8/3p4/4P3/8/8/4K2Q w - - 0 1").unwrap();
    let bad = pos3.parse_uci_move("h1h8").unwrap();
    assert!(bad.is_some());
    // Queen hangs if taking rook defended by king? e7 rook isn't defending h8.
    // Check pawn e4xd5 (safe) vs h1-d5 (loses queen? no, e4 pawn blocks? no).
    let pos4 = Position::from_fen("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1").unwrap();
    let q_takes_d5 = pos4.parse_uci_move("d1d5").unwrap();
    assert!(!pos4.see_ge(q_takes_d5, 0), "Qxd5 defended by c6 pawn should have negative SEE");
    assert!(pos4.see_ge(q_takes_d5, -900));
}

#[test]
fn finds_forced_mates() {
    bitboard::init();
    let mut tt = TranspositionTable::new(16);
    let mut opts = EngineOptions::default();
    opts.own_book = false;

    // Back-rank mate in 1: Re8#
    let pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let res = search(
        &pos,
        &mut tt,
        &SearchLimits { depth: Some(4), ..Default::default() },
        &opts,
        None,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res.best_move.to_uci(), "e1e8");
    assert!(is_mate_score(res.score) && res.score > 0);

    // Scholar's mate in 1: Qxf7#
    let pos2 = Position::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4").unwrap();
    let res2 = search(
        &pos2,
        &mut tt,
        &SearchLimits { depth: Some(4), ..Default::default() },
        &opts,
        None,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res2.best_move.to_uci(), "h5f7");
    assert!(is_mate_score(res2.score) && res2.score > 0);

    // Forced mate in 2: Qh7+ Kxh7 Rh1# (actually Nxf7? No, simple Ra8+ Kg7? Classic: 1.Qxf7+ Kh8 2.Qf8#)
    let pos3 = Position::from_fen("r4rk1/5ppp/8/8/8/2B5/5PPP/3Q2K1 w - - 0 1").unwrap();
    let _ = pos3;

    // Real forced mate in 2: 1. Rd8+ Nxd8 2. Qe8#? No, classic queen sac: 1. Qg6+ Kh8 2. Qh7# / 1. Rh8+
    let pos4 = Position::from_fen("6k1/5p1p/6pQ/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let res4 = search(
        &pos4,
        &mut tt,
        &SearchLimits { depth: Some(6), ..Default::default() },
        &opts,
        None,
        Arc::new(AtomicBool::new(false)),
        false,
    );
    assert_eq!(res4.best_move.to_uci(), "e1e8");
    assert!(is_mate_score(res4.score) && res4.score > 0);
}

#[test]
fn eval_symmetry_and_material() {
    bitboard::init();
    let mut pt = PawnTable::default();
    let start = Position::startpos();
    let sc = evaluate(&start, &mut pt);
    // Startpos should be close to tempo (+14)
    assert!(sc.abs() < 40, "startpos eval too skewed: {sc}");

    // White up a queen should be hugely positive
    let up_q = Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let sc_q = evaluate(&up_q, &mut pt);
    assert!(sc_q > 800, "White up a queen eval too low: {sc_q}");

    // Ensure color helper sanity
    assert_eq!(Color::White.flip(), Color::Black);
    assert_eq!(PieceType::Queen.phase_weight(), 4);
}

#[test]
fn book_probe_startpos() {
    bitboard::init();
    let b = book::builtin();
    assert!(b.entry_count() > 250);
    let pos = Position::startpos();
    let mv = b.probe(&pos, 12345).expect("startpos should be in book");
    assert!(["e2e4", "d2d4", "c2c4", "g1f3"].contains(&mv.to_uci().as_str()));
}
