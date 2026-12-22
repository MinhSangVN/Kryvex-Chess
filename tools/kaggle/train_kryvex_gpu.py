#!/usr/bin/env python3
"""
Kryvex KRVN v3 GPU Trainer (PyTorch CUDA / T4 / Colab / Kaggle)

Architecture (exact match to src/nnue.rs Format v3):
  (768 -> 512) x 2 -> 8 output buckets (by piece count)
  Activation: SCReLU — clamp(x, 0, 1)^2
  Quantization: QA=255, QB=64, EVAL_SCALE=400, out_w clamped [-127, 127]
  Output size: 803,880 bytes exact KRVN v3 binary.

Upgrades over CPU trainer:
  - Multi-file / glob loading of Kryvex 32-byte self-play .bin chunks
  - Warm-start fine-tuning (--init assets/kryvex.nnue)
  - On-the-fly 2x horizontal mirror augmentation (feature ^ 7)
  - Decoupled AdamW + linear warmup + cosine LR decay
  - Exponential Moving Average (EMA) shadow weights for smoother Elo
  - Phase-dependent WDL blending (--lambda-mid / --lambda-end)
  - Vectorized EmbeddingBag forward pass on GPU (T4/P100/A100)

Example (Kaggle T4):
  python3 tools/kaggle/train_kryvex_gpu.py \\
    --data "/kaggle/input/**/*.bin" \\
    --init assets/kryvex.nnue \\
    --out /kaggle/working/kryvex_gpu.nnue \\
    --epochs 20 --batch 16384 --lr 0.0008 --wd-ft 0.50 --wd-out 0.10
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import struct
import time
from pathlib import Path
from typing import List, Tuple

INPUT_SIZE = 768
HIDDEN_SIZE = 512
OUT_SIZE = HIDDEN_SIZE * 2
OUTPUT_BUCKETS = 8
QA = 255
QB = 64
EVAL_SCALE = 400
MAGIC = b"KRVN"
FORMAT_VERSION_V3 = 3
SAMPLE_BYTES = 32
EXPECTED_NNUE_BYTES = 24 + (
    INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * (OUT_SIZE + 1)
) * 2


def output_bucket(piece_count: int) -> int:
    return min(max(piece_count - 2, 0) // 4, OUTPUT_BUCKETS - 1)


def feature_index(persp: int, p_raw: int, sq: int) -> int:
    pc = p_raw // 6
    pt = p_raw % 6
    rel_color = pc ^ persp
    rel_sq = sq if persp == 0 else (sq ^ 56)
    return rel_color * 384 + pt * 64 + rel_sq


def load_krvn_v3(path: str) -> Tuple[list, list, list, list]:
    """Load exact KRVN v3 bytes into float lists (ft_w, ft_b, out_w, out_b)."""
    data = Path(path).read_bytes()
    if len(data) != EXPECTED_NNUE_BYTES:
        raise ValueError(f"{path}: got {len(data)} bytes, expected {EXPECTED_NNUE_BYTES}")
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: invalid magic {data[:4]!r}")
    ver, hidden, qa, qb, scale = struct.unpack_from("<5I", data, 4)
    if ver != FORMAT_VERSION_V3 or hidden != HIDDEN_SIZE:
        raise ValueError(f"{path}: unsupported header ver={ver} hidden={hidden}")

    off = 24
    n_ft = INPUT_SIZE * HIDDEN_SIZE
    ft_w_i16 = struct.unpack_from(f"<{n_ft}h", data, off)
    off += n_ft * 2
    ft_b_i16 = struct.unpack_from(f"<{HIDDEN_SIZE}h", data, off)
    off += HIDDEN_SIZE * 2
    n_ow = OUTPUT_BUCKETS * OUT_SIZE
    out_w_i16 = struct.unpack_from(f"<{n_ow}h", data, off)
    off += n_ow * 2
    out_b_i16 = struct.unpack_from(f"<{OUTPUT_BUCKETS}h", data, off)

    inv_qa = 1.0 / QA
    inv_qb = 1.0 / QB
    inv_qab = 1.0 / (QA * QB)
    return (
        [w * inv_qa for w in ft_w_i16],
        [b * inv_qa for b in ft_b_i16],
        [w * inv_qb for w in out_w_i16],
        [b * inv_qab for b in out_b_i16],
    )


def save_krvn_v3(path: str, ft_w, ft_b, out_w, out_b) -> None:
    """Save float weights/arrays to bit-exact 803,880-byte KRVN v3 file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4s5I", MAGIC, FORMAT_VERSION_V3, HIDDEN_SIZE, QA, QB, EVAL_SCALE
    )
    ft_w_i16 = [
        max(-32768, min(32767, int(round(float(v) * QA)))) for v in ft_w
    ]
    ft_b_i16 = [
        max(-32768, min(32767, int(round(float(v) * QA)))) for v in ft_b
    ]
    # Strictly [-127, 127] so SIMD mullo_epi16(u, w) in Kryvex never overflows
    out_w_i16 = [
        max(-127, min(127, int(round(float(v) * QB)))) for v in out_w
    ]
    out_b_i16 = [
        max(-32768, min(32767, int(round(float(v) * QA * QB)))) for v in out_b
    ]

    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{len(ft_w_i16)}h", *ft_w_i16))
        f.write(struct.pack(f"<{len(ft_b_i16)}h", *ft_b_i16))
        f.write(struct.pack(f"<{len(out_w_i16)}h", *out_w_i16))
        f.write(struct.pack(f"<{len(out_b_i16)}h", *out_b_i16))

    actual = os.path.getsize(path)
    if actual != EXPECTED_NNUE_BYTES:
        raise RuntimeError(f"Saved {actual} bytes, expected {EXPECTED_NNUE_BYTES}")


def expand_data_files(patterns: List[str]) -> List[str]:
    files: List[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            files.extend(h for h in hits if os.path.isfile(h))
        elif os.path.isfile(pat):
            files.append(pat)
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for f in files:
        rp = os.path.realpath(f)
        if rp not in seen:
            seen.add(rp)
            uniq.append(f)
    return uniq


def decode_dataset_numpy(files: List[str], max_samples: int = 0):
    """
    Fast vectorized decode of Kryvex 32-byte samples into compact padded int16 arrays:
      stm_feats:  [N, 32] uint16 (padded with 768 = padding_idx)
      nstm_feats: [N, 32] uint16 (padded with 768 = padding_idx)
      bucket:     [N]     uint8
      score:      [N]     float32 (STM centipawns)
      result:     [N]     float32 (STM WDL: 1.0, 0.5, 0.0)
      piece_cnt:  [N]     uint8
    """
    import numpy as np

    chunks_stm, chunks_nstm, chunks_bk = [], [], []
    chunks_sc, chunks_res, chunks_pc = [], [], []
    total = 0

    for fp in files:
        sz = os.path.getsize(fp)
        n = sz // SAMPLE_BYTES
        if n == 0:
            continue
        if max_samples > 0 and total + n > max_samples:
            n = max_samples - total
        raw = np.fromfile(fp, dtype=np.uint8, count=n * SAMPLE_BYTES).reshape(n, SAMPLE_BYTES)

        occ = raw[:, 0:8].copy().view(np.uint64).ravel()
        pieces_bytes = raw[:, 8:24]  # [n, 16]
        scores = raw[:, 24:26].copy().view(np.int16).ravel().astype(np.float32)
        stm = raw[:, 26].astype(np.int32)
        raw_res = raw[:, 27].astype(np.float32)  # 2=W, 1=D, 0=B
        white_res = raw_res * 0.5
        stm_res = np.where(stm == 0, white_res, 1.0 - white_res).astype(np.float32)

        # Unpack 32 4-bit piece nibbles: [n, 32]
        p_raw = np.empty((n, 32), dtype=np.uint8)
        p_raw[:, 0::2] = pieces_bytes & 0x0F
        p_raw[:, 1::2] = pieces_bytes >> 4

        # Extract ordered set bit squares from occ (LSB-first, matching pop_lsb)
        stm_f = np.full((n, 32), INPUT_SIZE, dtype=np.uint16)
        nstm_f = np.full((n, 32), INPUT_SIZE, dtype=np.uint16)
        pcnt = np.zeros(n, dtype=np.uint8)

        cur_occ = occ.copy()
        for k in range(32):
            active = cur_occ != 0
            if not active.any():
                break
            # Isolate LSB and get square index 0..63 via de Bruijn / bit_length trick
            lsb = cur_occ & (~cur_occ + np.uint64(1))
            sq = np.zeros(n, dtype=np.int32)
            # Vectorized log2 for exact power-of-2 lsb using bit tests (6 ops, exact!)
            for b in range(6):
                mask_hi = np.uint64(
                    0xFFFFFFFF00000000 if b == 5 else
                    0xFFFF0000FFFF0000 if b == 4 else
                    0xFF00FF00FF00FF00 if b == 3 else
                    0xF0F0F0F0F0F0F0F0 if b == 2 else
                    0xCCCCCCCCCCCCCCCC if b == 1 else
                    0xAAAAAAAAAAAAAAAA
                )
                sq |= ((lsb & mask_hi) != 0).astype(np.int32) << b
            cur_occ &= cur_occ - np.uint64(1)

            pr = p_raw[:, k].astype(np.int32)
            valid = active & (pr < 12)
            if valid.any():
                pc = pr[valid] // 6
                pt = pr[valid] % 6
                st = stm[valid]
                sqv = sq[valid]

                rel_c_stm = pc ^ st
                rel_sq_stm = np.where(st == 0, sqv, sqv ^ 56)
                stm_f[valid, k] = (rel_c_stm * 384 + pt * 64 + rel_sq_stm).astype(np.uint16)

                nst = 1 - st
                rel_c_nstm = pc ^ nst
                rel_sq_nstm = np.where(nst == 0, sqv, sqv ^ 56)
                nstm_f[valid, k] = (rel_c_nstm * 384 + pt * 64 + rel_sq_nstm).astype(np.uint16)
                pcnt[valid] += 1

        bk = np.clip((pcnt.astype(np.int32) - 2) // 4, 0, OUTPUT_BUCKETS - 1).astype(np.uint8)
        chunks_stm.append(stm_f)
        chunks_nstm.append(nstm_f)
        chunks_bk.append(bk)
        chunks_sc.append(scores)
        chunks_res.append(stm_res)
        chunks_pc.append(pcnt)
        total += n
        print(f"  Loaded {fp}: {n:,} samples (total {total:,})", flush=True)
        if max_samples > 0 and total >= max_samples:
            break

    if total == 0:
        raise ValueError("No valid training samples loaded!")

    return (
        np.concatenate(chunks_stm, axis=0),
        np.concatenate(chunks_nstm, axis=0),
        np.concatenate(chunks_bk, axis=0),
        np.concatenate(chunks_sc, axis=0),
        np.concatenate(chunks_res, axis=0),
        np.concatenate(chunks_pc, axis=0),
    )


def train(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    files = expand_data_files(args.data)
    if not files:
        raise SystemExit(f"No .bin files matched: {args.data}")
    print(f"Found {len(files)} data file(s):")
    for fp in files:
        print(f"  - {fp} ({os.path.getsize(fp)/1024/1024:.1f} MB)")

    t_load = time.time()
    stm_f, nstm_f, bk, sc, res, pcnt = decode_dataset_numpy(files, args.max_samples)
    n_all = len(sc)
    print(f"Decoded {n_all:,} samples in {time.time() - t_load:.1f}s")

    if args.cal2:
        # Incipit-style cal2 WDL calibration: fit k minimizing BCE(sigmoid(score/k), result)
        step = max(1, n_all // 100000)
        sc_sub = sc[::step].astype(np.float64)
        res_sub = res[::step].astype(np.float64)
        best_k, best_l = float(EVAL_SCALE), 1e9
        for k in range(120, 721, 5):
            p = 1.0 / (1.0 + np.exp(-np.clip(sc_sub / k, -20.0, 20.0)))
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            l = -np.mean(res_sub * np.log(p) + (1.0 - res_sub) * np.log(1.0 - p))
            if l < best_l:
                best_l, best_k = l, float(k)
        mult = EVAL_SCALE / best_k
        sc = (sc * mult).astype(np.float32)
        print(f"cal2 calibration: fitted k={best_k:.1f} -> rescale x{mult:.4} (canonical scale={EVAL_SCALE:.0}, bce={best_l:.5})")

    # Deterministic shuffle & val split
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_all)
    val_len = min(20000, max(1000, n_all // 25))
    val_idx = perm[:val_len]
    tr_idx = perm[val_len:]
    print(f"Split -> train: {len(tr_idx):,} (x2 mirror aug = {len(tr_idx)*2:,}) | val: {val_len:,}")

    class KryvexV3(nn.Module):
        def __init__(self):
            super().__init__()
            # Extra row INPUT_SIZE is permanently zero padding_idx
            self.ft_w = nn.Parameter(torch.empty(INPUT_SIZE + 1, HIDDEN_SIZE))
            self.ft_b = nn.Parameter(torch.full((HIDDEN_SIZE,), 0.20))
            self.out_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, OUT_SIZE))
            self.out_b = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))
            nn.init.uniform_(self.ft_w[:-1], -0.14, 0.14)
            with torch.no_grad():
                self.ft_w[INPUT_SIZE].zero_()
            out_scale = math.sqrt(2.0 / OUT_SIZE)
            nn.init.uniform_(self.out_w, -out_scale, out_scale)

        def forward(self, stm_idx, nstm_idx, bucket):
            # stm_idx, nstm_idx: [B, 32] long
            hs = F.embedding_bag(
                stm_idx, self.ft_w, mode="sum", padding_idx=INPUT_SIZE
            ) + self.ft_b
            hn = F.embedding_bag(
                nstm_idx, self.ft_w, mode="sum", padding_idx=INPUT_SIZE
            ) + self.ft_b
            a = torch.clamp(hs, 0.0, 1.0)
            b = torch.clamp(hn, 0.0, 1.0)
            hid = torch.cat([a * a, b * b], dim=1)  # [B, 1024]
            ow = self.out_w[bucket]                 # [B, 1024]
            ob = self.out_b[bucket]                 # [B]
            return (hid * ow).sum(dim=1) + ob

    def export_model(m: KryvexV3, out_path: str):
        with torch.no_grad():
            ft_w = m.ft_w[:INPUT_SIZE].detach().cpu().numpy().ravel()
            ft_b = m.ft_b.detach().cpu().numpy().ravel()
            out_w = m.out_w.detach().cpu().numpy().ravel()
            out_b = m.out_b.detach().cpu().numpy().ravel()
        save_krvn_v3(out_path, ft_w, ft_b, out_w, out_b)

    model = KryvexV3().to(device)
    if args.init:
        fw, fb, ow, ob = load_krvn_v3(args.init)
        with torch.no_grad():
            model.ft_w[:INPUT_SIZE].copy_(torch.tensor(fw, dtype=torch.float32, device=device).view(INPUT_SIZE, HIDDEN_SIZE))
            model.ft_w[INPUT_SIZE].zero_()
            model.ft_b.copy_(torch.tensor(fb, dtype=torch.float32, device=device))
            model.out_w.copy_(torch.tensor(ow, dtype=torch.float32, device=device).view(OUTPUT_BUCKETS, OUT_SIZE))
            model.out_b.copy_(torch.tensor(ob, dtype=torch.float32, device=device))
        print(f"Warm-started from {args.init}")

    # EMA shadow copy of weights
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_model = KryvexV3().to(device)
    ema_decay = args.ema

    # Separate weight decay matching src/bin/train_nnue.rs (zero decay on biases!)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.ft_w], "weight_decay": args.wd_ft},
            {"params": [model.out_w], "weight_decay": args.wd_out},
            {"params": [model.ft_b, model.out_b], "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    def make_targets(scores_t, res_t, pcnt_t):
        eval_p = torch.sigmoid(scores_t * (1.0 / EVAL_SCALE))
        if args.lambda_mid == args.lambda_end:
            lam = args.lambda_mid
        else:
            # Smooth ramp: 0 at >=24 pieces (middlegame) -> 1 at <=6 pieces (endgame)
            eg_frac = torch.clamp((24.0 - pcnt_t.float()) / 18.0, 0.0, 1.0)
            lam = args.lambda_mid + (args.lambda_end - args.lambda_mid) * eg_frac
        return (1.0 - lam) * eval_p + lam * res_t

    @torch.no_grad()
    def eval_net(m: KryvexV3) -> Tuple[float, float, int]:
        m.eval()
        bs = 16384
        bce_sum = 0.0
        mse_sum = 0.0
        alive = torch.zeros(HIDDEN_SIZE, dtype=torch.bool, device=device)
        for i in range(0, len(val_idx), bs):
            sl = val_idx[i : i + bs]
            sf = torch.from_numpy(stm_f[sl]).long().to(device, non_blocking=True)
            nf = torch.from_numpy(nstm_f[sl]).long().to(device, non_blocking=True)
            bkt = torch.from_numpy(bk[sl]).long().to(device, non_blocking=True)
            sct = torch.from_numpy(sc[sl]).to(device, non_blocking=True)
            rst = torch.from_numpy(res[sl]).to(device, non_blocking=True)
            pct = torch.from_numpy(pcnt[sl]).to(device, non_blocking=True)

            # Check alive neurons
            hs = F.embedding_bag(sf, m.ft_w, mode="sum", padding_idx=INPUT_SIZE) + m.ft_b
            alive |= (hs > 0.0).any(dim=0)

            logits = m(sf, nf, bkt)
            tgt = make_targets(sct, rst, pct)
            bce_sum += F.binary_cross_entropy_with_logits(logits, tgt, reduction="sum").item()
            pred = torch.sigmoid(logits)
            mse_sum += ((pred - tgt) ** 2).sum().item()
        n = len(val_idx)
        return bce_sum / n, mse_sum / n, int(alive.sum().item())

    best_bce = float("inf")
    t0 = time.time()
    bs = args.batch
    steps_per_ep = (len(tr_idx) + bs - 1) // bs

    for ep in range(1, args.epochs + 1):
        ep_t = time.time()
        if ep == 1 and args.epochs > 1:
            lr = args.lr * 0.5
        else:
            prog = (ep - 2) / max(1, args.epochs - 2)
            lr = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        order = rng.permutation(tr_idx)
        tr_bce_sum = 0.0
        tr_mse_sum = 0.0
        tr_n = 0

        for s in range(0, len(order), bs):
            sl = order[s : s + bs]
            sf_np = stm_f[sl]
            nf_np = nstm_f[sl]
            # On-the-fly 2x horizontal mirror augmentation (xor 7 on non-padding features)
            if args.mirror:
                flip = rng.integers(0, 2, size=(len(sl), 1), dtype=np.uint16) * np.uint16(7)
                sf_np = np.where(sf_np < INPUT_SIZE, sf_np ^ flip, sf_np)
                nf_np = np.where(nf_np < INPUT_SIZE, nf_np ^ flip, nf_np)

            sf = torch.from_numpy(sf_np).long().to(device, non_blocking=True)
            nf = torch.from_numpy(nf_np).long().to(device, non_blocking=True)
            bkt = torch.from_numpy(bk[sl]).long().to(device, non_blocking=True)
            sct = torch.from_numpy(sc[sl]).to(device, non_blocking=True)
            rst = torch.from_numpy(res[sl]).to(device, non_blocking=True)
            pct = torch.from_numpy(pcnt[sl]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(sf, nf, bkt)
            tgt = make_targets(sct, rst, pct)
            loss = F.binary_cross_entropy_with_logits(logits, tgt)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                # Clamp weights to valid quantized domain & keep padding row zero
                model.ft_w[INPUT_SIZE].zero_()
                model.ft_w[:INPUT_SIZE].clamp_(-1.0, 1.0)
                model.ft_b.clamp_(-1.0, 1.5)
                model.out_w.clamp_(-1.98, 1.98)
                model.out_b.clamp_(-1.98, 1.98)

                if ema_decay > 0.0:
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(ema_decay).add_(v, alpha=1.0 - ema_decay)
                    ema_state["ft_w"][INPUT_SIZE].zero_()

                bn = len(sl)
                tr_bce_sum += loss.item() * bn
                tr_mse_sum += ((torch.sigmoid(logits) - tgt) ** 2).sum().item()
                tr_n += bn

        val_bce, val_mse, alive = eval_net(model)
        tag = ""
        if val_bce < best_bce:
            best_bce = val_bce
            export_model(model, args.out)
            tag = " *saved*"

        ema_str = ""
        if ema_decay > 0.0 and ep >= max(2, args.epochs // 4):
            ema_model.load_state_dict(ema_state)
            e_bce, e_mse, e_alive = eval_net(ema_model)
            ema_str = f" | ema={e_bce:.5}"
            if e_bce < best_bce:
                best_bce = e_bce
                export_model(ema_model, args.out)
                tag = " *saved EMA*"

        print(
            f"Ep {ep:2d}/{args.epochs} | lr={lr:.5f} | "
            f"bce={tr_bce_sum/tr_n:.5f}/{val_bce:.5f}{ema_str} | "
            f"mse={tr_mse_sum/tr_n:.5f}/{val_mse:.5f} | "
            f"alive={alive}/{HIDDEN_SIZE} | {time.time() - ep_t:.1f}s{tag}",
            flush=True,
        )

    print(f"DONE in {time.time() - t0:.1f}s | Best val BCE: {best_bce:.6f} -> {args.out}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Kryvex KRVN v3 GPU Trainer (PyTorch CUDA)")
    ap.add_argument("--data", nargs="+", required=True, help=".bin file(s) or glob patterns")
    ap.add_argument("--out", default="kryvex_gpu.nnue", help="Output KRVN v3 .nnue path")
    ap.add_argument("--init", default="", help="Optional KRVN v3 .nnue for warm-start")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.0025)
    ap.add_argument("--wd-ft", type=float, default=0.50)
    ap.add_argument("--wd-out", type=float, default=0.10)
    ap.add_argument("--lambda-mid", type=float, default=0.00, help="WDL blend at >=24 pieces")
    ap.add_argument("--lambda-end", type=float, default=0.12, help="WDL blend at <=6 pieces")
    ap.add_argument("--ema", type=float, default=0.995, help="EMA decay (0 disables)")
    ap.add_argument("--mirror", action="store_true", default=True, help="Enable horizontal mirror aug")
    ap.add_argument("--no-mirror", action="store_false", dest="mirror")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional sample cap (0=all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cal2", action="store_true", help="Incipit-style cal2 WDL scale calibration (400*logit(E))")
    ap.add_argument("--cpu", action="store_true", help="Force CPU mode")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
