#!/usr/bin/env python3
"""
Comprehensive correctness verification suite for the exact xSetSeed(s) reversal solver
(Minecraft@Home Bounty Problem 2: x = s ^ kSilver, lo = splitMix64(x), hi = splitMix64(x + kGolden)).

Usage: python3 verify_xsetseed.py ./xsetseed_solve [--quick]
"""
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter

MASK64 = (1 << 64) - 1
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
I1 = 0x96DE1B173F119089
I2 = 0x319642B2D24D8EC3
K_SILVER = 0x6A09E667F3BCC909
K_GOLDEN = 0x9E3779B97F4A7C15
L23 = (1 << 23) - 1
L16 = 0xFFFF
L50 = (1 << 50) - 1
REFLECT = (1 - (1 << 14) + (1 << 27) - I2) & MASK64


def splitmix64(x: int) -> int:
    x = ((x ^ (x >> 30)) * M1) & MASK64
    x = ((x ^ (x >> 27)) * M2) & MASK64
    return (x ^ (x >> 31)) & MASK64


def xsetseed(s: int):
    x = (s ^ K_SILVER) & MASK64
    return splitmix64(x), splitmix64((x + K_GOLDEN) & MASK64)


def eval_mat(cols, lo: int, hi: int) -> int:
    acc = 0
    for b in range(64):
        if (lo >> b) & 1:
            acc ^= cols[63 - b]
        if (hi >> b) & 1:
            acc ^= cols[127 - b]
    return acc


def rand_u64() -> int:
    return int.from_bytes(os.urandom(8), "little")


def rand_cols():
    return [rand_u64() for _ in range(128)]


def seed_features(s: int):
    x = (s ^ K_SILVER) & MASK64
    a = (x ^ (x >> 30)) & MASK64
    b = (a * M1) & MASK64
    c = (b ^ (b >> 27)) & L23
    f = (((M2 * c) & MASK64) >> 23) * I2 & MASK64
    t = (f + ((b >> 37) << 14)) & MASK64
    rev8 = lambda v: int(f"{v & 255:08b}"[::-1], 2)
    neg = rev8((REFLECT - t) & 255) < rev8(t & 255)
    B = (b >> 23) & 255
    xv = min(B, 255 - B)
    ell = max(1, xv.bit_length())
    band = f & 1
    A = a & L50
    Q = (A >> 34) & L16
    P = ((A >> 4) ^ Q) & L16
    P0 = P + ((K_GOLDEN >> 4) & L16)
    Q0 = Q + ((K_GOLDEN >> 34) & L16)
    fp = 2 if P0 == L16 else (P0 >> 16)
    fq = 2 if Q0 == L16 else (Q0 >> 16)
    # Determine o-slice
    al = (A >> 20) & 1023
    gy = (K_GOLDEN >> 20) & 1023
    gh = (K_GOLDEN >> 50) & 1023
    h10 = (a >> 50) & 1023
    p = (P0 + (((A & 15) + (K_GOLDEN & 15)) >> 4)) >> 16 if fp == 2 else fp
    q = (Q0 + ((((A >> 30) & 15) + ((K_GOLDEN >> 30) & 15)) >> 4)) >> 16 if fq == 2 else fq
    # Actually compute exact o from (y, z) carries:
    y = (al ^ h10) + gy + (1 if ((x + K_GOLDEN) & ((1 << 20) - 1)) < (x & ((1 << 20) - 1)) else 0)
    z = h10 + gh + (1 if ((x + K_GOLDEN) & ((1 << 50) - 1)) < (x & ((1 << 50) - 1)) else 0)
    o = ((y >> 10) << 1) | (z >> 10)
    return dict(neg=neg, band=band, ell=ell, B=B, fp=fp, fq=fq, o=o)


def make_two_solution_cols(s1: int, s2: int):
    lo1, hi1 = xsetseed(s1)
    lo2, hi2 = xsetseed(s2)
    dlo, dhi = lo1 ^ lo2, hi1 ^ hi2
    piv = -1
    for b in range(64):
        if (dlo >> b) & 1:
            piv = 63 - b
            break
    if piv < 0:
        for b in range(64):
            if (dhi >> b) & 1:
                piv = 127 - b
                break
    assert piv >= 0
    cols = rand_cols()
    diff = eval_mat(cols, dlo, dhi)
    cols[piv] ^= diff
    y1 = eval_mat(cols, lo1, hi1)
    assert y1 == eval_mat(cols, lo2, hi2)
    return cols, y1


def write_instance(path: str, target: int, cols, decimal: bool = False):
    with open(path, "w") as f:
        if decimal:
            f.write(f"# decimal format test\n{target}\n")
            for c in cols:
                f.write(f"{c},\n")
        else:
            f.write(f"0x{target:016x}\n")
            for c in cols:
                f.write(f"0x{c:016x}\n")


def run_locate(binary: str, seeds):
    inp = "".join(f"0x{s:016x}\n" for s in seeds)
    t0 = time.perf_counter()
    p = subprocess.run([binary, "--locate"], input=inp, text=True, capture_output=True, check=True, timeout=60)
    dt = time.perf_counter() - t0
    out = [int(line.strip()) for line in p.stdout.splitlines() if line.strip()]
    if len(out) != len(seeds):
        raise RuntimeError(f"--locate returned {len(out)} lines for {len(seeds)} inputs")
    return out, dt


def run_solve(binary: str, cols, target: int, chunk_id: int, decimal: bool = False, timeout: float = 300.0):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        path = tf.name
    try:
        write_instance(path, target, cols, decimal=decimal)
        t0 = time.perf_counter()
        p = subprocess.run([binary, "--solve", path, str(chunk_id)], text=True, capture_output=True, check=True, timeout=timeout)
        dt = time.perf_counter() - t0
    finally:
        if os.path.exists(path):
            os.unlink(path)
    sols = []
    for line in p.stdout.splitlines():
        tok = line.strip()
        if not tok:
            continue
        s = int(tok, 0) & MASK64
        lo, hi = xsetseed(s)
        if eval_mat(cols, lo, hi) != target:
            raise RuntimeError(f"SPURIOUS SOLUTION 0x{s:016x} returned for chunk {chunk_id}!")
        sols.append(s)
    sols = sorted(set(sols))
    if sols:
        owners, _ = run_locate(binary, sols)
        for s, owner in zip(sols, owners):
            if owner != chunk_id:
                raise RuntimeError(f"CROSS-CHUNK SOLUTION 0x{s:016x}: --locate says chunk {owner}, not {chunk_id}!")
    return sols, dt


def find_corner_seed(pred, label, max_tries=2_000_000):
    rng = random.Random(hash(label) & 0xFFFFFFFF)
    for _ in range(max_tries):
        s = rng.getrandbits(64)
        if pred(seed_features(s)):
            return s
    raise RuntimeError(f"Failed to sample corner seed for {label}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 verify_xsetseed.py ./xsetseed_solve [--quick]")
        sys.exit(1)
    binary = sys.argv[1]
    quick = "--quick" in sys.argv[2:]

    # 1. --info
    p = subprocess.run([binary, "--info"], text=True, capture_output=True, check=True, timeout=10)
    W = int(p.stdout.strip().split("=")[1])
    assert W == (1 << 22), f"Expected NUM_CHUNKS=4194304, got {W}"
    print(f"[INFO] {binary}: NUM_CHUNKS = {W} (avg chunk size = 2^{64 - math.log2(W):.2f})")

    # 2. --locate uniformity & collision moment
    N_LOC = 50000 if quick else 200000
    xs = [rand_u64() for _ in range(N_LOC)]
    chunks, dt_loc = run_locate(binary, xs)
    assert all(0 <= c < W for c in chunks)
    counts = Counter(chunks)
    coll = sum(v * (v - 1) // 2 for v in counts.values())
    exp_coll = (N_LOC * (N_LOC - 1) / 2.0) / W
    ratio = coll / exp_coll
    bins = [0] * 64
    for c in chunks:
        bins[min(63, (c * 64) // W)] += 1
    chi2 = sum((b - N_LOC / 64.0) ** 2 / (N_LOC / 64.0) for b in bins)
    print(f"[PASS] --locate ({N_LOC} seeds in {dt_loc:.2f}s): coll_ratio={ratio:.4f} (exp ~1.00), chi2_64={chi2:.1f}")
    assert ratio <= 1.15 and chi2 <= 130.0

    # Find same-chunk colliding pair for 2-solution test
    pair = None
    seen = {}
    for s, c in zip(xs, chunks):
        if c in seen and seen[c] != s:
            pair = (seen[c], s, c)
            break
        seen[c] = s
    assert pair is not None

    # 3. Edge & boundary seeds (including exact kSilver / kGolden boundary cases!)
    planted = [
        ("s=0", 0),
        ("s=2^64-1", MASK64),
        ("x=0 (s=kSilver)", K_SILVER),
        ("x+G=0", (K_SILVER ^ ((-K_GOLDEN) & MASK64)) & MASK64),
        ("x=2^64-1", (K_SILVER ^ MASK64) & MASK64),
        ("random_decimal_fmt", rand_u64()),
    ]
    if not quick:
        # Targeted rare GPU corner cases!
        planted.extend([
            ("fp==2 (P0==0xFFFF)", find_corner_seed(lambda f: f["fp"] == 2, "fp2")),
            ("fq==2 (Q0==0xFFFF)", find_corner_seed(lambda f: f["fq"] == 2, "fq2")),
            ("neg=0,band=0,ell=1", find_corner_seed(lambda f: not f["neg"] and f["band"] == 0 and f["ell"] == 1, "e1")),
            ("neg=1,band=1,ell=2", find_corner_seed(lambda f: f["neg"] and f["band"] == 1 and f["ell"] == 2, "e2")),
            ("ell=5,o=0", find_corner_seed(lambda f: f["ell"] == 5 and f["o"] == 0, "e5o0")),
            ("ell=6,o=1", find_corner_seed(lambda f: f["ell"] == 6 and f["o"] == 1, "e6o1")),
            ("ell=7,o=2,neg=1", find_corner_seed(lambda f: f["ell"] == 7 and f["o"] == 2 and f["neg"], "e7o2")),
            ("ell=7,o=3,neg=0", find_corner_seed(lambda f: f["ell"] == 7 and f["o"] == 3 and not f["neg"], "e7o3")),
        ])

    p_chunks, _ = run_locate(binary, [s for _, s in planted])
    for idx, ((label, s), cid) in enumerate(zip(planted, p_chunks)):
        cols = rand_cols()
        lo, hi = xsetseed(s)
        target = eval_mat(cols, lo, hi)
        dec = (label == "random_decimal_fmt")
        sols, dt = run_solve(binary, cols, target, cid, decimal=dec)
        if s not in sols:
            raise RuntimeError(f"MISSED PLANTED SEED [{label}] s=0x{s:016x} in chunk {cid}! got {[hex(v) for v in sols]}")
        print(f"[PASS] Planted #{idx:2d} [{label:20s}] (s=0x{s:016x}, cid={cid:7d}): recovered in {dt:.3f}s")

    # 4. Full-rank 2-solution test in the SAME chunk
    s1, s2, cid = pair
    cols2, tgt2 = make_two_solution_cols(s1, s2)
    sols2, dt2 = run_solve(binary, cols2, tgt2, cid)
    if s1 not in sols2 or s2 not in sols2:
        raise RuntimeError(f"2-solution test FAILED! Expected 0x{s1:016x} & 0x{s2:016x}, got {[hex(v) for v in sols2]}")
    print(f"[PASS] Full-rank 2-solution test (cid={cid}): recovered BOTH solutions in {dt2:.3f}s")

    # 5. Zero-solution test (random full-rank instance on a fixed chunk has ~2^-22 prob of sol)
    cols0 = rand_cols()
    tgt0 = rand_u64()
    sols0, dt0 = run_solve(binary, cols0, tgt0, 12345)
    print(f"[PASS] Random full-rank zero-sol test (cid=12345): returned {len(sols0)} valid sol(s) in {dt0:.3f}s")

    # 6. Rank-deficient (rank 56 -> direct path)
    s_rd = rand_u64()
    cid_rd = run_locate(binary, [s_rd])[0][0]
    cols_rd = [c & ((1 << 56) - 1) for c in rand_cols()]
    lo_rd, hi_rd = xsetseed(s_rd)
    tgt_rd = eval_mat(cols_rd, lo_rd, hi_rd)
    sols_rd, dt_rd = run_solve(binary, cols_rd, tgt_rd, cid_rd)
    if s_rd not in sols_rd:
        raise RuntimeError(f"Rank-deficient test MISSED planted seed 0x{s_rd:016x} in chunk {cid_rd}!")
    print(f"[PASS] Rank-deficient (rank 56) test (cid={cid_rd}): recovered {len(sols_rd)} valid sol(s) in {dt_rd:.3f}s")

    # 7. Inconsistent system (0 == 1)
    cols_inc = [0] * 128
    sols_inc, dt_inc = run_solve(binary, cols_inc, 1, 0)
    assert len(sols_inc) == 0
    print(f"[PASS] Inconsistent system (0 == 1) returned 0 solutions in {dt_inc:.3f}s")

    print("\n=== ALL VERIFICATION TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
