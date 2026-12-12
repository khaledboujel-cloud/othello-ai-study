"""Structural + semantic verification of the C engine against the Python mirror.

Checks
  1. perft 1..8 (C) matches the published Othello table
  2. perft 1..6 (Python) matches the same table
  3. legal move sets agree on thousands of randomly reached positions
  4. feature vectors agree (eval + move ordering features)
  5. alpha-beta values agree with an independent negamax

Run:  python tests/verify.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from othello import pyref  # noqa: E402
from othello.engine import Engine, START_BLACK, START_WHITE, make_cfg  # noqa: E402

PERFT = [0, 4, 12, 56, 244, 1396, 8200, 55092, 390216]


def random_positions(n: int, seed: int = 7):
    """Walk random games, yielding (P, O) positions of every colour/side."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        P, O = START_BLACK, START_WHITE
        for _ in range(rng.randint(4, 45)):
            mv = pyref.legal_moves(P, O)
            if not mv:
                if not pyref.legal_moves(O, P):
                    break
                P, O = O, P
                continue
            out.append((P, O))
            P, O = pyref.apply(P, O, rng.choice(mv))
            if len(out) >= n:
                break
    return out


def main() -> int:
    e = Engine()
    fail = 0

    print("== 1/5 perft (C) ==")
    for d in range(1, 9):
        n = e.perft(START_BLACK, START_WHITE, d)
        ok = n == PERFT[d]
        fail += 0 if ok else 1
        print(f"  depth {d}: {n:>8}  expected {PERFT[d]:>8}  {'OK' if ok else 'FAIL'}")

    print("== 2/5 perft (Python reference) ==")
    for d in range(1, 7):
        n = pyref.perft(START_BLACK, START_WHITE, d)
        ok = n == PERFT[d]
        fail += 0 if ok else 1
        print(f"  depth {d}: {n:>8}  expected {PERFT[d]:>8}  {'OK' if ok else 'FAIL'}")

    print("== 3/5 legal moves on random positions ==")
    pos = random_positions(1500)
    bad = 0
    for P, O in pos:
        a = sorted(e.legal_moves(P, O))
        b = pyref.legal_moves(P, O)
        if a != b:
            bad += 1
    fail += 0 if bad == 0 else 1
    print(f"  {len(pos)} positions, {bad} mismatches  {'OK' if bad == 0 else 'FAIL'}")

    print("== 4/5 feature vectors ==")
    worst_e = worst_o = 0.0
    for P, O in pos[:300]:
        fc = e.pos_features(P, O)
        fp = pyref.pos_features(P, O)
        worst_e = max(worst_e, max(abs(x - y) for x, y in zip(fc, fp)))
        for sq in e.legal_moves(P, O):
            mc = e.move_features(P, O, sq)
            mp = pyref.move_features(P, O, sq)
            worst_o = max(worst_o, max(abs(x - y) for x, y in zip(mc, mp)))
    ok = worst_e < 1e-9 and worst_o < 1e-9
    fail += 0 if ok else 1
    print(f"  max |C-python| eval features {worst_e:.3g}, ordering features {worst_o:.3g}"
          f"  {'OK' if ok else 'FAIL'}")

    print("== 5/5 alpha-beta value vs independent negamax ==")
    cfg = make_cfg(depth=4, eval_mode=0, ord_mode=0, use_tt=0, use_pvs=0,
                   solve_empties=0)
    bad = 0
    checked = 0
    for P, O in pos[:12]:
        depth = 4 if (60 - bin(P | O).count("1")) >= 12 else 3
        cfg.depth = depth
        r = e.search_fixed(P, O, cfg)
        ref = max(pyref.search_root(P, O, depth, eval_mode=0).values())
        checked += 1
        if r["score"] != ref:
            bad += 1
            print(f"    mismatch: C={r['score']} py={ref} depth={depth}")
    fail += 0 if bad == 0 else 1
    print(f"  {checked} positions, {bad} mismatches  {'OK' if bad == 0 else 'FAIL'}")

    print()
    print("VERIFICATION " + ("PASSED" if fail == 0 else f"FAILED ({fail} checks)"))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
