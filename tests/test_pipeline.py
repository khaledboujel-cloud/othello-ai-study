"""End-to-end regression test for the deliverable.

Guards the two things that actually broke during development:

  1. a fresh pipeline run must produce weight files that load back into the
     engine (the feature layout changed once and saved weights silently stopped
     matching the engine -- `set_eval_weights` raised AssertionError);
  2. the learned evaluation must not lose to the classic baseline, so a
     regression in training (e.g. dropping the prior) fails CI instead of
     shipping;
  3. data generation must not depend on the worker count, so every published
     number stays reproducible on any machine (`--workers` is scheduling only).

Run:  python tests/test_pipeline.py        (~15 s, CPU only)
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build as buildmod  # noqa: E402
from othello import arena, train  # noqa: E402
from othello.engine import Engine, make_cfg  # noqa: E402

GAMES = 700
MATCH_GAMES = 200


def main() -> int:
    fails = 0

    def check(ok: bool, label: str, detail: str = ""):
        nonlocal fails
        fails += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")

    lib = buildmod.build(force=False)
    e = Engine(lib)
    tmp = Path(tempfile.mkdtemp(prefix="othello_test_"))

    print("== fresh self-play data ==")
    data = tmp / "eval.txt"
    cfg = {"depth": 4, "eval_mode": 0, "ord_mode": 0, "solve_empties": 8}
    rows = arena.gen_eval_data(data, GAMES, cfg, seed=1, random_plies=4,
                               noise=30, workers=1, tmpdir=tmp)
    check(rows > GAMES * 20, "generated positions", f"{rows:,} rows from {GAMES} games")

    print("== data generation is independent of the worker count ==")
    # Sharding is fixed, so --workers may only change scheduling.  If this
    # breaks, every published number becomes machine-dependent again.
    digests = {}
    for w in (1, 4):
        p = tmp / f"det_{w}.txt"
        n = arena.gen_eval_data(p, 24, cfg, seed=1, random_plies=4, noise=30,
                                workers=w, tmpdir=tmp)
        digests[w] = (n, hashlib.sha256(p.read_bytes()).hexdigest())
    check(digests[1] == digests[4],
          "1 vs 4 workers generate identical rows and content",
          f"{digests[1][0]:,} rows, sha {digests[1][1][:12]}")

    print("== training + weight round-trip ==")
    W, stats = train.train_eval(data, e)
    check(W.shape == (e.ev_buckets, e.ev_dim), "eval weight shape", str(W.shape))
    train.save_weights(tmp / "ev.json", ev=W)
    back = train.load_weights(tmp / "ev.json")
    try:
        e.set_eval_weights(back["eval"])
        loaded = True
        err = ""
    except Exception as exc:  # noqa: BLE001 - the assertion is the contract
        loaded = False
        err = f"{type(exc).__name__}: {exc}"
    check(loaded, "saved eval weights load into the engine", err)

    e.set_ord_weights(np.ones((e.or_buckets, e.or_dim)))
    orw = e.get_ord_weights(1)
    train.save_weights(tmp / "or.json", order=orw)
    back_or = train.load_weights(tmp / "or.json")
    try:
        e.set_ord_weights(back_or["order"])
        ok_or = True
        err = ""
    except Exception as exc:  # noqa: BLE001
        ok_or = False
        err = f"{type(exc).__name__}: {exc}"
    check(ok_or, "saved ordering weights load into the engine", err)

    print("== learned evaluation vs the classic baseline ==")
    e.set_eval_weights(back["eval"])
    # workers=2 exercises the spawn path: each worker builds its own Engine, so
    # the weights must be shipped with the task (a bug that only appears when
    # the match runs in worker processes).
    r = arena.play_match(make_cfg(depth=4, eval_mode=0, ord_mode=0, solve_empties=8),
                         make_cfg(depth=4, eval_mode=1, ord_mode=0, solve_empties=8),
                         MATCH_GAMES, seed=321, random_plies=4, workers=2,
                         w=dict(ev_learned=back["eval"]))
    lo, hi = arena.score_ci(r["wins"], r["losses"], r["draws"])
    check(r["score_rate"] >= 0.5, "learned eval does not lose to the baseline",
          f"{r['score_rate']:.1%} [{lo:.0%},{hi:.0%}]  "
          f"{r['wins']}W {r['losses']}L {r['draws']}D over {r['games']} games")

    print()
    print("PIPELINE TEST " + ("PASSED" if fails == 0 else f"FAILED ({fails} checks)"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
