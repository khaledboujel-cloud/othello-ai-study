"""The strategy scorecard must say what the evidence says.

Two things are guarded here:

  1. the criteria logic itself -- a passing run passes, a broken claim fails,
     and a failure that only exists out of sample is reported as such;
  2. the shipped results still satisfy the published claims, so a change to the
     pipeline that quietly costs strength or ordering efficiency fails CI.

Run:  python tests/test_strategy.py     (<1 s, no engine needed)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from othello import strategy  # noqa: E402


def base_results() -> dict:
    """A minimal results.json that satisfies every criterion."""
    return {
        "meta": {"games": 4000, "ord_positions": 8000, "match_games": 400,
                 "match_depth": 6},
        "matches": {
            "base_vs_eval": dict(wins=237, losses=156, draws=7, score_rate=0.60,
                                 ci=[0.57, 0.63], se=0.016, avg_diff=9.7),
            "base_vs_ord": dict(wins=184, losses=209, draws=7, score_rate=0.47,
                                ci=[0.43, 0.50], se=0.018, avg_diff=-2.6),
        },
        "efficiency": {
            "depth8_classic": {"nodes": 9_000_000},
            "depth8_hand": {"nodes": 2_800_000},
            "depth8_learned": {"nodes": 2_795_000},
        },
    }


def live_ok() -> dict:
    return dict(seed=1, positions=40, depth=8,
                nodes={"classic": 7_700_000, "hand": 2_550_000,
                       "learned": 2_565_000},
                match=dict(games=160, wins=98, losses=60, draws=2,
                           score_rate=0.62, ci=[0.54, 0.70], depth=4))


def main() -> int:
    fails = 0

    def check(ok: bool, label: str, detail: str = ""):
        nonlocal fails
        fails += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")

    good = base_results()
    card = strategy.evaluate(good, live_ok())
    check(card["verdict"] == "STRATEGY WORKS" and card["passed"] == card["total"],
          "a passing run is reported as working",
          f"{card['passed']}/{card['total']}")

    weak = copy.deepcopy(good)
    weak["matches"]["base_vs_eval"].update(score_rate=0.48, ci=[0.44, 0.52])
    card = strategy.evaluate(weak)
    check(card["verdict"] == "STRATEGY DOES NOT HOLD",
          "a failed strength claim is reported as failing", card["verdict"])
    check(not next(c for c in card["checks"] if c["key"] == "strength")["passed"],
          "the strength criterion is the one that failed")

    slow = copy.deepcopy(good)
    slow["efficiency"]["depth8_learned"]["nodes"] = 3_500_000
    card = strategy.evaluate(slow)
    check(card["verdict"] == "STRATEGY DOES NOT HOLD"
          and not next(c for c in card["checks"] if c["key"] == "parity")["passed"],
          "an ordering regression fails parity, not just efficiency")

    live_bad = live_ok()
    live_bad["nodes"]["learned"] = 3_100_000     # only fails out of sample
    card = strategy.evaluate(good, live_bad)
    check(card["verdict"] == "DOES NOT HOLD OUT OF SAMPLE",
          "an out-of-sample failure is named as such", card["verdict"])

    shipped = ROOT / "results" / "results.json"
    if shipped.exists():
        card = strategy.evaluate(json.loads(shipped.read_text(encoding="utf-8")))
        check(card["verdict"] == "STRATEGY WORKS",
              "the shipped results still satisfy the published claims",
              f"{card['passed']}/{card['total']}")

    print()
    print("STRATEGY TEST " + ("PASSED" if fails == 0 else f"FAILED ({fails} checks)"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
