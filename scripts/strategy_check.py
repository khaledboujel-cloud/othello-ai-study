#!/usr/bin/env python3
"""Show whether the learned strategy works, with evidence and an exit code.

    python scripts/strategy_check.py                 # stored results + live checks
    python scripts/strategy_check.py --no-live       # only results/results.json (~0 s)
    python scripts/strategy_check.py --games 0       # skip the fresh match

The scorecard is written to results/strategy_check.md, results/strategy_check.json
and results/dashboard.html. Exit code 0 means every criterion passed, 1 means at
least one failed -- so CI can gate on it.

The live checks matter: they re-measure the ordering on positions that were never
used for training or for the published benchmark, and they replay the strength
claim on a fresh match seed. A result that only exists on the published
benchmark positions fails here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from othello import arena, strategy  # noqa: E402
from othello.engine import Engine, make_cfg  # noqa: E402

RES = ROOT / "results"


def load_results(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path} -- run scripts/run_pipeline.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def live_evidence(results: dict, positions: int, seed: int, depth: int,
                  games: int, match_depth: int = 4) -> dict | None:
    """Re-measure node counts on unseen positions and strength on a fresh seed."""
    import build as buildmod
    import run_pipeline as rp

    lib = buildmod.build(force=False)
    e = Engine(lib)
    ev_w = np.array(results["eval_weights"], dtype=float)
    or_w = np.array(results["ordering_weights"], dtype=float)
    ev_hand = np.array(results["hand_eval_weights"], dtype=float)
    or_hand = np.array(results["hand_order_weights"], dtype=float)
    e.set_eval_weights(ev_w)
    e.set_eval_weights(ev_hand, alt=True)
    e.set_ord_weights(or_w)
    e.set_ord_weights(or_hand, alt=True)

    bench = rp.select_bench_positions(e, positions, seed=seed)
    if not bench:
        return None
    nodes = {}
    for name, mode in (("classic", 0), ("hand", 2), ("learned", 1)):
        r = arena.bench_nodes(bench, depth, eval_mode=0, ord_mode=mode, e=e)
        nodes[name] = r["nodes"]

    out = dict(seed=seed, positions=len(bench), depth=depth, nodes=nodes)
    if games > 0:
        w = dict(ev_learned=ev_w, ev_hand=ev_hand, or_learned=or_w, or_hand=or_hand)
        match = arena.play_match(
            make_cfg(depth=match_depth, eval_mode=0, ord_mode=0, solve_empties=10),
            make_cfg(depth=match_depth, eval_mode=1, ord_mode=0, solve_empties=10),
            games, seed=seed + 7, random_plies=4, workers=0, w=w)
        lo, hi = arena.score_ci(match["wins"], match["losses"], match["draws"])
        out["match"] = dict(games=match["games"], wins=match["wins"],
                            losses=match["losses"], draws=match["draws"],
                            score_rate=match["score_rate"], ci=[lo, hi],
                            depth=match_depth)
    return out


def print_card(card: dict):
    print("")
    print(f"  {card['verdict']}   ({card['passed']}/{card['total']} criteria)")
    print("  " + "-" * 74)
    for c in card["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['title']}")
        print(f"         {c['value']:>18s}  (needs {c['threshold']})")
        print(f"         {c['detail']}")
    print("  " + "-" * 74)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RES / "results.json")
    ap.add_argument("--out", type=Path, default=RES)
    ap.add_argument("--no-live", action="store_true",
                    help="skip the fresh-position and fresh-match checks")
    ap.add_argument("--positions", type=int, default=40)
    ap.add_argument("--seed", type=int, default=4242,
                    help="fresh position/match seed (never used by the pipeline)")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--games", type=int, default=160,
                    help="fresh games for the strength check (0 = skip)")
    ap.add_argument("--match-depth", type=int, default=4,
                    help="depth of the fresh strength match (4 keeps the check fast)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    results = load_results(args.results)
    live = None
    if not args.no_live:
        t = time.time()
        live = live_evidence(results, args.positions, args.seed, args.depth,
                             args.games, args.match_depth)
        if not args.quiet:
            print(f"live evidence in {time.time() - t:.1f}s", flush=True)

    card = strategy.evaluate(results, live)
    md, page = strategy.write_outputs(args.out, card)
    if not args.quiet:
        print_card(card)
        print(f"  markdown: {md}")
        print(f"  dashboard: {page}")
    print(("STRATEGY WORKS" if card["tone"] == "ok" else "STRATEGY FAILED")
          + f" - {card['passed']}/{card['total']} criteria", flush=True)
    return 0 if card["tone"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
