#!/usr/bin/env python3
"""Search for a better evaluation, and only believe a gain if it beats noise.

Two stages, because match scores are noisy:

  1. SCREEN  -- every candidate plays a short match at depth 4 on a seed the
     pipeline never uses.  Cheap, and used only to discard losers.
  2. FULL    -- the best candidates and the current model replay a longer match
     at the published depth 6 on a *different* fresh seed.

A candidate is reported as an improvement only when its score exceeds the
baseline by more than 2 combined standard errors at stage 2; anything else is
labelled "within noise", however tempting the raw number looks.

    python scripts/tune.py                 # screen + full on results/eval_weights
    python scripts/tune.py --screen-games 400 --full-games 600
    python scripts/tune.py --no-full       # screening only

Writes results/tuning.md and results/tuning.json. Exit code 0 always: this is an
experiment, not a gate (pose the question to scripts/strategy_check.py).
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

from othello import arena, train  # noqa: E402
from othello.engine import Engine, make_cfg  # noqa: E402

DATA = ROOT / "data" / "eval_positions.txt"
RES = ROOT / "results"
SCREEN_SEED = 7777          # never used by the pipeline or strategy_check
FULL_SEED = 8888


def candidates() -> list[dict]:
    prior = np.asarray(train.EVAL_PRIOR, dtype=float)
    return [
        dict(name="current", kwargs={}),
        dict(name="prior x0.5", kwargs=dict(prior=prior * 0.5)),
        dict(name="prior x2", kwargs=dict(prior=prior * 2.0)),
        dict(name="prior x4", kwargs=dict(prior=prior * 4.0)),
        dict(name="prior x8", kwargs=dict(prior=prior * 8.0)),
        dict(name="win target", kwargs=dict(target="win")),
        dict(name="drop first 8 empties", kwargs=dict(min_empties=8)),
        dict(name="prior x4 + win", kwargs=dict(prior=prior * 4.0, target="win")),
    ]


def fit(e: Engine, kwargs: dict) -> np.ndarray:
    w, _ = train.train_eval(DATA, e, verbose=False, **kwargs)
    return w


def play(e: Engine, w: np.ndarray, games: int, depth: int, seed: int) -> dict:
    cfg_a = make_cfg(depth=depth, eval_mode=0, ord_mode=0, solve_empties=10)
    cfg_b = make_cfg(depth=depth, eval_mode=1, ord_mode=0, solve_empties=10)
    r = arena.play_match(cfg_a, cfg_b, games, seed=seed, random_plies=4,
                         workers=0, w=dict(ev_learned=w))
    lo, hi = arena.score_ci(r["wins"], r["losses"], r["draws"])
    p = r["score_rate"]
    var = (r["wins"] * (1 - p) ** 2 + r["losses"] * (0.5 - p) ** 2
           + r["draws"] * p ** 2) / max(r["games"], 1)
    return dict(games=r["games"], wins=r["wins"], losses=r["losses"],
                draws=r["draws"], score=p, ci=[lo, hi],
                se=(var / max(r["games"], 1)) ** 0.5, avg_diff=r["avg_diff"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-games", type=int, default=600)
    ap.add_argument("--screen-depth", type=int, default=4)
    ap.add_argument("--full-games", type=int, default=600)
    ap.add_argument("--full-depth", type=int, default=6)
    ap.add_argument("--top", type=int, default=2, help="candidates promoted to stage 2")
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--out", type=Path, default=RES,
                    help="directory for tuning.md/tuning.json")
    args = ap.parse_args()

    if not DATA.exists():
        raise SystemExit(f"missing {DATA} -- run scripts/run_pipeline.py first")

    import build as buildmod
    e = Engine(buildmod.build(force=False))

    print(f"data: {DATA.name} ({DATA.stat().st_size / 1e6:.1f} MB)")
    print("stage 1: screening at depth %d, %d games, seed %d"
          % (args.screen_depth, args.screen_games, SCREEN_SEED), flush=True)

    rows = []
    t_start = time.time()
    for i, cand in enumerate(candidates(), 1):
        t = time.time()
        w = fit(e, cand["kwargs"])
        r = play(e, w, args.screen_games, args.screen_depth, SCREEN_SEED)
        # keep only JSON-safe fields: the kwargs may hold numpy arrays
        rows.append(dict(name=cand["name"], screen=r,
                         screen_seconds=round(time.time() - t, 1), weights=None))
        print(f"  {i}/{len(candidates())} {cand['name']:24s} "
              f"{r['score']:6.1%} +-{r['se']:.1%}  "
              f"[{r['ci'][0]:.0%},{r['ci'][1]:.0%}]  ({time.time() - t:.0f}s)",
              flush=True)
        rows[-1]["weights"] = w

    baseline = next(r for r in rows if r["name"] == "current")
    rows.sort(key=lambda r: r["screen"]["score"], reverse=True)

    promoted = []
    if not args.no_full:
        print(f"\nstage 2: top {args.top} at depth {args.full_depth}, "
              f"{args.full_games} games, seed {FULL_SEED}", flush=True)
        picks = [r for r in rows[:args.top]]
        if baseline not in picks:
            picks.append(baseline)
        for r in picks:
            t = time.time()
            full = play(e, r["weights"], args.full_games, args.full_depth, FULL_SEED)
            base_full = None
            r["full"] = full
            if r is not baseline:
                if baseline.get("full") is None:
                    baseline["full"] = play(e, baseline["weights"],
                                            args.full_games, args.full_depth, FULL_SEED)
                base_full = baseline["full"]
                diff = full["score"] - base_full["score"]
                comb = (full["se"] ** 2 + base_full["se"] ** 2) ** 0.5
                r["delta"] = diff
                r["delta_se"] = comb
                r["significant"] = diff > 2 * comb
                verdict = ("BETTER" if r["significant"] else
                           "within noise")
            else:
                verdict = "baseline"
            promoted.append(r)
            print(f"  {r['name']:24s} {full['score']:6.1%} +-{full['se']:.1%}  "
                  f"[{full['ci'][0]:.0%},{full['ci'][1]:.0%}]  {verdict}"
                  f"  ({time.time() - t:.0f}s)", flush=True)

    for r in rows:
        r.pop("weights", None)

    winners = [r for r in promoted if r.get("significant")]
    best = winners[0] if winners else baseline
    print("\n" + ("IMPROVEMENT FOUND: " + best["name"] if winners
                  else "NO CANDIDATE BEATS THE CURRENT MODEL BEYOND NOISE"))
    print(f"total {time.time() - t_start:.0f}s")

    out = dict(screen_seed=SCREEN_SEED, full_seed=FULL_SEED,
               args={k: (str(v) if isinstance(v, Path) else v)
                     for k, v in vars(args).items()},
               baseline=baseline.get("name"), best=best["name"],
               improved=bool(winners), rows=rows, promoted=promoted)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tuning.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (args.out / "tuning.md").write_text(render(out), encoding="utf-8")
    print(f"wrote {args.out / 'tuning.md'}")
    return 0


def render(out: dict) -> str:
    lines = ["# Evaluation tuning", ""]
    lines.append(f"Screen: depth {out['args']['screen_depth']}, "
                 f"{out['args']['screen_games']} games, seed {out['screen_seed']}. "
                 f"Confirm: depth {out['args']['full_depth']}, "
                 f"{out['args']['full_games']} games, seed {out['full_seed']}.")
    lines += ["", "| candidate | screen score | screen 95% CI | confirmed score | verdict |",
              "|---|---|---|---|---|"]
    full = {r["name"]: r for r in out["promoted"]}
    for r in out["rows"]:
        f = full.get(r["name"])
        verdict = "-"
        if f and f.get("significant"):
            verdict = f"**better** (+{f['delta'] * 100:.1f} pts)"
        elif f:
            verdict = "within noise"
        confirmed = f"{f['full']['score']:.1%}" if f else "-"
        lines.append(f"| {r['name']} | {r['screen']['score']:.1%} | "
                     f"[{r['screen']['ci'][0]:.0%}, {r['screen']['ci'][1]:.0%}] | "
                     f"{confirmed} | {verdict} |")
    lines += ["", f"**Result:** {'improvement: ' + out['best'] if out['improved'] else 'no candidate beats the baseline beyond 2 SE'}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
