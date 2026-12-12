#!/usr/bin/env python3
"""End-to-end experiment: learn two Othello heuristics from self-play and
measure them against hand-built baselines with real games.

    python scripts/run_pipeline.py            # published config (~10 min, CPU only)
    python scripts/run_pipeline.py --quick    # small run (~2 min)

The defaults ARE the configuration behind the numbers published in README.md
and results/report.md, so the bare command above reproduces them.

Stages
  1. build + verify the C engine (perft, python cross-check)
  2. self-play  -> evaluation training data
  3. train      -> learned evaluation weights
  4. self-play  -> move-ordering training data (exact depth-d move values)
  5. train      -> learned move-ordering weights
  6. efficiency -> nodes / time to depth 6 and 8, three ordering heuristics
  7. strength   -> head-to-head matches, win/loss/draw + nodes per game
  8. report     -> results/report.md and results/results.json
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

DATA = ROOT / "data"
RES = ROOT / "results"

# The five engine configurations.  eval_mode / ord_mode are interpreted by the C
# engine as:  0 = cheap hard-coded baseline, 1 = learned linear, 2 = hand-built
# linear over the very same features (so 1 vs 2 isolates "learning").
CONFIGS = {
    "base": dict(eval_mode=0, ord_mode=0),
    "hand": dict(eval_mode=2, ord_mode=2),
    "ord": dict(eval_mode=0, ord_mode=1),
    "eval": dict(eval_mode=1, ord_mode=0),
    "both": dict(eval_mode=1, ord_mode=1),
}


def cfg_of(name: str, depth: int, solve: int = 10, noise: int = 0) -> dict:
    c = dict(CONFIGS[name])
    c.update(depth=depth, solve_empties=solve, noise=noise, use_tt=1, use_pvs=1)
    return c


def log(msg: str):
    print(msg, flush=True)


def stage(name: str):
    log("")
    log(f"=== {name} " + "=" * max(0, 68 - len(name)))


def select_bench_positions(e: Engine, n: int = 40, seed: int = 11,
                           lo: int = 22, hi: int = 40) -> list[tuple[int, int]]:
    """Midgame positions drawn from random games (no engine bias in selection)."""
    import random
    rng = random.Random(seed)
    out: list[tuple[int, int]] = []
    from othello.engine import START_BLACK, START_WHITE
    tries = 0
    while len(out) < n and tries < 20000:
        P, O = START_BLACK, START_WHITE
        for _ in range(rng.randint(6, 40)):
            mv = e.legal_moves(P, O)
            if not mv:
                if not e.legal_moves(O, P):
                    break
                P, O = O, P
                continue
            empt = 60 - bin(P | O).count("1")
            if lo <= empt <= hi and rng.random() < 0.5:
                out.append((P, O))
                if len(out) >= n:
                    break
            nxt = e.apply(P, O, rng.choice(mv))
            if nxt is None:
                break
            P, O = nxt
            tries += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small run for a laptop/Colab")
    # Defaults = the published configuration.  Changing them changes the data
    # (chunk seeds are fixed, but the number of games/positions is not), so the
    # README table must be regenerated together with any change here.
    ap.add_argument("--games", type=int, default=4000, help="self-play games for the eval model")
    ap.add_argument("--eval-depth", type=int, default=4, help="search depth during data games")
    ap.add_argument("--ord-positions", type=int, default=8000)
    ap.add_argument("--label-depth", type=int, default=4)
    ap.add_argument("--match-games", type=int, default=400)
    ap.add_argument("--match-depth", type=int, default=6)
    ap.add_argument("--bench-positions", type=int, default=40)
    ap.add_argument("--workers", type=int, default=0)
    # Anchor the ordering fit on the hand-built weights and let the data learn
    # corrections, the same idea that makes the evaluation work.  Without it the
    # learned ordering uses ~23% more nodes than the hand-tuned model; with it
    # the two are within ~1% (measured on three independent position sets).
    ap.add_argument("--ord-anchor", type=float, default=0.05,
                    help="pull of the ordering fit towards the hand-built weights (0 = free fit)")
    ap.add_argument("--reuse", action="store_true", help="reuse generated data files")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.games = min(args.games, 1200)
        args.ord_positions = min(args.ord_positions, 2500)
        args.match_games = min(args.match_games, 120)
        args.bench_positions = min(args.bench_positions, 16)

    workers = arena.n_workers(args.workers or None)
    t_start = time.time()
    DATA.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    # ---------------------------------------------------------------- build --
    stage("engine")
    import build as buildmod
    lib = buildmod.build(force=False, verbose=False)
    e = Engine(lib)
    log(f"library: {lib.name}")
    log(f"workers: {workers}   python: {sys.version.split()[0]}")

    if not args.skip_verify:
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "tests" / "verify.py")],
                           capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if "VERIFICATION" in l]
        log("verification: " + (tail[-1] if tail else "see tests/verify.py"))
        if r.returncode != 0:
            log(r.stdout[-2000:])
            return 1

    # ------------------------------------------------------- eval dataset --
    eval_path = DATA / "eval_positions.txt"
    stage("1/6 self-play positions (evaluation data)")
    if args.reuse and eval_path.exists():
        log(f"reusing {eval_path.name}")
    else:
        t = time.time()
        n = arena.gen_eval_data(eval_path, args.games,
                                cfg_of("base", args.eval_depth, solve=8, noise=30),
                                seed=1, random_plies=4, workers=workers)
        log(f"{args.games} games -> {n:,} positions in {time.time()-t:.1f}s")

    # --------------------------------------------------------- eval model --
    stage("2/6 learn the evaluation function")
    t = time.time()
    ev_w, ev_stats = train.train_eval(eval_path, e)
    train.save_weights(RES / "eval_weights.json", ev=ev_w,
                       meta={"stats": ev_stats, "config": args.__dict__})
    log(f"trained in {time.time()-t:.1f}s -> results/eval_weights.json")
    log("  weights (midgame bucket): " + ", ".join(
        f"{k}={v:+.1f}" for k, v in zip(train.EV_NAMES, ev_w[1])))

    # -------------------------------------------------------- ord dataset --
    ord_path = DATA / "ord_positions.txt"
    stage("3/6 self-play positions (move-ordering data)")
    if args.reuse and ord_path.exists():
        log(f"reusing {ord_path.name}")
    else:
        t = time.time()
        n = arena.gen_ord_data(ord_path, args.ord_positions,
                               cfg_of("base", args.eval_depth, solve=8),
                               label_depth=args.label_depth, seed=2,
                               random_plies=6, label_eval=0, workers=workers)
        log(f"{args.ord_positions} positions -> {n:,} labelled moves "
            f"in {time.time()-t:.1f}s")

    # ---------------------------------------------------------- ord model --
    stage("4/6 learn the move-ordering heuristic")
    hand_or = e.get_ord_weights(mode=2)
    hand_ev = e.get_eval_weights(mode=2)
    t = time.time()
    or_w, or_stats = train.train_order(
        ord_path, e,
        prior_w=hand_or if args.ord_anchor > 0 else None,
        prior=args.ord_anchor)
    or_stats["anchor"] = args.ord_anchor
    train.save_weights(RES / "ord_weights.json", order=or_w,
                       meta={"stats": or_stats, "config": args.__dict__})
    log(f"trained in {time.time()-t:.1f}s -> results/ord_weights.json"
        + (f" (anchored to the hand-built weights, prior {args.ord_anchor})"
           if args.ord_anchor > 0 else " (free fit)"))
    log("  weights (midgame bucket): " + ", ".join(
        f"{k}={v:+.1f}" for k, v in zip(train.OR_NAMES, or_w[1])))

    # ------------------------------------------------ ranking quality -----
    stage("5/6 quality of the learned models on held-out data")
    q_hand = train.ordering_metrics(ord_path, hand_or, e, max_positions=3000)
    q_learn = train.ordering_metrics(ord_path, or_w, e, max_positions=3000)
    log(f"  move ordering -- hand-built : top1={q_hand['top1']:.1%} "
        f"top3={q_hand['top3']:.1%} mean rank of best move={q_hand['mean_rank_of_best']:.2f}")
    log(f"  move ordering -- learned    : top1={q_learn['top1']:.1%} "
        f"top3={q_learn['top3']:.1%} mean rank of best move={q_learn['mean_rank_of_best']:.2f}")

    m_classic = train.eval_metrics(eval_path, None, e, eval_mode=0)
    m_learn = train.eval_metrics(eval_path, ev_w, e, eval_mode=1)
    m_hand = train.eval_metrics(eval_path, hand_ev, e, eval_mode=2)
    log(f"  evaluation -- classic      : spearman={m_classic['spearman']:+.3f} "
        f"sign-accuracy={m_classic['sign_accuracy']:.1%}")
    log(f"  evaluation -- hand-built   : spearman={m_hand['spearman']:+.3f} "
        f"sign-accuracy={m_hand['sign_accuracy']:.1%}")
    log(f"  evaluation -- learned      : spearman={m_learn['spearman']:+.3f} "
        f"sign-accuracy={m_learn['sign_accuracy']:.1%}")

    # ------------------------------------------------------- benchmarks ----
    stage("6/6 search efficiency and playing strength")
    e.set_eval_weights(ev_w)
    e.set_eval_weights(hand_ev, alt=True)
    e.set_ord_weights(or_w)
    e.set_ord_weights(hand_or, alt=True)
    # Worker processes build their own Engine, so the weights must travel with
    # the task.  Forgetting this silently makes every parallel match play with
    # the built-in defaults.
    WEIGHTS = dict(ev_learned=ev_w, ev_hand=hand_ev,
                   or_learned=or_w, or_hand=hand_or)

    bench = select_bench_positions(e, args.bench_positions)
    (RES / "bench_positions.json").write_text(
        json.dumps([[int(a), int(b)] for a, b in bench]), encoding="utf-8")
    log(f"  {len(bench)} midgame benchmark positions "
        f"({min(60 - bin(a|b).count('1') for a,b in bench)}.."
        f"{max(60 - bin(a|b).count('1') for a,b in bench)} empty squares)")

    eff = {}
    for depth in (6, 8):
        for mode, name in ((0, "classic"), (2, "hand"), (1, "learned")):
            r = arena.bench_nodes(bench, depth, eval_mode=0, ord_mode=mode, e=e)
            eff[f"depth{depth}_{name}"] = r
            log(f"  depth {depth} ordering={name:<8} nodes={r['nodes']:>11,} "
                f"({r['nodes_per_pos']:>9,.0f}/pos)  {r['time_ms']/1000:6.2f}s  "
                f"{r['nps']/1e6:.2f}M nps")
    for depth in (6, 8):
        base = eff[f"depth{depth}_classic"]["nodes"]
        hand = eff[f"depth{depth}_hand"]["nodes"]
        lean = eff[f"depth{depth}_learned"]["nodes"]
        log(f"  -> depth {depth}: learned ordering uses {lean/base:.0%} of the "
            f"classic node count and {lean/hand:.0%} of the hand-linear count")

    # ---------------------------------------------------------- matches ----
    matches = {}
    line = [
        ("base", "ord", "learned ordering vs baseline"),
        ("base", "eval", "learned evaluation vs baseline"),
        ("base", "both", "both learned vs baseline"),
        ("hand", "both", "learned vs hand-built (same features)"),
    ]
    depth = args.match_depth
    log(f"  matches at depth {depth}, {args.match_games} games each "
        f"(colours swapped, 4 random opening plies)")
    for a, b, label in line:
        t = time.time()
        r = arena.play_match(cfg_of(a, depth), cfg_of(b, depth),
                             args.match_games, seed=500, random_plies=4,
                             workers=workers, w=WEIGHTS)
        r["label"] = label
        r["a"], r["b"] = a, b
        lo, hi = arena.score_ci(r["wins"], r["losses"], r["draws"])
        r["ci"] = [lo, hi]
        if r["games"] > 0:
            p = r["score_rate"]
            var = (r["wins"] * (1 - p) ** 2 + r["losses"] * (0.5 - p) ** 2
                   + r["draws"] * p ** 2) / r["games"]
            r["se"] = (var / r["games"]) ** 0.5
        matches[f"{a}_vs_{b}"] = r
        log(f"    {b:>5} vs {a:<5}  {r['wins']:>3}W {r['losses']:>3}L {r['draws']:>3}D  "
            f"score {r['score_rate']:.1%} +-{r['se']:.1%} [{lo:.0%},{hi:.0%}]  "
            f"avg diff {r['avg_diff']:+.1f}  {time.time()-t:.0f}s")

    # ----------------------------------------------------------- report ----
    results = dict(
        meta=dict(games=args.games, eval_depth=args.eval_depth,
                  ord_positions=args.ord_positions,
                  label_depth=args.label_depth, match_games=args.match_games,
                  match_depth=args.match_depth, workers=workers,
                  total_seconds=round(time.time() - t_start, 1)),
        eval_training=ev_stats, ordering_training=or_stats,
        eval_weights=ev_w.tolist(), ordering_weights=or_w.tolist(),
        hand_eval_weights=hand_ev.tolist(), hand_order_weights=hand_or.tolist(),
        quality=dict(ord_hand=q_hand, ord_learned=q_learn,
                     eval_classic=m_classic, eval_hand=m_hand, eval_learned=m_learn),
        efficiency=eff, matches=matches)
    (RES / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    from othello.report import write_report
    write_report(RES / "report.md", results, train.EV_NAMES, train.OR_NAMES)

    # A verdict, not just numbers: the same criteria CI gates on, evaluated on
    # this run.  scripts/strategy_check.py additionally re-measures on unseen
    # positions and a fresh match seed.
    from othello import strategy
    card = strategy.evaluate(results)
    strategy.write_outputs(RES, card)

    log("")
    log(f"done in {time.time()-t_start:.0f}s")
    log(f"report: {RES / 'report.md'}")
    log(f"strategy: {card['verdict']} ({card['passed']}/{card['total']} criteria)"
        f" -> {RES / 'dashboard.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
