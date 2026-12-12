"""Parallel self-play data generation, head-to-head matches, node benchmarks."""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from .engine import Engine, cfg_dict, to_cfg

_ENG: Engine | None = None


def _engine() -> Engine:
    global _ENG
    if _ENG is None:
        _ENG = Engine()
    return _ENG


def n_workers(default: int | None = None) -> int:
    if default is not None:
        return max(1, default)
    env = os.environ.get("OT_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 4))


def apply_weights(e: Engine, w: dict | None):
    if not w:
        return
    if w.get("ev_learned") is not None:
        e.set_eval_weights(np.asarray(w["ev_learned"], dtype=np.float64), alt=False)
    if w.get("ev_hand") is not None:
        e.set_eval_weights(np.asarray(w["ev_hand"], dtype=np.float64), alt=True)
    if w.get("or_learned") is not None:
        e.set_ord_weights(np.asarray(w["or_learned"], dtype=np.float64), alt=False)
    if w.get("or_hand") is not None:
        e.set_ord_weights(np.asarray(w["or_hand"], dtype=np.float64), alt=True)


# ----------------------------------------------------------- data generation ---
# Data generation and matches are split into a FIXED number of chunks so that
# the resulting rows depend only on (n, seed, config) -- never on how many
# worker processes happen to be available.  `--workers` therefore changes only
# scheduling: a 1-core laptop and a 20-core server produce byte-identical data
# and identical match results.  Keep this constant; changing it changes the
# dataset (and therefore the published numbers).
CHUNKS = 64


def _chunk_counts(n: int, chunks: int = CHUNKS) -> list[int]:
    """Deterministic split of `n` items into at most `chunks` non-empty parts."""
    if n <= 0:
        return []
    chunks = max(1, min(chunks, n))
    per, rem = divmod(n, chunks)
    return [per + (1 if i < rem else 0) for i in range(chunks)]


def _gen_eval_chunk(args):
    path, n_games, cfg, seed, random_plies, noise, w = args
    e = _engine()
    apply_weights(e, w)
    e.tt_clear()
    n = e.gen_eval_data(path, n_games, cfg, seed, random_plies, noise)
    return int(n)


def _gen_ord_chunk(args):
    path, n_pos, label_depth, cfg, seed, random_plies, label_eval, w = args
    e = _engine()
    apply_weights(e, w)
    e.tt_clear()
    n = e.gen_ord_data(path, n_pos, label_depth, cfg, seed, random_plies, label_eval)
    return int(n)


def _run_parallel(fn, tasks, workers):
    workers = min(workers, len(tasks))
    if workers <= 1:
        return [fn(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return pool.map(fn, tasks)


def _merge(out: Path, parts: list[Path], header: str) -> int:
    lines = 0
    with open(out, "w", encoding="utf-8") as fo:
        for p in parts:
            with open(p, "r", encoding="utf-8") as fi:
                for line in fi:
                    fo.write(line)
                    lines += 1
            p.unlink()
    return lines


def _merge_ord(out: Path, parts: list[Path]) -> int:
    """Merge shards, offsetting the per-shard position ids so they stay distinct."""
    lines = 0
    with open(out, "w", encoding="utf-8") as fo:
        for k, p in enumerate(parts):
            off = k * 10_000_000
            with open(p, "r", encoding="utf-8") as fi:
                for line in fi:
                    first, rest = line.split(" ", 1)
                    fo.write(f"{int(first) + off} {rest}")
                    lines += 1
            p.unlink()
    return lines


def gen_eval_data(out: Path, n_games: int, cfg: dict, seed: int = 1,
                  random_plies: int = 4, noise: int = 25,
                  workers: int | None = None, w: dict | None = None,
                  tmpdir: Path | None = None) -> int:
    """Self-play games -> positions labelled with the final margin."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = n_workers(workers)
    tmpdir = Path(tmpdir or out.parent)
    tasks = []
    for i, n in enumerate(_chunk_counts(n_games)):
        tasks.append((str(tmpdir / f"{out.stem}_part{i}.txt"), n, cfg,
                      seed * 100003 + i * 7919, random_plies, noise, w))
    counts = _run_parallel(_gen_eval_chunk, tasks, workers)
    _merge(out, [Path(t[0]) for t in tasks], "")
    return int(sum(counts))


def gen_ord_data(out: Path, n_positions: int, cfg: dict, label_depth: int = 4,
                 seed: int = 2, random_plies: int = 6, label_eval: int = 0,
                 workers: int | None = None, w: dict | None = None,
                 tmpdir: Path | None = None) -> int:
    """Sampled positions -> every legal move labelled with its exact search value."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = n_workers(workers)
    tmpdir = Path(tmpdir or out.parent)
    tasks = []
    for i, n in enumerate(_chunk_counts(n_positions)):
        tasks.append((str(tmpdir / f"{out.stem}_part{i}.txt"), n, label_depth, cfg,
                      seed * 100003 + i * 7919, random_plies, label_eval, w))
    counts = _run_parallel(_gen_ord_chunk, tasks, workers)
    _merge_ord(out, [Path(t[0]) for t in tasks])
    return int(sum(counts))


# ------------------------------------------------------------------ matches ---
def _play_chunk(args):
    cfg_a, cfg_b, n_games, seed0, random_plies, w = args
    e = _engine()
    apply_weights(e, w)
    e.tt_clear()
    out = []
    for i in range(n_games):
        seed = seed0 + i
        if seed % 2 == 0:  # A plays black
            g = e.play_game(cfg_a, cfg_b, seed, random_plies)
            out.append((g["diff"], g["nodes_a"], g["nodes_b"], g["time_a_ms"],
                        g["time_b_ms"], g["moves"]))
        else:              # A plays white -> invert the margin
            g = e.play_game(cfg_b, cfg_a, seed, random_plies)
            out.append((-g["diff"], g["nodes_b"], g["nodes_a"], g["time_b_ms"],
                        g["time_a_ms"], g["moves"]))
    return out


def play_match(cfg_a: dict, cfg_b: dict, n_games: int, seed: int = 100,
               random_plies: int = 4, workers: int | None = None,
               w: dict | None = None) -> dict:
    workers = n_workers(workers)
    tasks = []
    for i, n in enumerate(_chunk_counts(n_games)):
        tasks.append((cfg_a, cfg_b, n, seed + i * 1_000_003, random_plies, w))
    t0 = time.time()
    chunks = _run_parallel(_play_chunk, tasks, workers)
    games = [g for c in chunks for g in c]
    wins = sum(1 for g in games if g[0] > 0)
    losses = sum(1 for g in games if g[0] < 0)
    draws = len(games) - wins - losses
    diffs = np.array([g[0] for g in games], dtype=float)
    na = sum(g[1] for g in games)
    nb = sum(g[2] for g in games)
    ta = sum(g[3] for g in games)
    tb = sum(g[4] for g in games)
    n = len(games)
    # score rate: win = 1, draw = 0.5 (the usual Othello convention)
    score_rate = (wins + 0.5 * draws) / max(n, 1)
    return dict(games=n, wins=wins, losses=losses, draws=draws,
                score_rate=score_rate, win_rate=wins / max(n, 1),
                avg_diff=float(diffs.mean()) if n else 0.0,
                avg_moves=float(np.mean([g[5] for g in games])) if n else 0.0,
                nodes_a=na, nodes_b=nb,
                nodes_per_game_a=na / max(n, 1), nodes_per_game_b=nb / max(n, 1),
                ms_a=ta, ms_b=tb,
                elapsed_s=time.time() - t0)


def elo_diff(score_rate: float) -> float:
    """Elo difference implied by a score rate (draws counted 0.5)."""
    p = min(max(score_rate, 1e-4), 1 - 1e-4)
    return -400.0 * np.log10(1.0 / p - 1.0)


def score_ci(wins: int, losses: int, draws: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI for the mean score (win=1, draw=0.5, loss=0)."""
    n = wins + losses + draws
    if n == 0:
        return (0.0, 1.0)
    p = (wins + 0.5 * draws) / n
    var = (wins * (1 - p) ** 2 + losses * (0.5 - p) ** 2 + draws * p ** 2) / n
    se = (var / n) ** 0.5
    return (max(0.0, p - z * se), min(1.0, p + z * se))


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - r) / d, (c + r) / d)


# ----------------------------------------------------------------- benchmark ---
def bench_nodes(positions: list[tuple[int, int]], depth: int, eval_mode: int,
                ord_mode: int, use_tt: int = 1, use_pvs: int = 1,
                solve_empties: int = 0, e: Engine | None = None) -> dict:
    """Nodes and wall time for a fixed-depth search on every position.

    The transposition table is cleared before each position so every config
    faces exactly the same cold-start problem.
    """
    e = e or _engine()
    if not positions:
        return dict(nodes=0, time_ms=0.0, n=0, nodes_per_pos=0.0, nps=0.0,
                    per_pos=[])
    e.nodes_to_depth(positions[0][0], positions[0][1], min(depth, 4), eval_mode,
                     ord_mode, use_tt, use_pvs, solve_empties)  # warm-up
    nodes = 0
    ms = 0.0
    per_pos = []
    for P, O in positions:
        e.tt_clear()
        r = e.nodes_to_depth(P, O, depth, eval_mode, ord_mode, use_tt, use_pvs,
                             solve_empties)
        nodes += r["nodes"]
        ms += r["time_ms"]
        per_pos.append(r["nodes"])
    return dict(nodes=nodes, time_ms=ms, n=len(positions),
                nodes_per_pos=nodes / max(len(positions), 1),
                nps=nodes / max(ms, 1e-9) * 1000.0, per_pos=per_pos)
