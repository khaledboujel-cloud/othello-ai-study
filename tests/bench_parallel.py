"""Check multiprocessing overhead and CPU scaling on this machine."""
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from othello.engine import Engine, make_cfg  # noqa: E402


def spin(n):
    x = 0.0
    for i in range(n):
        x += i * 0.5
    return x


def games(args):
    n, seed = args
    e = Engine()
    cfg = make_cfg(depth=4, solve_empties=8)
    t = time.time()
    for s in range(n):
        e.play_game(cfg, cfg, seed=seed + s, random_plies=4)
    return time.time() - t


def main():
    print("cpu_count", mp.cpu_count())
    t = time.time(); spin(3_000_000); print(f"serial spin {time.time()-t:.2f}s")

    for w in (1, 2, 4, 8, 16):
        tasks = [(6, 1000 * i) for i in range(w)]
        ctx = mp.get_context("spawn")
        t0 = time.time()
        with ctx.Pool(w) as pool:
            r = pool.map(games, tasks) if w > 1 else [games(tasks[0])]
        dt = time.time() - t0
        total_games = 6 * w
        print(f"workers={w:>2}: {total_games:>3} games in {dt:6.2f}s  "
              f"({dt/total_games*1000:.1f} ms/game, worker time {max(r):.2f}s)")


if __name__ == "__main__":
    main()
