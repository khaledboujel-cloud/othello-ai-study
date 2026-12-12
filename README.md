# Othello: a learned branching heuristic and a learned evaluation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khaledboujel-cloud/othello-ai-study/blob/main/othello_colab.ipynb)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://github.com/khaledboujel-cloud/othello-ai-study)

A complete, CPU-only study of two questions:

1. Can a **move-ordering (branching) heuristic learned from data** make
   alpha-beta search cheaper than a hand-written one?
2. Can an **evaluation function learned from self-play** make the same
   alpha-beta search *stronger*?

Both components are linear models over hand-designed features, so they are
small enough to read, fast enough to train on a laptop, and directly
comparable to hand-built baselines running the identical engine code.

Everything is self-contained: the C bitboard engine, the transposition table,
the self-play data generator, the trainers (numpy only), the match harness and
the report. No downloads, no pretrained weights, no GPU.

---

## Results

Produced by the **default configuration**, i.e. `python scripts/run_pipeline.py`
with no flags, and written to `results/report.md` + `results/results.json`.
400 games per pairing, depth 6, colours swapped every game, 4 random opening
plies.

| match (new vs. reference) | W/L/D | score ± SE | 95% CI | nodes/game (ref / new) |
|---|---|---|---|---|
| learned ordering vs baseline | 183 / 207 / 10 | 47.0% ±1.8% | [43%, 51%] | 2,284k / 972k |
| **learned evaluation vs baseline** | 237 / 156 / 7 | **60.1% ±1.6%** | **[57%, 63%]** | 2,769k / 2,377k |
| both learned vs baseline | 215 / 172 / 13 | 55.4% ±1.7% | [52%, 59%] | 2,337k / 936k |
| learned vs hand-picked weights | 324 / 66 / 10 | 82.2% ±1.2% | [80%, 85%] | 1,165k / 859k |

Search efficiency, 40 midgame positions, fixed depth, transposition table
cleared per position (node counts are hardware independent):

| depth | ordering | nodes | vs classic | vs hand-tuned | wall time |
|---|---|---|---|---|---|
| 6 | classic (cheap) | 714,374 | 1.00x | 2.54x | 0.16 s |
| 6 | hand-built linear | 280,946 | 0.39x | 1.00x | 0.12 s |
| 6 | **learned** | 318,625 | **0.45x** | 1.13x | 0.13 s |
| 8 | classic (cheap) | 9,002,658 | 1.00x | 3.21x | 2.19 s |
| 8 | hand-built linear | 2,807,454 | 0.31x | 1.00x | 1.37 s |
| 8 | **learned** | 3,459,869 | **0.38x** | 1.23x | 1.62 s |

**What is and is not proven**

* Learned **evaluation** beats the baseline: 60.1% score, CI excludes 50%,
  +9.7 discs average margin. That is the strength claim.
* Learned **ordering** cuts nodes to depth 8 to **38%** of the classic
  heuristic's — the same strength for ~2.3x less search (972k vs 2,284k nodes
  per game). It does **not** beat an equal-cost hand-tuned ordering: it uses
  23% *more* nodes than that model and ranks the exact best move first slightly
  less often (35.7% vs 37.2% top-1). The honest summary is "learned in one pass,
  within ~25% of hand-tuning on node count, far better than the cheap
  heuristic".
* Ordering does not change playing strength at a fixed depth (47.0% vs the
  baseline, i.e. 50% within 2 SE). It only changes how much work it takes to
  get there.
* The last match row compares against *hand-picked* weights over the same
  features, which are not tuned; it shows the learned weights are far better
  than an arbitrary hand setting, not that they beat careful hand-tuning.

---

## Requirements

* Python 3.9+ and `numpy` (`pip install -r requirements.txt`)
* A C compiler: `gcc`, `cc` or `clang` (GCC/MinGW/MSVC-clang all fine).
  On Debian/Ubuntu: `apt install build-essential`.

No GPU, no network access, no dataset downloads.

> **Windows note:** if `python` opens the Microsoft Store instead of running a
> real interpreter, use `py -3` wherever the commands below say `python`.
> MinGW (`gcc`) and MSVC's `clang` both work; no Visual Studio build tools are
> required.

## Quick start

```bash
git clone https://github.com/khaledboujel-cloud/othello-ai-study.git
cd othello-ai-study

pip install -r requirements.txt

python build.py                 # compile src/engine.c -> lib/othello.{dll,so}
python tests/verify.py          # correctness: perft + independent cross-check
python tests/test_pipeline.py   # end-to-end regression (~15 s)

python scripts/run_pipeline.py  # the published experiment (~5 min, see below)
```

`run_pipeline.py` prints every stage and writes `results/report.md`,
`results/results.json` and the two weight files. **The defaults are the
published configuration** (4000 eval games, 8000 ordering positions, 400 match
games at depth 6, 40 benchmark positions) — the command above, with no flags,
regenerates the tables in this README exactly. Override them for a different
sample size; `--quick` is a ~2 minute run sized for a 2-vCPU Colab runtime.

```bash
python scripts/run_pipeline.py --quick                     # smaller sample, different numbers
python scripts/run_pipeline.py --games 8000                # more data, different numbers
python scripts/run_pipeline.py --reuse                     # retrain + re-measure existing data
python scripts/run_pipeline.py --workers 1                 # same numbers, slower scheduling
```

Useful flags: `--games`, `--eval-depth`, `--ord-positions`, `--label-depth`,
`--match-games`, `--match-depth`, `--bench-positions`, `--workers`, `--reuse`,
`--skip-verify`.

## Colab

No install needed: open
[`othello_colab.ipynb` in Colab](https://colab.research.google.com/github/khaledboujel-cloud/othello-ai-study/blob/main/othello_colab.ipynb)
and run the cells top to bottom. The notebook clones this repository, checks for
compiler, installs numpy, builds the engine, verifies it, runs the pipeline and
renders the report plus a one-screen summary of the matches and node counts.

It defaults to `QUICK = True` (~2 min on the free CPU tier), which prints its
own smaller-sample numbers. Set `QUICK = False` in the "Run the experiment" cell
to run the published configuration (~5-10 min) and reproduce the tables above.
`--workers` only changes scheduling, so a 2-vCPU runtime and a 20-core machine
produce the same data and the same weights.

## What the pipeline does

| stage | what happens |
|---|---|
| 0 | build the C engine; `tests/verify.py` (perft 1–8, movegen/feature/score cross-check vs a pure-Python implementation) |
| 1 | self-play 4000 games at depth 4 → ~240k positions labelled with the final margin |
| 2 | fit the evaluation: logistic regression, per phase bucket, **anchored to the classic weights** (see below) |
| 3 | self-play → 8000 positions where every legal move is labelled with its exact depth-4 search value |
| 4 | fit the ordering: ListNet (temperature softmax) on those move rankings |
| 5 | held-out quality: top-1 move agreement, mean rank of the true best move, Spearman of each evaluation vs the final margin |
| 6 | depth-6/8 node + wall-clock benchmarks for three orderings; depth-6 matches with confidence intervals |

## How it works

**Engine** (`src/engine.c`, ~1.1k lines, no dependencies). Two bitboards per
position, alpha-beta with PVS, iterative deepening, a 2^20-entry transposition
table with Zobrist hashing, exact endgame solving below 10 empty squares, and
per-phase weight tables. ~2–4M nodes/s on one core; a depth-4 self-play game
takes ~15 ms.

**Two learnable components, one code path each.**

* *Evaluation* — 12 features, all antisymmetric (`f(P,O) = -f(O,P)`, so the
  eval is exactly zero-sum and negamax stays sound): disc difference, mobility,
  mobility², corners, corner access, X/C-square risk next to an empty corner,
  frontier, edge stability, edge discs, potential mobility, centre control.
  Three weight vectors, selected by number of empty squares.
* *Move ordering* — 12 features per candidate move (flips, own/opponent
  mobility after the move, corner gains and corner concessions, X/C/edge flags,
  stability delta, frontier). Moves are sorted by `w · features`.

The C engine exposes **modes** so the same binary can play a learned or a
hand-built heuristic: `eval_mode`/`ord_mode` `0` = cheap built-in baseline,
`1` = learned weights (`results/*_weights.json`), `2` = hand-built weights over
the identical feature set. Mode 1 and mode 2 execute the same instructions and
touch the same features, so node counts and node rates are directly comparable
— that is what makes "learned vs hand-tuned" a fair experiment.

**Why the evaluation is regularised towards the classic heuristic.** A free
logistic fit on game outcomes predicts the winner well but plays *badly*
(≈17% against the baseline): it trades mobility — the strongest Othello
feature — against features the search already exploits, ending with a
mobility:corner ratio of 1:49 instead of the healthy ~1:19. Anchoring the
three core weights and letting the data learn only the corrections (per-feature
prior strength `EVAL_PRIOR` in `othello/train.py`) fixes this: the fit moves the
corner:mobility ratio to ~1:23, adds a small quadratic mobility term, and wins
60.1% against the baseline. `tests/test_pipeline.py` fails if that regresses.
(The 17% / 1:49 figures are development measurements from the free fit; the
pipeline no longer trains one, so they are not reproducible from this repo.)

## Reproducibility

* The evaluation is fitted on 239,083 positions (4000 depth-4 games) and the
  ordering on 75,968 labelled moves (8000 positions) — that is what the default
  configuration produces. Self-play is integer arithmetic with fixed seeds, so
  the rows are platform independent; the same rows give the same weights
  (verified here against a pristine copy: identical `results.json`).
* **`--workers` cannot change any number.** Data generation and matches are
  split into 64 fixed chunks whose seeds derive from the CLI seed only; the
  worker count decides how many chunks run at once, nothing else, and training
  always runs in the parent process on the merged data.
  `tests/test_pipeline.py` asserts identical row counts and SHA-256 hashes for
  1 vs 4 workers, and identical match results.
* All seeds are fixed in `scripts/run_pipeline.py`; the defaults are the
  published configuration, so the bare documented command reproduces the
  tables above.
* The only hardware-dependent quantity is wall-clock time; node counts are not.
* Match results are reported with a standard error and a 95% confidence
  interval. This host is CPU-quota limited (~1.2 effective cores regardless of
  `nproc`), so the full run above used 400 games per pairing and 40 benchmark
  positions — a larger sample narrows the intervals but does not change the
  conclusions.

## Repository map

```
build.py                  compile src/engine.c into lib/
src/engine.c              bitboard engine, search, features, self-play, matches
othello/engine.py         ctypes bindings (search, weights, data generation)
othello/arena.py          parallel self-play + matches (fixed 64-chunk, worker-
                          independent sharding), node benchmarks
othello/train.py          logistic + ListNet trainers, metrics, weight I/O
othello/report.py         renders results/report.md
othello/pyref.py          independent pure-Python rules/eval/search (verification)
scripts/run_pipeline.py   the experiment described above
tests/verify.py           perft, movegen, feature and search cross-checks
tests/test_pipeline.py    end-to-end regression (loadable weights, eval ≥ baseline)
othello_colab.ipynb       CPU-only Colab walkthrough
```

## Limitations

* The learned evaluation wins clearly but is *close to* the classic heuristic
  it is anchored to — this is a refinement of a known-good shape, not a
  from-scratch rediscovery, and the prior strength is a tuned hyperparameter.
* The learned ordering does not beat careful hand-tuning; it is close to it
  (~13% more nodes at depth 6, ~23% at depth 8) and beats the cheap heuristic
  by a wide margin.
* Training data comes from depth-4 self-play, so the evaluation never sees the
  tactics of deeper search. Distilling a deeper teacher is the obvious next
  step.
* Matches use random 4-ply openings; they measure strength, not opening theory.
