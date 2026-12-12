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
| learned ordering vs baseline | 184 / 209 / 7 | 46.9% ±1.8% | [43%, 50%] | 2,436k / 928k |
| **learned evaluation vs baseline** | 260 / 130 / 10 | **66.2% ±1.5%** | **[63%, 69%]** | 2,294k / 2,407k |
| both learned vs baseline | 230 / 163 / 7 | 58.4% ±1.6% | [55%, 62%] | 2,597k / 1,096k |
| learned vs hand-picked weights | 328 / 66 / 6 | 82.8% ±1.1% | [81%, 85%] | 1,155k / 883k |

Search efficiency, 40 midgame positions, fixed depth, transposition table
cleared per position (node counts are hardware independent):

| depth | ordering | nodes | vs classic | vs hand-tuned | wall time |
|---|---|---|---|---|---|
| 6 | classic (cheap) | 714,374 | 1.00x | 2.54x | 0.16 s |
| 6 | hand-built linear | 280,946 | 0.39x | 1.00x | 0.13 s |
| 6 | **learned** | 277,480 | **0.39x** | 0.99x | 0.12 s |
| 8 | classic (cheap) | 9,002,658 | 1.00x | 3.21x | 2.19 s |
| 8 | hand-built linear | 2,807,454 | 0.31x | 1.00x | 1.36 s |
| 8 | **learned** | 2,795,539 | **0.31x** | 1.00x | 1.35 s |

**What is and is not proven**

* Learned **evaluation** beats the baseline: 66.2% score, CI excludes 50%,
  +14.3 discs average margin. That is the strength claim.
* Learned **ordering** cuts nodes to depth 8 to **31%** of the classic
  heuristic's — the same strength for ~2.6x less search (928k vs 2,436k nodes
  per game). Against an equal-cost hand-tuned ordering over the same features
  it is **level**: 2,795,539 vs 2,807,454 nodes at depth 8, and 37.0% vs 37.2%
  top-1. On three independent 40-position benchmark sets the difference stays
  within 1.3% at both depths and flips sign, so the honest statement is "the same search cost",
  not "better". That is only true because the fit is **anchored** to the hand
  weights (see below): a free ListNet fit costs 23% more nodes.
* Ordering does not change playing strength at a fixed depth (46.9% vs the
  baseline, i.e. 50% within 2 SE). It only changes how much work it takes to
  get there.
* The last match row compares against *hand-picked* weights over the same
  features, which are not tuned; it shows the learned weights are far better
  than an arbitrary hand setting, not that they beat careful hand-tuning.

---

## Does it work? (`strategy_check`)

The numbers above are evidence; this turns them into a **verdict** with fixed
thresholds, so a regression cannot hide in a table:

```bash
python scripts/strategy_check.py            # stored results + fresh evidence (~25 s)
python scripts/strategy_check.py --no-live  # only results/results.json (~0 s)
```

It writes `results/strategy_check.md`, `results/strategy_check.json` and
`results/dashboard.html` (a standalone page, no server), prints a scorecard and
exits **0 only if every criterion passes** — CI can gate on it.

| criterion | threshold |
|---|---|
| Learned evaluation is stronger | score >= 55% and 95% CI low > 50% |
| Learned ordering saves search | learned <= 40% of classic nodes at depth 8 |
| Learned ordering matches hand-tuning | learned <= 105% of hand-tuned nodes at depth 8 |
| Ordering does not change strength | \|score - 50%\| <= 2 SE |
| Ordering advantage holds on fresh positions | same node thresholds on a seed never used for training or the benchmark |
| Strength advantage holds on fresh games | >= 55% on 160 games with a fresh seed |

The live rows are the point: they re-measure on positions and games the
pipeline never saw, so a result that only exists on the published benchmark
fails the check. `tests/test_strategy.py` guards the logic (a broken claim must
fail, an out-of-sample failure must be named as one) and asserts the shipped
results still pass.

---

## Tuning (is a better score available?)

`python scripts/tune.py` screens evaluation variants with 600 games at depth 4
on a seed the pipeline never uses, then confirms the best two with 400 games at
depth 6 on a second fresh seed. A candidate is called better only when it beats
the current model by more than **2 combined standard errors**.

Multipliers below are relative to the **current** `EVAL_PRIOR`; `x2` is the value
that was the default before this tuning round. Measured on this machine (screen
seed 7777, confirmation seed 8888):

| candidate | depth-4 screen | depth-6 confirmation | verdict |
|---|---|---|---|
| prior x2 (the previous default) | 57.9% | 59.4% ±1.6% | baseline |
| **prior x1 (current default)** | **66.0%** | **66.5% ±1.5%** | **+7.1 ±2.2 points** |
| prior x4 | 52.8% | - | dropped at screening |
| prior x8 | 54.5% | - | dropped at screening |
| win/loss/draw target | 50.2% | - | dropped at screening |
| drop the first 8 empties | 59.9% | - | dropped at screening |
| prior x4 + win target | 45.4% | - | dropped at screening |

Two things came out of it. The anchor was twice too strong: halving `EVAL_PRIOR`
is worth **+7.1 points** of match score, and the regenerated results above use
that value. And training on the bare result instead of the margin loses ~9
points — the margin carries signal the win/loss label throws away.

---

## Requirements

* Python 3.9+ and `numpy` (`pip install -r requirements.txt`)
* A C compiler: `gcc`, `cc` or `clang` (GCC/MinGW/MSVC-clang all fine).
  On Debian/Ubuntu: `apt install build-essential`.

No GPU, no network access, no dataset downloads. A GPU would not speed this up
anyway: on the published run (329 s) 290 s is the C engine playing matches,
14 s is self-play data and 16 s is fitting two 12-number linear models.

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
python tests/test_strategy.py   # scorecard logic + shipped claims (<1 s)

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
| 4 | fit the ordering: ListNet (temperature softmax) on those move rankings, **anchored to the hand-built weights** |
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

**Both fits are anchored, and that is what makes them competitive.** The
evaluation is pinned to the classic heuristic (below). The ordering has the
same failure mode in the opposite direction: a free ListNet fit learns a
ranking that costs 23% **more** nodes than the hand-tuned model, even though it
is trained on exact search values. Starting the same fit from the hand-built
weights and letting the data learn corrections removes that gap — the learned
weights still end up 33% away from the hand ones in norm, yet the search cost
is identical (2.796M vs 2.807M nodes at depth 8). `--ord-anchor 0` disables the
anchor and reproduces the free fit.

**Why the evaluation is regularised towards the classic heuristic.** A free
logistic fit on game outcomes predicts the winner well but plays *badly*
(≈17% against the baseline): it trades mobility — the strongest Othello
feature — against features the search already exploits, ending with a
mobility:corner ratio of 1:49 instead of the healthy ~1:19. Anchoring the
three core weights and letting the data learn only the corrections (per-feature
prior strength `EVAL_PRIOR` in `othello/train.py`) fixes this: the fit moves the
corner:mobility ratio to ~1:28, adds a small quadratic mobility term, and wins
66.2% against the baseline. `tests/test_pipeline.py` fails if that regresses.
The prior itself is a tuned hyperparameter, not a fixed truth: `scripts/tune.py`
found the first published value was twice too strong (see "Tuning" below).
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
* The ordering fit is anchored by default (`--ord-anchor 0.05`); `--ord-anchor 0`
  reproduces the free-fit numbers quoted in the limitations.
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
othello/strategy.py       pass/fail criteria, Markdown scorecard, HTML dashboard
scripts/strategy_check.py re-measures on unseen positions/games, exit code 0/1
othello/pyref.py          independent pure-Python rules/eval/search (verification)
scripts/run_pipeline.py   the experiment described above (writes the scorecard too)
scripts/tune.py           two-stage evaluation tuning, 2-SE acceptance rule
tests/verify.py           perft, movegen, feature and search cross-checks
tests/test_pipeline.py    end-to-end regression (loadable weights, eval ≥ baseline)
othello_colab.ipynb       CPU-only Colab walkthrough
```

## Limitations

* The learned evaluation wins clearly but is *close to* the classic heuristic
  it is anchored to — this is a refinement of a known-good shape, not a
  from-scratch rediscovery, and the prior strength is a tuned hyperparameter.
* The learned ordering does not beat careful hand-tuning; it matches it (level
  within measurement error at depths 6 and 8) and beats the cheap heuristic by
  a wide margin — but only with the anchor. Without it the free fit needs ~23%
  more nodes, which is the more interesting failure: exact depth-4 labels do
  not rediscover good ordering weights from scratch.
* More data did not buy better ordering weights: tripling the ordering set
  (8000 → 24000 positions) left depth-8 nodes at 3.46M → 3.48M, i.e. inside the
  noise. The label depth and the anchor matter more than volume here.
* Training data comes from depth-4 self-play, so the evaluation never sees the
  tactics of deeper search. Distilling a deeper teacher is the obvious next
  step.
* Matches use random 4-ply openings; they measure strength, not opening theory.
