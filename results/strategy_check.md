# Strategy check: STRATEGY WORKS

_6/6 criteria passed. Configuration: 4000 eval games, 8000 ordering positions, 400 matches per pairing at depth 6. Generated 2026-12-12 23:06._

| criterion | measured | threshold | result |
|---|---|---|---|
| Learned evaluation is stronger | 66.2% | >= 55% and CI low > 50% | **PASS** |
| Learned ordering saves search vs the cheap baseline | 0.31x | <= 0.40x | **PASS** |
| Learned ordering matches hand-tuning | 1.00x | <= 1.05x | **PASS** |
| Ordering does not change playing strength | 46.9% | |score - 50%| <= 2 SE | **PASS** |
| Ordering advantage holds on fresh positions | 0.33x classic / 1.01x hand | <= 0.40x classic and <= 1.05x hand | **PASS** |
| Strength advantage holds on fresh games | 60.9% | >= 55% | **PASS** |

* **Learned evaluation is stronger** — 260W 130L 10D (66.2% +-1.5%, 95% CI [63%, 69%], avg diff +14.3)
* **Learned ordering saves search vs the cheap baseline** — 2,795,539 vs 9,002,658 nodes at depth 8
* **Learned ordering matches hand-tuning** — 2,795,539 vs 2,807,454 nodes at depth 8
* **Ordering does not change playing strength** — 46.9% +-1.8% vs the baseline at fixed depth (50% expected)
* **Ordering advantage holds on fresh positions** — seed 4242, 40 positions never used for training or the published benchmark: learned 2,565,386 nodes at depth 8
* **Strength advantage holds on fresh games** — 94W 59L 7D over 160 games, seed 4242, depth 4

Thresholds are fixed in `othello/strategy.py`; the live checks use fresh positions and match seeds, so a result that only exists on the published benchmark fails here.
