"""Learning the two heuristic components from self-play data.

1. EVALUATION  -> logistic regression on (position features) -> game margin.
   Target t = 0.5 + 0.5 * margin/64 is the smoothed "side to move wins" label.
   One weight vector per phase bucket; Newton/IRLS, ~20 iterations.

2. MOVE ORDERING -> listwise ranking (ListNet) on (move features) -> exact
   depth-d search value of that move.  Temperature-scaled softmax targets.
   Adam, a few hundred full-batch steps.

Both models are linear, so the result is a plain float vector the C engine can
consume: nothing but numpy is needed for training.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .engine import Engine

EV_NAMES = ["piece", "mobility", "mobility_sq", "corner", "corner_access",
            "x_risk", "c_risk", "frontier", "stable", "edge", "potential",
            "center"]
OR_NAMES = ["flips", "own_mobility", "opp_mobility", "corner", "gives_corner",
            "x_square", "c_square", "edge", "own_stability", "own_frontier",
            "opp_stability", "bias"]

# The classic hand heuristic, expressed in the evaluation feature basis.  A free
# fit on game outcomes trades mobility away against features the search already
# sees, which loses ~80% of its games; anchoring the fit here and letting the
# data supply only *corrections* is what makes the learned evaluation win.
CLASSIC_EVAL_W = np.array([2.0, 8.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                           0.0, 0.0, 0.0])
# Per-feature pull towards CLASSIC_EVAL_W, in raw evaluation points: the core
# (piece/mobility/corner) is pinned, the auxiliary features are free to be
# learned.  Chosen by held-out matches; see README "Tuning".  This is half the
# pull used in the first published run, which cost ~7 points of match score
# (59.4% -> 66.5% over 400 depth-6 games on a fresh seed, +7.1 +-2.2 points).
EVAL_PRIOR = np.array([0.25, 0.25, 0.025, 0.25, 0.025, 0.025, 0.025, 0.025,
                       0.025, 0.025, 0.025, 0.025])

_REV = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint64)


def mirror(P: int, O: int) -> tuple[int, int]:
    """Reflect the board horizontally (a legal symmetry)."""
    def m(b: int) -> int:
        out = 0
        for r in range(8):
            byte = (b >> (8 * r)) & 0xFF
            out |= int(_REV[byte]) << (8 * r)
        return out
    return m(P), m(O)


def read_eval_data(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P, O, diff, empt = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            a, b, c, d = line.split()
            P.append(int(a)); O.append(int(b)); diff.append(int(c)); empt.append(int(d))
    return (np.array(P, dtype=np.uint64), np.array(O, dtype=np.uint64),
            np.array(diff, dtype=np.float64), np.array(empt, dtype=np.int64))


def bucket_of(empties: np.ndarray | int) -> np.ndarray:
    e = np.asarray(empties)
    return np.where(e >= 44, 0, np.where(e >= 20, 1, 2))


def position_matrix(e: Engine, P: np.ndarray, O: np.ndarray,
                    augment_mirror: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix + a column of empty counts, computed by the engine itself
    so training sees exactly the features the search will see."""
    X = np.empty((len(P), e.ev_dim), dtype=np.float64)
    emp = np.empty(len(P), dtype=np.int64)
    for i in range(len(P)):
        X[i] = e.pos_features(int(P[i]), int(O[i]))
        emp[i] = 60 - bin(int(P[i]) | int(O[i])).count("1")
    if augment_mirror:
        Xm = np.empty_like(X)
        for i in range(len(P)):
            mp, mo = mirror(int(P[i]), int(O[i]))
            Xm[i] = e.pos_features(mp, mo)
        X = np.concatenate([X, Xm], axis=0)
        emp = np.concatenate([emp, emp], axis=0)
    return X, emp


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit_logistic(X: np.ndarray, t: np.ndarray, lam: float = 1e-3,
                 iters: int = 30, w_prior: np.ndarray | None = None,
                 prior: float | np.ndarray = 0.0) -> np.ndarray:
    """Newton / IRLS for a binary soft-target logistic regression.

    `w_prior` + `prior` add a quadratic pull towards a known-good weight
    vector, so the data only has to learn *corrections* to it.  This matters a
    lot here: a free fit happily trades away mobility (the strongest Othello
    feature) against features the search can already see, and a static eval
    that under-weights mobility plays badly even though it predicts outcomes
    better in isolation.
    """
    n, d = X.shape
    w = np.zeros(d) if w_prior is None else np.array(w_prior, dtype=float)
    pr = np.asarray(prior, dtype=float)
    if pr.ndim == 0:
        pr = np.full(d, float(pr))
    pr = pr.reshape(-1)

    def objective(wv: np.ndarray) -> float:
        p = _sigmoid(X @ wv)
        ce = -np.mean(t * np.log(p + 1e-12) + (1 - t) * np.log(1 - p + 1e-12))
        reg = lam * float(wv @ wv)
        if w_prior is not None:
            diff = wv - w_prior
            reg += float(np.sum(pr * diff * diff))
        return ce + reg

    f_cur = objective(w)
    for _ in range(iters):
        p = _sigmoid(X @ w)
        g = X.T @ (p - t) / n + 2 * lam * w
        if w_prior is not None:
            g = g + 2 * pr * (w - w_prior)
        wts = p * (1 - p) + 1e-6
        H = (X * wts[:, None]).T @ X / n + 2 * lam * np.eye(d)
        if w_prior is not None:
            H = H + np.diag(2 * pr)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        # backtracking line search: Newton can overshoot badly when the prior is
        # strong and a few features dominate the Hessian
        alpha, improved = 1.0, False
        for _ls in range(30):
            cand = w - alpha * step
            f_new = objective(cand)
            if f_new <= f_cur - 1e-4 * alpha * float(g @ step):
                w, f_cur, improved = cand, f_new, True
                break
            alpha *= 0.5
        if not improved or np.max(np.abs(alpha * step)) < 1e-9:
            break
    return w


def train_eval(path: str | Path, e: Engine | None = None, lam: float = 3e-3,
               target_std: float = 150.0, augment_mirror: bool = True,
               target: str = "margin", min_empties: int = 0,
               prior_w: np.ndarray | None = None,
               prior: float | np.ndarray | None = None,
               verbose: bool = True) -> tuple[np.ndarray, dict]:
    """Fit EV_W.

    `target` is either the disc margin (soft 0..1) or the bare win/draw/loss
    result.  `prior_w`/`prior` regularise towards a known-good weight vector:
    by default towards the classic heuristic with the core features pinned and
    the auxiliary features free, so training learns only corrections.
    """
    e = e or Engine()
    if prior_w is None:
        prior_w = CLASSIC_EVAL_W
    if prior is None:
        prior = EVAL_PRIOR
    P, O, diff, empt = read_eval_data(path)
    X, emp = position_matrix(e, P, O, augment_mirror)
    diff2 = np.concatenate([diff, diff]) if augment_mirror else diff
    if target == "win":
        t_all = np.where(diff2 > 0, 1.0, np.where(diff2 < 0, 0.0, 0.5))
    else:
        t_all = 0.5 + 0.5 * diff2 / 64.0
    if min_empties > 0:
        keep = emp >= min_empties
        X, t_all, emp = X[keep], t_all[keep], emp[keep]

    # standardise feature columns (the model has no intercept: the evaluation
    # must stay zero-sum, so a constant term is not allowed)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Xs = (X - mu) / sd

    b_all = bucket_of(emp)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xs))
    cut = int(0.9 * len(idx))
    tr, va = idx[:cut], idx[cut:]

    W = np.zeros((e.ev_buckets, e.ev_dim))
    stats = {}
    prior_vec = None
    prior_str = None
    if prior_w is not None:
        prior_vec = np.asarray(prior_w, dtype=float).reshape(-1) * sd
        # `prior` is expressed per *raw* weight; convert to the standardised
        # space the Newton step works in (penalty gamma_raw / sd^2).
        prior_str = np.asarray(prior, dtype=float).reshape(-1) / (sd * sd)
    for b in range(e.ev_buckets):
        m_tr = b_all[tr] == b
        m_va = b_all[va] == b
        w = fit_logistic(Xs[tr][m_tr], t_all[tr][m_tr], lam=lam,
                         w_prior=prior_vec, prior=prior_str if prior_str is not None else 0.0)
        W[b] = w / sd
        if m_va.sum() > 0:
            # The evaluation is a *ranking* function: the prior fixes its scale
            # in raw evaluation points, so a probability loss would be
            # meaningless.  Rank correlation is the honest held-out metric.
            z = Xs[va][m_va] @ w
            stats[f"bucket{b}_val_spearman"] = spearman(z, t_all[va][m_va])
            stats[f"bucket{b}_val_n"] = int(m_va.sum())
        stats[f"bucket{b}_n"] = int(m_tr.sum())

    # scale all weights so the heuristic eval has a sane magnitude
    score = np.empty(len(Xs))
    for b in range(e.ev_buckets):
        mb = b_all == b
        score[mb] = Xs[mb] @ (W[b] * sd)
    s = float(np.std(score))
    scale = target_std / s if s > 1e-9 else 1.0
    W = W * scale
    stats["raw_std"] = s
    stats["scale"] = scale
    stats["n_positions"] = int(len(P))

    if verbose:
        print(f"  eval model: {len(Xs)} samples (mirror-augmented), "
              f"scale x{scale:.3g}")
        for b in range(e.ev_buckets):
            k = f"bucket{b}_val_spearman"
            if k in stats:
                print(f"    bucket {b}: n={stats[f'bucket{b}_n']:>6} "
                      f"held-out spearman {stats[k]:+.3f}")
    return W, stats


def read_ord_data(path: str | Path):
    """Return (features [N,D], values [N], group ids [N], bucket ids [N])."""
    X, v, g, b = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            g.append(int(parts[0]))
            b.append(int(parts[1]))
            v.append(float(parts[2]))
            X.append([float(x) for x in parts[3:]])
    return (np.array(X, dtype=np.float64), np.array(v, dtype=np.float64),
            np.array(g, dtype=np.int64), np.array(b, dtype=np.int64))


def _group_pad(X, v, g, b):
    """Pack ragged per-position move lists into (G, max_moves, D) + mask."""
    order = np.argsort(g, kind="stable")
    X, v, g, b = X[order], v[order], g[order], b[order]
    ids, counts = np.unique(g, return_counts=True)
    maxlen = int(counts.max())
    d = X.shape[1]
    Xp = np.zeros((len(ids), maxlen, d))
    Vp = np.zeros((len(ids), maxlen))
    M = np.zeros((len(ids), maxlen), dtype=bool)
    bg = np.zeros(len(ids), dtype=np.int64)
    p = 0
    for k, c in enumerate(counts):
        c = int(c)
        Xp[k, :c] = X[p:p + c]
        Vp[k, :c] = v[p:p + c]
        M[k, :c] = True
        bg[k] = b[p]
        p += c
    return Xp, Vp, M, bg


def train_order(path: str | Path, e: Engine | None = None, epochs: int = 400,
                lr: float = 0.05, lam: float = 1e-4, tau: float = 100.0,
                prior_w: np.ndarray | None = None, prior: float = 0.0,
                verbose: bool = True) -> tuple[np.ndarray, dict]:
    """ListNet: learn a scoring function whose softmax matches the softmax of the
    exact depth-d values of the moves.

    `prior_w` (raw engine scale) + `prior` start the fit at those weights and
    pull it back, so the data only learns corrections -- the same trick that
    makes the anchored evaluation work.  Without it the fit starts at zero.
    """
    e = e or Engine()
    X, v, g, b = read_ord_data(path)
    Xp, Vp, M, bg = _group_pad(X, v, g, b)

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Xs = (Xp - mu) / sd

    d = X.shape[1]
    anchor = None
    prior_str = None
    if prior_w is not None:
        pw = np.asarray(prior_w, dtype=float)
        anchor = pw * sd if pw.ndim == 2 else pw * sd          # raw -> standardised
        prior_str = np.asarray(prior, dtype=float) / (sd * sd)
        if prior_str.ndim == 0:
            prior_str = np.full(d, float(prior_str))
        W = (anchor.copy() if anchor.ndim == 2
             else np.repeat(anchor[None, :], e.or_buckets, axis=0))
        anchor_b = W.copy()
    else:
        W = np.zeros((e.or_buckets, d))
        anchor_b = None
    m_adam = np.zeros_like(W)
    v_adam = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    masked_small = -1e9

    for it in range(1, epochs + 1):
        S = np.einsum("gmd,gd->gm", Xs, W[bg]) / tau
        Ps = Vp / tau
        Ps = np.where(M, Ps, masked_small)
        Ps = np.exp(Ps - Ps.max(axis=1, keepdims=True)) * M
        Ps = Ps / Ps.sum(axis=1, keepdims=True)
        S = np.where(M, S, masked_small)
        Qs = np.exp(S - S.max(axis=1, keepdims=True)) * M
        Qs = Qs / Qs.sum(axis=1, keepdims=True)

        G = (Qs - Ps) / tau                     # (G, m); 0 on padded slots
        grad = np.zeros_like(W)
        for bk in range(e.or_buckets):
            sel = bg == bk
            if not sel.any():
                continue
            grad[bk] = np.einsum("gmd,gm->d", Xs[sel], G[sel]) / int(sel.sum())
            grad[bk] += 2 * lam * W[bk]
            if anchor_b is not None:
                grad[bk] += 2 * prior_str * (W[bk] - anchor_b[bk])

        m_adam = b1 * m_adam + (1 - b1) * grad
        v_adam = b2 * v_adam + (1 - b2) * grad * grad
        mh = m_adam / (1 - b1 ** it)
        vh = v_adam / (1 - b2 ** it)
        W -= lr * mh / (np.sqrt(vh) + eps)

    # un-standardise back to the raw feature scale used by the C engine
    W = W / sd
    # normalise the overall magnitude (ranking is scale invariant, but keep the
    # weights comparable to the hand-built ones for readability)
    nz = np.std(W[:, :-1])
    if nz > 1e-12:
        W = W * (25.0 / nz)
    stats = dict(n_moves=int(len(X)), n_positions=int(len(bg)), epochs=epochs)
    if verbose:
        print(f"  ordering model: {stats['n_positions']} positions, "
              f"{stats['n_moves']} labelled moves, {epochs} epochs")
    return W, stats


# ------------------------------------------------------------------ io ---
def save_weights(path: str | Path, ev: np.ndarray | None = None,
                 order: np.ndarray | None = None, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta or {}}
    if ev is not None:
        data["eval"] = np.asarray(ev).tolist()
        data["eval_names"] = EV_NAMES
    if order is not None:
        data["order"] = np.asarray(order).tolist()
        data["order_names"] = OR_NAMES
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_weights(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"meta": d.get("meta", {})}
    if "eval" in d:
        out["eval"] = np.array(d["eval"], dtype=np.float64)
    if "order" in d:
        out["order"] = np.array(d["order"], dtype=np.float64)
    return out


def ordering_metrics(path: str | Path, W: np.ndarray, e: Engine | None = None,
                     max_positions: int = 4000) -> dict:
    """How well do these weights rank the moves the way exact search does?

    For every held-out position we sort the legal moves by the model score and
    compare with the sorting induced by the exact depth-d values.
    """
    e = e or Engine()
    X, v, g, b = read_ord_data(path)
    ids = np.unique(g)
    if len(ids) > max_positions:
        keep = set(np.random.default_rng(7).choice(ids, max_positions, replace=False).tolist())
    else:
        keep = set(ids.tolist())

    top1 = top3 = n = 0
    rank_of_best = 0.0
    spear = []
    order = np.argsort(g, kind="stable")
    X, v, g, b = X[order], v[order], g[order], b[order]
    bounds = np.searchsorted(g, ids)
    bounds = np.append(bounds, len(g))
    for k, pid in enumerate(ids):
        if int(pid) not in keep:
            continue
        s, ee = bounds[k], bounds[k + 1]
        if ee - s < 2:
            continue
        sc = X[s:ee] @ W[b[s]]
        val = v[s:ee]
        best_true = int(np.argmax(val))
        perm = np.argsort(-sc, kind="stable")
        rank = int(np.where(perm == best_true)[0][0])
        top1 += int(rank == 0)
        top3 += int(rank < 3)
        rank_of_best += rank
        n += 1
        if ee - s >= 3:
            spear.append(spearman(sc, val))
    return dict(positions=n, top1=top1 / max(n, 1), top3=top3 / max(n, 1),
                mean_rank_of_best=rank_of_best / max(n, 1),
                spearman=float(np.mean(spear)) if spear else 0.0)


def eval_metrics(path: str | Path, ev_w: np.ndarray | None, e: Engine | None = None,
                 eval_mode: int = 1, max_rows: int = 40000) -> dict:
    """Rank correlation between the heuristic eval and the final game margin."""
    e = e or Engine()
    P, O, diff, empt = read_eval_data(path)
    if len(P) > max_rows:
        sel = np.random.default_rng(3).choice(len(P), max_rows, replace=False)
        P, O, diff, empt = P[sel], O[sel], diff[sel], empt[sel]
    if eval_mode == 1 and ev_w is not None:
        e.set_eval_weights(ev_w)
    scores = np.array([e.eval_pos(int(P[i]), int(O[i]), eval_mode) for i in range(len(P))],
                      dtype=np.float64)
    m = diff != 0
    return dict(n=int(m.sum()), spearman=spearman(scores[m], diff[m]),
                sign_accuracy=float(np.mean(np.sign(scores[m]) == np.sign(diff[m]))))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else 0.0
