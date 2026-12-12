"""Pure-Python mirror of the C engine: rules, features, evaluation, negamax.

This exists for two reasons:
  * an independent implementation to *verify* the C engine against
    (naive, obviously-correct loops rather than bit tricks);
  * a slow fallback for machines without a C compiler.

It is intentionally written in the most transparent way possible, not for speed.
"""
from __future__ import annotations

FULL = (1 << 64) - 1
START_BLACK = 0x0000000810000000
START_WHITE = 0x0000001008000000

CORNERS = (1 << 0) | (1 << 7) | (1 << 56) | (1 << 63)
XSQ = 0x0042000000004200
CSQ = 0x4281000000008142
EDGES = 0xFF818181818181FF
QUAD = (0xFF00000000000000, 0x00FF000000000000,
        0x000000000000FF00, 0x00000000000000FF)

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def bit(sq: int) -> int:
    return 1 << sq


def popcount(b: int) -> int:
    return bin(b).count("1")


def _rc(sq: int) -> tuple[int, int]:
    return divmod(sq, 8)


def flips_for(P: int, O: int, sq: int) -> int:
    r, c = _rc(sq)
    flips = 0
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        acc = 0
        while 0 <= rr < 8 and 0 <= cc < 8 and (O >> (rr * 8 + cc)) & 1:
            acc |= 1 << (rr * 8 + cc)
            rr += dr
            cc += dc
        if acc and 0 <= rr < 8 and 0 <= cc < 8 and (P >> (rr * 8 + cc)) & 1:
            flips |= acc
    return flips


def legal_moves(P: int, O: int) -> list[int]:
    occ = P | O
    out = []
    for sq in range(64):
        if (occ >> sq) & 1:
            continue
        if flips_for(P, O, sq):
            out.append(sq)
    return out


def moves_bb(P: int, O: int) -> int:
    b = 0
    for sq in legal_moves(P, O):
        b |= bit(sq)
    return b


def apply(P: int, O: int, sq: int) -> tuple[int, int]:
    """Play `sq`; returns the (side-to-move, other) frame for the opponent."""
    fl = flips_for(P, O, sq)
    newP = P | fl | bit(sq)
    newO = O & ~fl & FULL
    return newO, newP


# direction -> (shift, destination mask), mirroring the C engine
_SHIFTS = {
    (0, 1): (1, 0xFEFEFEFEFEFEFEFE),    # right      : dest not col 0
    (0, -1): (-1, 0x7F7F7F7F7F7F7F7F),  # left       : dest not col 7
    (1, 0): (8, FULL),                  # down
    (-1, 0): (-8, 0x00FFFFFFFFFFFFFF),  # up         : dest not row 7
    (1, 1): (9, 0xFEFEFEFEFEFEFEFE),    # down-right : dest not col 0
    (-1, -1): (-9, 0x007F7F7F7F7F7F7F),  # up-left
    (1, -1): (7, 0x7F7F7F7F7F7F7F7F),   # down-left  : dest not col 7
    (-1, 1): (-7, 0x00FEFEFEFEFEFEFEFE),  # up-right
}


def dilate(b: int) -> int:
    r = 0
    for sh, mask in _SHIFTS.values():
        r |= ((b << sh) if sh > 0 else (b >> -sh)) & mask
    return r & FULL


def _edge_stable_counts(P: int, O: int) -> tuple[int, int]:
    """stable discs of both colours along the four edges (corner anchored)."""

    def count(pb: int, ob: int) -> tuple[int, int]:
        def run_left(byte: int) -> int:
            k = 0
            for i in range(8):
                if (byte >> i) & 1:
                    k += 1
                else:
                    break
            return k

        def run_right(byte: int) -> int:
            k = 0
            for i in range(7, -1, -1):
                if (byte >> i) & 1:
                    k += 1
                else:
                    break
            return k
        pl, pr = run_left(pb), run_right(pb)
        sl, sr = run_left(ob), run_right(ob)
        sp = 8 if pl == 8 else pl + pr
        so = 8 if sl == 8 else sl + sr
        return sp, so

    # top / bottom rows
    tb = [(P >> (8 * 0)) & 0xFF, (P >> (8 * 7)) & 0xFF]
    ob = [(O >> (8 * 0)) & 0xFF, (O >> (8 * 7)) & 0xFF]
    # left / right columns
    for col in (0, 7):
        pv = 0
        ov = 0
        for r in range(8):
            pv |= ((P >> (r * 8 + col)) & 1) << r
            ov |= ((O >> (r * 8 + col)) & 1) << r
        tb.append(pv)
        ob.append(ov)
    tp = to = 0
    for i in range(4):
        a, b = count(tb[i], ob[i])
        tp += a
        to += b
    return tp, to


# All evaluation features are antisymmetric: f(P,O) = -f(O,P)
EV_DIM = 12
(EV_PIECE, EV_MOBILITY, EV_MOB_SQ, EV_CORNER, EV_CORNER_ACC,
 EV_XRISK, EV_CRISK, EV_FRONTIER, EV_STABLE, EV_EDGE, EV_POTENTIAL,
 EV_CENTER) = range(12)
CENTER4 = 0x0000001818000000

OR_DIM = 12
(OR_FLIPS, OR_MOB, OR_OPPMOB, OR_CORNER, OR_CORNER_GIVE, OR_XSQ,
 OR_CSQ, OR_EDGE, OR_STAB, OR_FRONTIER, OR_OPPSTAB, OR_BIAS) = range(12)


def pos_features(P: int, O: int) -> list[float]:
    emp = ~(P | O) & FULL
    mym = moves_bb(P, O)
    opm = moves_bb(O, P)
    md = popcount(mym) - popcount(opm)
    nb = dilate(emp)
    sp, so = _edge_stable_counts(P, O)
    f = [0.0] * EV_DIM
    f[EV_PIECE] = float(popcount(P) - popcount(O))
    f[EV_MOBILITY] = float(md)
    f[EV_MOB_SQ] = md * abs(md) / 10.0
    f[EV_CORNER] = float(popcount(P & CORNERS) - popcount(O & CORNERS))
    risk = dilate(emp & CORNERS)
    f[EV_CORNER_ACC] = float(popcount(mym & CORNERS) - popcount(opm & CORNERS))
    f[EV_XRISK] = float(popcount(P & XSQ & risk) - popcount(O & XSQ & risk))
    f[EV_CRISK] = float(popcount(P & CSQ & risk) - popcount(O & CSQ & risk))
    f[EV_FRONTIER] = float(popcount(P & nb) - popcount(O & nb))
    f[EV_CENTER] = float(popcount(P & CENTER4) - popcount(O & CENTER4))
    f[EV_STABLE] = float(sp - so)
    f[EV_EDGE] = float(popcount(P & EDGES) - popcount(O & EDGES))
    f[EV_POTENTIAL] = float(popcount(dilate(O) & emp) - popcount(dilate(P) & emp))
    return f



def move_features(P: int, O: int, sq: int) -> list[float]:
    fl = flips_for(P, O, sq)
    P2 = P | fl | bit(sq)
    O2 = O & ~fl & FULL
    mym = moves_bb(O2, P2)   # opponent's moves in the child
    opm = moves_bb(P2, O2)   # our own next-wave moves
    f = [0.0] * OR_DIM
    f[OR_FLIPS] = float(popcount(fl))
    f[OR_MOB] = float(popcount(opm))
    f[OR_OPPMOB] = float(popcount(mym))
    f[OR_CORNER] = 1.0 if (bit(sq) & CORNERS) else 0.0
    f[OR_CORNER_GIVE] = 1.0 if (mym & CORNERS) else 0.0
    f[OR_XSQ] = 1.0 if (bit(sq) & XSQ) else 0.0
    f[OR_CSQ] = 1.0 if (bit(sq) & CSQ) else 0.0
    f[OR_EDGE] = 1.0 if (bit(sq) & EDGES) else 0.0
    sp, so = _edge_stable_counts(P, O)
    sp2, so2 = _edge_stable_counts(P2, O2)
    f[OR_STAB] = float(sp2 - sp)
    f[OR_OPPSTAB] = float(so2 - so)
    f[OR_FRONTIER] = -float(popcount(P2 & dilate(~(P2 | O2) & FULL)))
    f[OR_BIAS] = 1.0
    return f


def classic_eval(P: int, O: int) -> int:
    mym = popcount(moves_bb(P, O))
    opm = popcount(moves_bb(O, P))
    return ((mym - opm) * 8
            + (popcount(P & CORNERS) - popcount(O & CORNERS)) * 150
            + (popcount(P) - popcount(O)) * 2)


WIN_SC = 1000000


def terminal_score(P: int, O: int) -> int:
    d = popcount(P) - popcount(O)
    if d > 0:
        return WIN_SC + d
    if d < 0:
        return -WIN_SC + d
    return 0


def negamax(P: int, O: int, depth: int, alpha: int, beta: int, passed: bool,
            eval_mode: int = 0, ev_w: list[list[float]] | None = None) -> int:
    emp = ~(P | O) & FULL
    empties = popcount(emp)
    if empties == 0:
        return terminal_score(P, O)
    if depth <= 0:
        if eval_mode == 0:
            return classic_eval(P, O)
        f = pos_features(P, O)
        b = 0 if empties >= 44 else (1 if empties >= 20 else 2)
        return int(round(sum(w * x for w, x in zip(ev_w[b], f))))
    mv = legal_moves(P, O)
    if not mv:
        if passed:
            return terminal_score(P, O)
        return -negamax(O, P, depth, -beta, -alpha, True, eval_mode, ev_w)
    best = -10**9
    for sq in mv:
        nP, nO = apply(P, O, sq)
        s = -negamax(nP, nO, depth - 1, -beta, -alpha, False, eval_mode, ev_w)
        if s > best:
            best = s
        if s > alpha:
            alpha = s
        if alpha >= beta:
            break
    return best


def search_root(P: int, O: int, depth: int, eval_mode: int = 0,
                ev_w=None) -> dict[int, int]:
    out = {}
    for sq in legal_moves(P, O):
        nP, nO = apply(P, O, sq)
        out[sq] = -negamax(nP, nO, depth - 1, -10**9, 10**9, False, eval_mode, ev_w)
    return out


def perft(P: int, O: int, depth: int) -> int:
    """Perft with the published convention: a pass consumes one ply."""
    if depth == 0:
        return 1
    mv = legal_moves(P, O)
    if not mv:
        if not legal_moves(O, P):
            return 1
        return perft(O, P, depth - 1)
    total = 0
    for sq in mv:
        nP, nO = apply(P, O, sq)
        total += perft(nP, nO, depth - 1)
    return total
