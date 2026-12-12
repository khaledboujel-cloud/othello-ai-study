"""ctypes bindings for the compiled Othello engine (src/engine.c).

The C library is the fast path: search, self-play and dataset generation all
happen there.  A pure-Python mirror of the rules lives in `pyref.py` and is
used for correctness cross-checks and as a slow fallback.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = ROOT / "lib"

START_BLACK = 0x0000000810000000
START_WHITE = 0x0000001008000000

NOMOVE = 99


def lib_name() -> str:
    if sys.platform.startswith("win"):
        return "othello.dll"
    if sys.platform == "darwin":
        return "libothello.dylib"
    return "libothello.so"


class OtCfg(ctypes.Structure):
    _fields_ = [
        ("depth", ctypes.c_int),
        ("eval_mode", ctypes.c_int),
        ("ord_mode", ctypes.c_int),
        ("use_tt", ctypes.c_int),
        ("use_pvs", ctypes.c_int),
        ("solve_empties", ctypes.c_int),
        ("noise", ctypes.c_int),
        ("tt_bits", ctypes.c_int),
    ]

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (f"OtCfg(depth={self.depth}, eval={self.eval_mode}, ord={self.ord_mode}, "
                f"tt={self.use_tt}, pvs={self.use_pvs}, solve={self.solve_empties}, "
                f"noise={self.noise})")


class OtResult(ctypes.Structure):
    _fields_ = [
        ("best", ctypes.c_int),
        ("score", ctypes.c_int),
        ("nodes", ctypes.c_longlong),
        ("time_ms", ctypes.c_double),
        ("pv_len", ctypes.c_int),
        ("pv", ctypes.c_int * 64),
        ("root_moves", ctypes.c_int),
    ]


class OtGame(ctypes.Structure):
    _fields_ = [
        ("diff", ctypes.c_int),
        ("nodes_a", ctypes.c_longlong),
        ("nodes_b", ctypes.c_longlong),
        ("time_a_ms", ctypes.c_double),
        ("time_b_ms", ctypes.c_double),
        ("moves", ctypes.c_int),
    ]


def make_cfg(depth=4, eval_mode=0, ord_mode=0, use_tt=1, use_pvs=1,
             solve_empties=10, noise=0, tt_bits=20) -> OtCfg:
    return OtCfg(depth, eval_mode, ord_mode, use_tt, use_pvs,
                 solve_empties, noise, tt_bits)


def cfg_dict(cfg) -> dict:
    """Accept an OtCfg or a dict (multiprocessing friendly)."""
    if isinstance(cfg, dict):
        return dict(depth=cfg.get("depth", 4), eval_mode=cfg.get("eval_mode", 0),
                    ord_mode=cfg.get("ord_mode", 0), use_tt=cfg.get("use_tt", 1),
                    use_pvs=cfg.get("use_pvs", 1),
                    solve_empties=cfg.get("solve_empties", 10),
                    noise=cfg.get("noise", 0), tt_bits=cfg.get("tt_bits", 20))
    return dict(depth=cfg.depth, eval_mode=cfg.eval_mode, ord_mode=cfg.ord_mode,
                use_tt=cfg.use_tt, use_pvs=cfg.use_pvs,
                solve_empties=cfg.solve_empties, noise=cfg.noise,
                tt_bits=cfg.tt_bits)


def to_cfg(d) -> OtCfg:
    return OtCfg(**cfg_dict(d))


class Engine:
    """Thin, safe wrapper around the C library."""

    def __init__(self, path: Path | None = None):
        if path is None:
            path = LIB_DIR / lib_name()
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found - run `python build.py` first "
                "(or use the pure-Python fallback in othello.pyref)."
            )
        self.path = path
        self.lib = ctypes.CDLL(str(path))
        self._bind()
        dims = (ctypes.c_int * 4)()
        self.lib.ot_get_dims(dims)
        self.ev_dim, self.ev_buckets, self.or_dim, self.or_buckets = dims[:]
        self.ev_weights: np.ndarray | None = None
        self.or_weights: np.ndarray | None = None

    # ------------------------------------------------------------------
    def _bind(self):
        L = self.lib
        i, ll, d = ctypes.c_int, ctypes.c_longlong, ctypes.c_double
        L.ot_version.restype = ctypes.c_char_p
        L.ot_get_dims.argtypes = [ctypes.POINTER(i)]
        L.ot_set_eval_weights.argtypes = [ctypes.POINTER(d), i]
        L.ot_set_ord_weights.argtypes = [ctypes.POINTER(d), i]
        L.ot_set_eval_weights_alt.argtypes = [ctypes.POINTER(d), i]
        L.ot_set_ord_weights_alt.argtypes = [ctypes.POINTER(d), i]
        L.ot_get_eval_weights.argtypes = [ctypes.POINTER(d), i]
        L.ot_get_ord_weights.argtypes = [ctypes.POINTER(d), i]
        L.ot_legal_moves.argtypes = [ctypes.c_uint64, ctypes.c_uint64,
                                     ctypes.POINTER(i), i]
        L.ot_legal_moves.restype = i
        L.ot_legal_count.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        L.ot_legal_count.restype = i
        L.ot_apply.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i,
                               ctypes.POINTER(ctypes.c_uint64),
                               ctypes.POINTER(ctypes.c_uint64)]
        L.ot_apply.restype = i
        L.ot_flips.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i]
        L.ot_flips.restype = i
        L.ot_perft.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i]
        L.ot_perft.restype = ll
        L.ot_move_features.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i,
                                       ctypes.POINTER(d)]
        L.ot_pos_features.argtypes = [ctypes.c_uint64, ctypes.c_uint64,
                                      ctypes.POINTER(d)]
        L.ot_eval.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i]
        L.ot_eval.restype = i
        L.ot_search.argtypes = [ctypes.c_uint64, ctypes.c_uint64,
                                ctypes.POINTER(OtCfg), d, ctypes.POINTER(OtResult)]
        L.ot_search_fixed.argtypes = [ctypes.c_uint64, ctypes.c_uint64,
                                      ctypes.POINTER(OtCfg), ctypes.POINTER(OtResult)]
        L.ot_root_scores.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i, i, i,
                                     ctypes.POINTER(i), ctypes.POINTER(d), i]
        L.ot_root_scores.restype = i
        L.ot_play_game.argtypes = [ctypes.POINTER(OtCfg), ctypes.POINTER(OtCfg),
                                   ctypes.c_uint64, i, ctypes.POINTER(OtGame)]
        L.ot_gen_eval_data.argtypes = [i, ctypes.POINTER(OtCfg), ctypes.c_uint64,
                                       i, i, ctypes.c_char_p]
        L.ot_gen_eval_data.restype = ll
        L.ot_gen_ord_data.argtypes = [i, i, i, ctypes.POINTER(OtCfg),
                                      ctypes.c_uint64, i, ctypes.c_char_p]
        L.ot_gen_ord_data.restype = ll
        L.ot_nodes_to_depth.argtypes = [ctypes.c_uint64, ctypes.c_uint64, i, i, i,
                                        i, i, i, ctypes.POINTER(d), ctypes.POINTER(i)]
        L.ot_nodes_to_depth.restype = ll
        L.ot_board_string.argtypes = [ctypes.c_uint64, ctypes.c_uint64,
                                      ctypes.c_char_p, i]
        L.ot_reset_weights.argtypes = []
        L.ot_tt_clear.argtypes = []

    # -------------------------------------------------------- weights ---
    def set_eval_weights(self, w: np.ndarray, alt: bool = False):
        w = np.ascontiguousarray(w, dtype=np.float64).reshape(-1)
        assert w.size == self.ev_dim * self.ev_buckets, (w.size, self.ev_dim)
        fn = self.lib.ot_set_eval_weights_alt if alt else self.lib.ot_set_eval_weights
        fn(w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_int(w.size))
        if not alt:
            self.ev_weights = w.copy()

    def set_ord_weights(self, w: np.ndarray, alt: bool = False):
        w = np.ascontiguousarray(w, dtype=np.float64).reshape(-1)
        assert w.size == self.or_dim * self.or_buckets, (w.size, self.or_dim)
        fn = self.lib.ot_set_ord_weights_alt if alt else self.lib.ot_set_ord_weights
        fn(w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_int(w.size))
        if not alt:
            self.or_weights = w.copy()

    def get_eval_weights(self, mode: int = 1) -> np.ndarray:
        buf = (ctypes.c_double * (self.ev_dim * self.ev_buckets))()
        self.lib.ot_get_eval_weights(buf, ctypes.c_int(mode))
        return np.array(buf[:], dtype=np.float64).reshape(self.ev_buckets, self.ev_dim)

    def get_ord_weights(self, mode: int = 1) -> np.ndarray:
        buf = (ctypes.c_double * (self.or_dim * self.or_buckets))()
        self.lib.ot_get_ord_weights(buf, ctypes.c_int(mode))
        return np.array(buf[:], dtype=np.float64).reshape(self.or_buckets, self.or_dim)

    def reset_weights(self):
        self.lib.ot_reset_weights()
        self.ev_weights = None
        self.or_weights = None

    # ----------------------------------------------------------- utils ---
    def legal_moves(self, P: int, O: int) -> list[int]:
        buf = (ctypes.c_int * 40)()
        n = self.lib.ot_legal_moves(P, O, buf, 40)
        return list(buf[:n])

    def legal_count(self, P: int, O: int) -> int:
        return int(self.lib.ot_legal_count(P, O))

    def apply(self, P: int, O: int, sq: int) -> tuple[int, int] | None:
        a, b = ctypes.c_uint64(), ctypes.c_uint64()
        ok = self.lib.ot_apply(P, O, sq, ctypes.byref(a), ctypes.byref(b))
        return (a.value, b.value) if ok else None

    def perft(self, P: int, O: int, depth: int) -> int:
        return int(self.lib.ot_perft(P, O, depth))

    def eval_pos(self, P: int, O: int, mode: int = 1) -> int:
        return int(self.lib.ot_eval(P, O, mode))

    def pos_features(self, P: int, O: int) -> np.ndarray:
        buf = (ctypes.c_double * self.ev_dim)()
        self.lib.ot_pos_features(P, O, buf)
        return np.array(buf[:], dtype=np.float64)

    def move_features(self, P: int, O: int, sq: int) -> np.ndarray:
        buf = (ctypes.c_double * self.or_dim)()
        self.lib.ot_move_features(P, O, sq, buf)
        return np.array(buf[:], dtype=np.float64)

    def board(self, P: int, O: int) -> str:
        buf = ctypes.create_string_buffer(256)
        self.lib.ot_board_string(P, O, buf, 256)
        return buf.value.decode()

    def tt_clear(self):
        self.lib.ot_tt_clear()

    # ---------------------------------------------------------- search ---
    def search(self, P: int, O: int, cfg, time_limit_ms: float = 0.0) -> dict:
        c = to_cfg(cfg)
        r = OtResult()
        self.lib.ot_search(P, O, ctypes.byref(c), ctypes.c_double(time_limit_ms),
                           ctypes.byref(r))
        return dict(best=int(r.best), score=int(r.score), nodes=int(r.nodes),
                    time_ms=float(r.time_ms), root_moves=int(r.root_moves),
                    pv=list(r.pv[: r.pv_len]))

    def search_fixed(self, P: int, O: int, cfg) -> dict:
        c = to_cfg(cfg)
        r = OtResult()
        self.lib.ot_search_fixed(P, O, ctypes.byref(c), ctypes.byref(r))
        return dict(best=int(r.best), score=int(r.score), nodes=int(r.nodes),
                    time_ms=float(r.time_ms), root_moves=int(r.root_moves))

    def nodes_to_depth(self, P: int, O: int, depth: int, eval_mode: int,
                       ord_mode: int, use_tt: int = 0, use_pvs: int = 1,
                       solve_empties: int = 10) -> dict:
        ms = ctypes.c_double()
        best = ctypes.c_int()
        n = self.lib.ot_nodes_to_depth(P, O, depth, eval_mode, ord_mode,
                                       use_tt, use_pvs, solve_empties,
                                       ctypes.byref(ms), ctypes.byref(best))
        return dict(nodes=int(n), time_ms=float(ms.value), best=int(best.value))

    def root_scores(self, P: int, O: int, depth: int, eval_mode: int = 0,
                    solve_empties: int = 0) -> dict[int, float]:
        sq = (ctypes.c_int * 40)()
        sc = (ctypes.c_double * 40)()
        n = self.lib.ot_root_scores(P, O, depth, eval_mode, solve_empties, sq, sc, 40)
        return {int(sq[i]): float(sc[i]) for i in range(n)}

    # ------------------------------------------------------------ play ---
    def play_game(self, cfg_a, cfg_b, seed: int, random_plies: int = 0) -> dict:
        a, b = to_cfg(cfg_a), to_cfg(cfg_b)
        g = OtGame()
        self.lib.ot_play_game(ctypes.byref(a), ctypes.byref(b),
                              ctypes.c_uint64(seed), ctypes.c_int(random_plies),
                              ctypes.byref(g))
        return dict(diff=int(g.diff), moves=int(g.moves),
                    nodes_a=int(g.nodes_a), nodes_b=int(g.nodes_b),
                    time_a_ms=float(g.time_a_ms), time_b_ms=float(g.time_b_ms))

    # -------------------------------------------------------- datasets ---
    def gen_eval_data(self, path: str, n_games: int, cfg, seed: int,
                      random_plies: int = 4, noise: int = 30) -> int:
        c = to_cfg(cfg)
        n = self.lib.ot_gen_eval_data(ctypes.c_int(n_games), ctypes.byref(c),
                                      ctypes.c_uint64(seed), ctypes.c_int(random_plies),
                                      ctypes.c_int(noise), str(path).encode())
        return int(n)

    def gen_ord_data(self, path: str, n_positions: int, label_depth: int, cfg,
                     seed: int, random_plies: int = 6, label_eval_mode: int = 0) -> int:
        c = to_cfg(cfg)
        n = self.lib.ot_gen_ord_data(ctypes.c_int(n_positions), ctypes.c_int(label_depth),
                                     ctypes.c_int(label_eval_mode), ctypes.byref(c),
                                     ctypes.c_uint64(seed),
                                     ctypes.c_int(random_plies), str(path).encode())
        return int(n)


_ENGINE: Engine | None = None


def get_engine() -> Engine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


# ------------------------------------------------------------- helpers ---
def squares_sorted(bb: list[int]) -> list[int]:
    return sorted(bb)


def sq_name(sq: int) -> str:
    return "abcdefgh"[sq % 8] + str(8 - sq // 8)


def name_sq(s: str) -> int:
    col = "abcdefgh".index(s[0])
    row = 8 - int(s[1])
    return row * 8 + col
