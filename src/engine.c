/* ============================================================================
 * engine.c  --  Othello (Reversi) bitboard engine with learnable heuristics.
 *
 * Design
 * ------
 * The engine has exactly TWO pluggable, learnable components, each of which is
 * a linear model over a fixed, hand-designed feature vector:
 *
 *   (1) EVALUATION   :  leaf score  =  EV_W[bucket] . pos_features(P, O)
 *       bucket depends on the number of empty squares (phase).
 *
 *   (2) MOVE ORDERING:  score(move) =  OR_W[bucket] . move_features(P, O, mv)
 *       moves are sorted by that score (descending) inside alpha-beta.
 *
 * For both components there are two weight sets:
 *   - "classic"  : hard-coded, hand-tuned baseline (eval_mode/ord_mode == 0)
 *   - "linear"   : weights loaded from disk (eval_mode/ord_mode == 1). The
 *                  driver decides whether it loads a hand-built or a *learned*
 *                  weight vector, so the comparison
 *                     hand-built features+weights  vs  learned weights
 *                  is a clean ablation: identical code path, only W differs.
 *
 * Everything (self-play, labelling, match play) is plain C so a full training
 * run is minutes on a CPU.
 *
 * Board representation: two uint64_t bitboards, bit (row*8+col) with row 0 the
 * top row. P is always the side to move.
 * ==========================================================================*/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(_WIN32)
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT __attribute__((visibility("default")))
#endif

#define MAX_MOVES 40
#define NOMOVE    99
#define INF_SC    1000000000
#define WIN_SC    1000000

/* ------------------------------------------------------------------ bits --- */
static inline int pc(uint64_t b) { return __builtin_popcountll(b); }
static inline int lsb(uint64_t b) { return __builtin_ctzll(b); }

/* ------------------------------------------------------- board geometry --- */
static const uint64_t CORNERS = 0x8100000000000081ULL;
static const uint64_t XSQ     = 0x0042000000004200ULL; /* b2 g2 b7 g7        */
static const uint64_t CSQ     = 0x4281000000008142ULL; /* a2 b1 g1 h2 a7 b8 g8 h7 */
static const uint64_t EDGES   = 0xFF818181818181FFULL;

static const uint64_t QUAD[4] = {
  0xFF00000000000000ULL, /* top-left  4x4 */
  0x00FF000000000000ULL, /* top-right 4x4 */
  0x000000000000FF00ULL, /* bot-left  4x4 */
  0x00000000000000FFULL, /* bot-right 4x4 */
};

/* direction shifts: +1 -1 +8 -8 +9 -9 +7 -7  (index arithmetic) */
static const int DIR_SHIFT[8] = { 1, -1, 8, -8, 9, -9, 7, -7 };
static const uint64_t DIR_MASK[8] = {
  0xFEFEFEFEFEFEFEFEULL, /* +1 : dest not column 0            */
  0x7F7F7F7F7F7F7F7FULL, /* -1 : dest not column 7            */
  0xFFFFFFFFFFFFFFFFULL, /* +8                                */
  0x00FFFFFFFFFFFFFFULL, /* -8 : dest not row 7 (underflow)   */
  0xFEFEFEFEFEFEFEFEULL, /* +9 : dest not column 0            */
  0x007F7F7F7F7F7F7FULL, /* -9 : dest not column 7 nor row 7  */
  0x7F7F7F7F7F7F7F7FULL, /* +7 : dest not column 7            */
  0x00FEFEFEFEFEFEFEFEULL /* -7 : dest not column 0 nor row 7 */
};

static inline uint64_t sh(uint64_t b, int d) {
  int s = DIR_SHIFT[d];
  if (s > 0) return (b << s) & DIR_MASK[d];
  return (b >> (-s)) & DIR_MASK[d];
}

/* Legal moves for side `P` against `O`. */
static inline uint64_t gen_moves(uint64_t P, uint64_t O) {
  uint64_t empty = ~(P | O);
  uint64_t moves = 0;
  for (int d = 0; d < 8; d++) {
    uint64_t cur = sh(P, d) & O;   /* opponent discs adjacent in direction d */
    uint64_t run = 0;
    int guard = 0;
    while (cur && guard++ < 6) {
      run |= cur;
      cur = sh(cur, d) & O;        /* keep propagating inside opponent discs */
    }
    moves |= sh(run, d) & empty;
  }
  return moves & empty;
}

static inline uint64_t flips_for(uint64_t P, uint64_t O, uint64_t sqb) {
  uint64_t flips = 0;
  for (int d = 0; d < 8; d++) {
    uint64_t cur = sh(sqb, d);     /* single bit walking the line */
    uint64_t run = 0;
    int guard = 0;
    while ((cur & O) && guard++ < 7) { run |= cur; cur = sh(cur, d); }
    if (run && (cur & P)) flips |= run;
  }
  return flips;
}

static inline void do_move(uint64_t P, uint64_t O, uint64_t sqb, uint64_t flips,
                           uint64_t *nP, uint64_t *nO) {
  uint64_t np = P | sqb | flips;
  uint64_t no = O & ~flips;
  *nP = no;  /* caller's opponent becomes side to move */
  *nO = np;
}

/* ------------------------------------------------------------ edge db ---- */
/* EDGE_STAB[key] = low nibble: #stable P discs on the edge 0..7 left->right,
                    high nibble: #stable O discs.  A disc is "stable" if it is
   part of a contiguous same-colour run anchored at a corner of that edge.
   (Approximation: it ignores X-square subtleties, standard for fast evals.) */
static uint8_t EDGE_STAB[65536];

static void init_edge_stab(void) {
  for (int p = 0; p < 256; p++) {
    for (int o = 0; o < 256; o++) {
      int sp = 0, so = 0;
      int pl = 0, sl = 0, pr = 0, sr = 0;
      for (int i = 0; i < 8; i++) { if ((p >> i) & 1) pl++; else break; }
      for (int i = 0; i < 8; i++) { if ((o >> i) & 1) sl++; else break; }
      for (int i = 7; i >= 0; i--) { if ((p >> i) & 1) pr++; else break; }
      for (int i = 7; i >= 0; i--) { if ((o >> i) & 1) sr++; else break; }
      sp = (pl == 8) ? 8 : pl + pr;
      so = (sl == 8) ? 8 : sl + sr;
      EDGE_STAB[(p << 8) | o] = (uint8_t)((sp) | (so << 4));
    }
  }
}

static inline int edge_byte_straight(uint64_t b, int k) { return (int)((b >> (8 * k)) & 0xFF); }
static inline int edge_byte_col(uint64_t b, int col) {
  int v = 0;
  for (int r = 0; r < 8; r++) v |= (int)(((b >> (r * 8 + col)) & 1ULL) << r);
  return v;
}

/* count stable discs of both colours over the 4 edges */
static inline void edge_stable(uint64_t P, uint64_t O, int *sp, int *so) {
  int tp = 0, to = 0, u;
  u = EDGE_STAB[(edge_byte_straight(P, 0) << 8) | edge_byte_straight(O, 0)];
  tp += u & 15; to += (u >> 4) & 15;
  u = EDGE_STAB[(edge_byte_straight(P, 7) << 8) | edge_byte_straight(O, 7)];
  tp += u & 15; to += (u >> 4) & 15;
  u = EDGE_STAB[(edge_byte_col(P, 0) << 8) | edge_byte_col(O, 0)];
  tp += u & 15; to += (u >> 4) & 15;
  u = EDGE_STAB[(edge_byte_col(P, 7) << 8) | edge_byte_col(O, 7)];
  tp += u & 15; to += (u >> 4) & 15;
  *sp = tp; *so = to;
}

/* ------------------------------------------------------------- features --- */
/* Every feature below is ANTISYMMETRIC: f(P,O) == -f(O,P).  That makes the
   linear evaluation exactly zero-sum, which is what negamax requires.  (An
   earlier version had parity/empties/bias features that did not flip sign;
   they quietly biased the search and cost ~85% of the games.) */
#define EV_DIM 12
enum {
  EV_PIECE = 0, EV_MOBILITY, EV_MOB_SQ, EV_CORNER, EV_CORNER_ACC,
  EV_XRISK, EV_CRISK, EV_FRONTIER, EV_STABLE, EV_EDGE, EV_POTENTIAL, EV_CENTER
};
static const uint64_t CENTER4 = 0x0000001818000000ULL;
#define EV_BUCKETS 3

#define OR_DIM 12
enum {
  OR_FLIPS = 0, OR_MOB, OR_OPPMOB, OR_CORNER, OR_CORNER_GIVE, OR_XSQ,
  OR_CSQ, OR_EDGE, OR_STAB, OR_FRONTIER, OR_OPPSTAB, OR_BIAS
};
#define OR_BUCKETS 3

/* all eight neighbour directions as plain masks (for dilate) */
static inline uint64_t dilate(uint64_t b) {
  uint64_t r = 0;
  for (int d = 0; d < 8; d++) r |= sh(b, d);
  return r;
}

static inline int bucket_of(int empties) {
  if (empties >= 44) return 0;
  if (empties >= 20) return 1;
  return 2;
}

static void pos_features(uint64_t P, uint64_t O, double *f) {
  uint64_t emp = ~(P | O);
  uint64_t mym = gen_moves(P, O);
  uint64_t opm = gen_moves(O, P);
  uint64_t empty_nb = dilate(emp);
  int myp = pc(P), opp = pc(O);
  int mymob = pc(mym), opmob = pc(opm);
  int md = mymob - opmob;
  int sp, so;

  f[EV_PIECE]      = (double)(myp - opp);
  f[EV_MOBILITY]   = (double)md;
  f[EV_MOB_SQ]     = (double)(md * (md > 0 ? md : -md)) / 10.0;
  f[EV_CORNER]     = (double)(pc(P & CORNERS) - pc(O & CORNERS));

  uint64_t empty_corners = emp & CORNERS;
  uint64_t riskmask = empty_corners ? dilate(empty_corners) : 0;
  f[EV_CORNER_ACC] = (double)(pc(mym & CORNERS) - pc(opm & CORNERS));
  f[EV_XRISK]      = (double)(pc(P & XSQ & riskmask) - pc(O & XSQ & riskmask));
  f[EV_CRISK]      = (double)(pc(P & CSQ & riskmask) - pc(O & CSQ & riskmask));
  f[EV_FRONTIER]   = (double)(pc(P & empty_nb) - pc(O & empty_nb));
  f[EV_CENTER]     = (double)(pc(P & CENTER4) - pc(O & CENTER4));

  edge_stable(P, O, &sp, &so);
  f[EV_STABLE] = (double)(sp - so);
  f[EV_EDGE]   = (double)(pc(P & EDGES) - pc(O & EDGES));
  /* my potential mobility minus the opponent's */
  f[EV_POTENTIAL] = (double)(pc(dilate(O) & emp) - pc(dilate(P) & emp));
}

/* move ordering features for a legal move `sq` */
static void move_features(uint64_t P, uint64_t O, int sq, double *f) {
  uint64_t sqb   = 1ULL << sq;
  uint64_t flips = flips_for(P, O, sqb);
  uint64_t P2 = P | sqb | flips;
  uint64_t O2 = O & ~flips;

  uint64_t mym = gen_moves(O2, P2);   /* opponent to move in the child */
  uint64_t opm = gen_moves(P2, O2);   /* our own next-wave moves        */
  int sp, so, sp2, so2;

  f[OR_FLIPS]   = (double)pc(flips);
  f[OR_MOB]     = (double)pc(opm);
  f[OR_OPPMOB]  = (double)pc(mym);
  f[OR_CORNER]  = (sqb & CORNERS) ? 1.0 : 0.0;
  f[OR_CORNER_GIVE] = (pc(mym & CORNERS) > 0) ? 1.0 : 0.0;
  f[OR_XSQ]     = (sqb & XSQ) ? 1.0 : 0.0;
  f[OR_CSQ]     = (sqb & CSQ) ? 1.0 : 0.0;
  f[OR_EDGE]    = (sqb & EDGES) ? 1.0 : 0.0;

  edge_stable(P, O, &sp, &so);
  edge_stable(P2, O2, &sp2, &so2);
  f[OR_STAB]    = (double)(sp2 - sp);
  f[OR_OPPSTAB] = (double)(so2 - so);
  f[OR_FRONTIER] = -(double)pc(P2 & dilate(~(P2 | O2)));
  f[OR_BIAS]    = 1.0;
}

/* ------------------------------------------------------------------ eval --- */
/* Two linear weight sets per component so that "learned" and "hand-tuned"
   traverse *exactly* the same code and feature computation.  Any difference in
   nodes/sec or nodes-to-depth is then attributable to the weights alone.
     mode 0 : cheap hard-coded baseline (no feature vector computed)
     mode 1 : linear model with W_LEARNED
     mode 2 : linear model with W_HAND (hand-built, same features)            */
static double EV_W[EV_BUCKETS][EV_DIM];      /* mode 1 (learned)   */
static double EV_W_ALT[EV_BUCKETS][EV_DIM];  /* mode 2 (hand)      */
static double OR_W[OR_BUCKETS][OR_DIM];      /* mode 1 (learned)   */
static double OR_W_ALT[OR_BUCKETS][OR_DIM];  /* mode 2 (hand)      */
static int    EV_LOADED = 0, OR_LOADED = 0;

static const double EV_W_HAND[EV_BUCKETS][EV_DIM] = {
  /* piece, mobility, mob+, mob-, corner, corner_acc, x_risk, c_risk,
     frontier, stable, edge, potential */
  { 0.5, 8.0, 0.0, 150.0, 30.0, -55.0, -25.0, -9.0, 45.0, 7.0, -5.0, 4.0 },
  { 0.5, 8.0, 0.0, 150.0, 30.0, -55.0, -25.0, -9.0, 50.0, 7.0, -5.0, 4.0 },
  { 3.0, 5.0, 0.0, 150.0, 20.0, -35.0, -16.0, -6.0, 45.0, 6.0, -3.0, 3.0 },
};

/* hand-built ordering weights (same features, decent classic priorities) */
static const double OR_W_HAND[OR_BUCKETS][OR_DIM] = {
  { 3.0, 6.0, -8.0, 100.0, -50.0, -45.0, -22.0, 8.0, 12.0, 3.0, -10.0, 0.0 },
  { 3.0, 6.0, -8.0, 100.0, -50.0, -45.0, -22.0, 8.0, 12.0, 3.0, -10.0, 0.0 },
  { 3.0, 3.0, -4.0, 100.0, -50.0, -45.0, -22.0, 8.0, 8.0, 1.0, -8.0, 0.0 },
};

static void init_weights(void) {
  memcpy(EV_W, EV_W_HAND, sizeof(EV_W));
  memcpy(OR_W, OR_W_HAND, sizeof(OR_W));
  memcpy(EV_W_ALT, EV_W_HAND, sizeof(EV_W_ALT));
  memcpy(OR_W_ALT, OR_W_HAND, sizeof(OR_W_ALT));
}

/* classic baseline evaluation (mode 0): mobility / corners / parity, the
   textbook simple Othello evaluation. */
static int classic_eval(uint64_t P, uint64_t O) {
  uint64_t mym = gen_moves(P, O), opm = gen_moves(O, P);
  return (pc(mym) - pc(opm)) * 8
       + (pc(P & CORNERS) - pc(O & CORNERS)) * 150
       + (pc(P) - pc(O)) * 2;
}

static inline int clamp_int(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static int eval_linear(uint64_t P, uint64_t O, const double (*W)[EV_DIM]) {
  double f[EV_DIM];
  pos_features(P, O, f);
  int empties = 60 - pc(P | O);
  const double *w = W[bucket_of(empties)];
  double s = 0.0;
  for (int i = 0; i < EV_DIM; i++) s += w[i] * f[i];
  return clamp_int((int)lround(s), -60000, 60000);
}

static inline int evaluate(uint64_t P, uint64_t O, int eval_mode) {
  if (eval_mode == 0) return classic_eval(P, O);
  if (eval_mode == 1) return eval_linear(P, O, (const double(*)[EV_DIM])EV_W);
  return eval_linear(P, O, (const double(*)[EV_DIM])EV_W_ALT);
}

static double ord_score(uint64_t P, uint64_t O, int sq, int ord_mode, int bucket) {
  uint64_t sqb = 1ULL << sq;
  if (ord_mode == 0) {
    uint64_t flips = flips_for(P, O, sqb);
    double s = 0.0;
    if (sqb & CORNERS) s += 100.0;
    else if (sqb & XSQ) s -= 60.0;
    else if (sqb & CSQ) s -= 30.0;
    if (sqb & EDGES) s += 10.0;
    s += pc(flips) * 2.0;
    return s;
  }
  double f[OR_DIM];
  move_features(P, O, sq, f);
  const double *w = (ord_mode == 2) ? OR_W_ALT[bucket] : OR_W[bucket];
  double s = 0.0;
  for (int i = 0; i < OR_DIM; i++) s += w[i] * f[i];
  return s;
}

/* --------------------------------------------------------------------- TT --- */
typedef struct {
  uint64_t key;
  int32_t  value;
  int16_t  depth;
  uint8_t  flag;   /* 0 exact, 1 lower, 2 upper */
  uint8_t  best;
} TTEntry;

static TTEntry *TT = NULL;
static int TT_BITS = 0;
static uint64_t TT_MASK = 0;

/* ensure capacity only: entries stay valid across moves, which is what makes
   iterative deepening inside a game cheap.  Explicit clearing is separate. */
static void tt_alloc(int bits) {
  if (TT && bits == TT_BITS) return;
  if (TT) { free(TT); TT = NULL; }
  TT_BITS = bits;
  TT_MASK = ((uint64_t)1 << bits) - 1;
  TT = (TTEntry *)calloc((size_t)1 << bits, sizeof(TTEntry));
}
static void tt_clear(void) { if (TT) memset(TT, 0, sizeof(TTEntry) * ((size_t)1 << TT_BITS)); }

/* Two engines with different heuristics must never share transposition
   entries, so every configuration gets its own salt mixed into the key.
   (salt_of() is defined after the OtCfg declaration.) */
static uint64_t TT_SALT = 0;
static int WEIGHTS_VER = 0;

static uint64_t Z1[64], Z2[64];
static uint64_t RNG_STATE = 0x9E3779B97F4A7C15ULL;

static inline uint64_t xorshift(void) {
  uint64_t x = RNG_STATE;
  x ^= x << 13; x ^= x >> 7; x ^= x << 17;
  RNG_STATE = x;
  return x;
}
static void init_zobrist(void) {
  RNG_STATE = 0x243F6A8885A308D3ULL;
  for (int i = 0; i < 64; i++) { Z1[i] = xorshift(); Z2[i] = xorshift(); }
}

static inline uint64_t hash_pos(uint64_t P, uint64_t O) {
  uint64_t h = 0, b;
  b = P; while (b) { h ^= Z1[lsb(b)]; b &= b - 1; }
  b = O; while (b) { h ^= Z2[lsb(b)]; b &= b - 1; }
  return h;
}

/* ---------------------------------------------------------------- search --- */
typedef struct {
  int depth;
  int eval_mode;
  int ord_mode;
  int use_tt;
  int use_pvs;
  int solve_empties;
  int noise;        /* per-mille random move probability */
  int tt_bits;
} OtCfg;

static inline uint64_t salt_of(const OtCfg *c) {
  uint64_t h = ((uint64_t)c->eval_mode * 5u + (uint64_t)c->ord_mode * 11u)
               * 0x9E3779B97F4A7C15ULL;
  h ^= ((uint64_t)c->solve_empties * 7u + (uint64_t)c->depth) * 0xC2B2AE3D27D4EB4FULL;
  h ^= (uint64_t)WEIGHTS_VER * 0x165667B19E3779F9ULL;
  return h;
}

typedef struct {
  int       best;
  int       score;
  long long nodes;
  double    time_ms;
  int       pv_len;
  int       pv[64];
  int       root_moves;
} OtResult;

typedef struct {
  long long nodes;
  int       stop;
  double    deadline_ms;
  int       timed_out;
} Ctx;

static double now_ms(void) {
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
}

static int terminal_score(uint64_t P, uint64_t O) {
  int d = pc(P) - pc(O);
  if (d > 0)  return WIN_SC + d;
  if (d < 0)  return -WIN_SC + d;
  return 0;
}

static int negamax(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                   int passed, Ctx *c, const OtCfg *cfg);

/* scored moves for ordering */
typedef struct { int sq; double key; } SMove;

static void sort_moves(SMove *m, int n) {
  for (int i = 1; i < n; i++) {
    SMove v = m[i];
    int j = i - 1;
    while (j >= 0 && m[j].key < v.key) { m[j + 1] = m[j]; j--; }
    m[j + 1] = v;
  }
}

static int negamax(uint64_t P, uint64_t O, int depth, int alpha, int beta,
                   int passed, Ctx *c, const OtCfg *cfg) {
  c->nodes++;
  if ((c->nodes & 4095) == 0 && c->deadline_ms > 0) {
    if (now_ms() > c->deadline_ms) { c->timed_out = 1; }
  }
  if (c->timed_out) return 0;

  uint64_t emp = ~(P | O);
  int empties = pc(emp);
  if (empties == 0) return terminal_score(P, O);
  if (depth <= 0) {
    if (cfg->solve_empties > 0 && empties <= cfg->solve_empties) depth = empties;
    else return evaluate(P, O, cfg->eval_mode);
  }

  uint64_t moves = gen_moves(P, O);
  if (!moves) {
    if (passed) return terminal_score(P, O);
    return -negamax(O, P, depth, -beta, -alpha, 1, c, cfg);
  }

  uint64_t key = 0;
  TTEntry *tte = NULL;
  int tt_best = NOMOVE;
  if (cfg->use_tt && TT) {
    key = hash_pos(P, O) ^ TT_SALT;
    tte = &TT[key & TT_MASK];
    if (tte->key == key) {
      tt_best = tte->best;
      if (tte->depth >= depth) {
        int v = tte->value;
        if (tte->flag == 0) return v;
        if (tte->flag == 1 && v >= beta) return v;
        if (tte->flag == 2 && v <= alpha) return v;
      }
    }
  }

  int alpha0 = alpha;
  int bucket = bucket_of(empties);

  SMove list[MAX_MOVES];
  int n = 0;
  uint64_t mv = moves;
  int nm = pc(moves);
  if (depth >= 2) {
    while (mv) {
      int sq = lsb(mv); mv &= mv - 1;
      list[n].sq = sq;
      list[n].key = ord_score(P, O, sq, cfg->ord_mode, bucket);
      if (sq == tt_best) list[n].key += 1e9;
      n++;
    }
    sort_moves(list, n);
  } else {
    while (mv) { int sq = lsb(mv); mv &= mv - 1; list[n].sq = sq; list[n].key = 0; n++; }
    if (tt_best != NOMOVE) {
      for (int i = 0; i < n; i++) if (list[i].sq == tt_best) {
        SMove t = list[0]; list[0] = list[i]; list[i] = t; break;
      }
    }
  }

  int best = -INF_SC;
  int best_sq = list[0].sq;
  int first = 1;

  for (int i = 0; i < n; i++) {
    int sq = list[i].sq;
    uint64_t sqb = 1ULL << sq;
    uint64_t flips = flips_for(P, O, sqb);
    uint64_t nP, nO;
    do_move(P, O, sqb, flips, &nP, &nO);

    int score;
    if (cfg->use_pvs && !first) {
      score = -negamax(nP, nO, depth - 1, -alpha - 1, -alpha, 0, c, cfg);
      if (score > alpha && score < beta && !c->timed_out)
        score = -negamax(nP, nO, depth - 1, -beta, -alpha, 0, c, cfg);
    } else {
      score = -negamax(nP, nO, depth - 1, -beta, -alpha, 0, c, cfg);
    }
    first = 0;
    if (c->timed_out) break;
    if (score > best) { best = score; best_sq = sq; }
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }

  if (!c->timed_out && cfg->use_tt && tte) {
    if (!tte->key || tte->depth <= depth) {
      tte->key = key;
      tte->value = best;
      tte->depth = (int16_t)depth;
      tte->flag = (best <= alpha0) ? 2 : (best >= beta ? 1 : 0);
      tte->best = (uint8_t)best_sq;
    }
  }
  return best;
}

/* ------------------------------------------------------------------ init --- */
static int INIT_DONE = 0;
static void ot_init(void) {
  if (INIT_DONE) return;
  init_edge_stab();
  init_zobrist();
  init_weights();
  tt_alloc(20);
  INIT_DONE = 1;
}

/* --------------------------------------------------------- exported API --- */
EXPORT const char *ot_version(void) { return "othello-engine-1.0"; }

EXPORT void ot_get_dims(int *out) {
  out[0] = EV_DIM; out[1] = EV_BUCKETS; out[2] = OR_DIM; out[3] = OR_BUCKETS;
}

EXPORT void ot_set_eval_weights(const double *w, int n) {
  if (n != EV_DIM * EV_BUCKETS) return;
  ot_init();  /* never let init_weights() overwrite loaded weights */
  memcpy(EV_W, w, sizeof(double) * n);
  EV_LOADED = 1;
  WEIGHTS_VER++;
}
EXPORT void ot_set_ord_weights(const double *w, int n) {
  if (n != OR_DIM * OR_BUCKETS) return;
  ot_init();
  memcpy(OR_W, w, sizeof(double) * n);
  OR_LOADED = 1;
  WEIGHTS_VER++;
}
EXPORT void ot_set_eval_weights_alt(const double *w, int n) {
  if (n != EV_DIM * EV_BUCKETS) return;
  ot_init();
  memcpy(EV_W_ALT, w, sizeof(double) * n);
  WEIGHTS_VER++;
}
EXPORT void ot_set_ord_weights_alt(const double *w, int n) {
  if (n != OR_DIM * OR_BUCKETS) return;
  ot_init();
  memcpy(OR_W_ALT, w, sizeof(double) * n);
  WEIGHTS_VER++;
}
EXPORT void ot_get_eval_weights(double *out, int mode) {
  ot_init();
  memcpy(out, mode == 2 ? (const void *)EV_W_ALT : (const void *)EV_W,
         sizeof(double) * EV_DIM * EV_BUCKETS);
}
EXPORT void ot_get_ord_weights(double *out, int mode) {
  ot_init();
  memcpy(out, mode == 2 ? (const void *)OR_W_ALT : (const void *)OR_W,
         sizeof(double) * OR_DIM * OR_BUCKETS);
}
EXPORT void ot_reset_weights(void) { init_weights(); EV_LOADED = OR_LOADED = 0; }
EXPORT int  ot_weights_loaded(void) { return (EV_LOADED ? 1 : 0) | (OR_LOADED ? 2 : 0); }

EXPORT int ot_start_black(void) { return (int)0x0000000810000000ULL; }
EXPORT int ot_start_white(void) { return (int)0x0000001008000000ULL; }

EXPORT int ot_legal_count(uint64_t P, uint64_t O) {
  ot_init();
  return pc(gen_moves(P, O));
}

EXPORT int ot_legal_moves(uint64_t P, uint64_t O, int *out, int max) {
  ot_init();
  uint64_t m = gen_moves(P, O);
  int n = 0;
  while (m && n < max) { out[n++] = lsb(m); m &= m - 1; }
  return n;
}

EXPORT int ot_apply(uint64_t P, uint64_t O, int sq, uint64_t *outP, uint64_t *outO) {
  ot_init();
  uint64_t sqb = 1ULL << sq;
  if (!(gen_moves(P, O) & sqb)) return 0;
  uint64_t flips = flips_for(P, O, sqb);
  uint64_t nP, nO;
  do_move(P, O, sqb, flips, &nP, &nO);
  *outP = nP; *outO = nO;
  return 1;
}

EXPORT int ot_flips(uint64_t P, uint64_t O, int sq) {
  return (int)flips_for(P, O, 1ULL << sq);
}

EXPORT long long ot_perft(uint64_t P, uint64_t O, int depth) {
  if (depth == 0) return 1;
  ot_init();
  uint64_t m = gen_moves(P, O);
  if (!m) {
    if (!gen_moves(O, P)) return 1;
    return ot_perft(O, P, depth - 1);
  }
  long long total = 0;
  while (m) {
    int sq = lsb(m); m &= m - 1;
    uint64_t sqb = 1ULL << sq;
    uint64_t nP, nO;
    do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
    total += ot_perft(nP, nO, depth - 1);
  }
  return total;
}

EXPORT void ot_move_features(uint64_t P, uint64_t O, int sq, double *out) {
  ot_init();
  move_features(P, O, sq, out);
}
EXPORT void ot_pos_features(uint64_t P, uint64_t O, double *out) {
  ot_init();
  pos_features(P, O, out);
}
EXPORT int ot_eval(uint64_t P, uint64_t O, int eval_mode) {
  ot_init();
  return evaluate(P, O, eval_mode);
}

static int root_order_cmp(const void *a, const void *b) {
  const SMove *x = (const SMove *)a, *y = (const SMove *)b;
  if (x->key < y->key) return 1;
  if (x->key > y->key) return -1;
  return 0;
}

/* Single full-width pass at a fixed depth (used for node/node-ratio metrics). */
EXPORT void ot_search_fixed(uint64_t P, uint64_t O, const OtCfg *cfg, OtResult *res) {
  ot_init();
  if (cfg->use_tt) tt_alloc(cfg->tt_bits);
  TT_SALT = salt_of(cfg);
  Ctx c = {0, 0, 0.0, 0};
  res->pv_len = 0; res->root_moves = 0;
  double t0 = now_ms();

  uint64_t moves = gen_moves(P, O);
  int n = pc(moves);
  res->root_moves = n;
  if (n == 0) {
    res->best = NOMOVE; res->score = terminal_score(P, O);
    res->nodes = 0; res->time_ms = now_ms() - t0;
    return;
  }
  SMove list[MAX_MOVES];
  int k = 0;
  uint64_t mv = moves;
  int bucket = bucket_of(60 - pc(P | O));
  while (mv) {
    int sq = lsb(mv); mv &= mv - 1;
    list[k].sq = sq;
    list[k].key = ord_score(P, O, sq, cfg->ord_mode, bucket);
    k++;
  }
  for (int i = 1; i < k; i++) { /* insertion sort desc */
    SMove v = list[i]; int j = i - 1;
    while (j >= 0 && list[j].key < v.key) { list[j + 1] = list[j]; j--; }
    list[j + 1] = v;
  }

  int best = -INF_SC, best_sq = list[0].sq;
  int alpha = -INF_SC, beta = INF_SC;
  for (int i = 0; i < k; i++) {
    int sq = list[i].sq;
    uint64_t sqb = 1ULL << sq;
    uint64_t nP, nO;
    do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
    int score = -negamax(nP, nO, cfg->depth - 1, -beta, -alpha, 0, &c, cfg);
    if (score > best) { best = score; best_sq = sq; }
    if (score > alpha) alpha = score;
  }
  res->best = best_sq; res->score = best;
  res->nodes = c.nodes;
  res->time_ms = now_ms() - t0;
  if (cfg->use_tt && TT) {
    uint64_t key = hash_pos(P, O) ^ TT_SALT;
    TTEntry *e = &TT[key & TT_MASK];
    if (e->key == key && e->best != NOMOVE) { res->best = e->best; }
  }
  /* shallow PV via TT walk */
  if (cfg->use_tt && TT) {
    uint64_t pP = P, pO = O;
    int len = 0;
    for (int d = 0; d < cfg->depth && d < 60; d++) {
      uint64_t key = hash_pos(pP, pO) ^ TT_SALT;
      TTEntry *e = &TT[key & TT_MASK];
      if (e->key != key || e->best == NOMOVE) break;
      uint64_t sqb = 1ULL << e->best;
      if (!(gen_moves(pP, pO) & sqb)) break;
      res->pv[len++] = e->best;
      uint64_t nP, nO;
      do_move(pP, pO, sqb, flips_for(pP, pO, sqb), &nP, &nO);
      pP = nP; pO = nO;
    }
    res->pv_len = len;
  }
}

/* Iterative-deepening search, the production entry point. */
EXPORT void ot_search(uint64_t P, uint64_t O, const OtCfg *cfg, double time_limit_ms,
                      OtResult *res) {
  ot_init();
  if (cfg->use_tt) tt_alloc(cfg->tt_bits);
  TT_SALT = salt_of(cfg);
  double t0 = now_ms();
  Ctx c = {0, 0, time_limit_ms > 0 ? t0 + time_limit_ms : 0.0, 0};
  res->nodes = 0; res->pv_len = 0; res->root_moves = 0;

  uint64_t moves = gen_moves(P, O);
  int n = pc(moves);
  res->root_moves = n;
  if (n == 0) {
    res->best = NOMOVE; res->score = terminal_score(P, O); res->time_ms = 0;
    return;
  }

  int best_sq = NOMOVE, best_score = 0;
  long long total_nodes = 0;

  for (int d = 1; d <= cfg->depth; d++) {
    uint64_t mv = moves;
    SMove list[MAX_MOVES];
    int k = 0;
    int bucket = bucket_of(60 - pc(P | O));
    while (mv) {
      int sq = lsb(mv); mv &= mv - 1;
      list[k].sq = sq;
      list[k].key = ord_score(P, O, sq, cfg->ord_mode, bucket);
      if (sq == best_sq) list[k].key += 1e9;
      k++;
    }
    for (int i = 1; i < k; i++) {
      SMove v = list[i]; int j = i - 1;
      while (j >= 0 && list[j].key < v.key) { list[j + 1] = list[j]; j--; }
      list[j + 1] = v;
    }
    int alpha = -INF_SC, beta = INF_SC;
    int dbest = -INF_SC, dbest_sq = list[0].sq;
    for (int i = 0; i < k; i++) {
      int sq = list[i].sq;
      uint64_t sqb = 1ULL << sq;
      uint64_t nP, nO;
      do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
      int score = -negamax(nP, nO, d - 1, -beta, -alpha, 0, &c, cfg);
      if (c.timed_out) break;
      if (score > dbest) { dbest = score; dbest_sq = sq; }
      if (score > alpha) alpha = score;
    }
    if (!c.timed_out) {
      best_sq = dbest_sq; best_score = dbest;
      total_nodes = c.nodes;
    }
    if (c.timed_out) break;
  }

  res->best = best_sq;
  res->score = best_score;
  res->nodes = c.nodes;
  res->time_ms = now_ms() - t0;
  if (cfg->use_tt && TT && best_sq != NOMOVE) {
    uint64_t key = hash_pos(P, O) ^ TT_SALT;
    TTEntry *e = &TT[key & TT_MASK];
    if (e->key == key && e->best != NOMOVE) res->best = e->best;
  }
}

/* Exact scores of every root move (used to label moves for ordering). */
EXPORT int ot_root_scores(uint64_t P, uint64_t O, int depth, int eval_mode,
                          int solve_empties, int *squares, double *scores, int max) {
  ot_init();
  int n = ot_legal_moves(P, O, squares, max);
  Ctx c = {0, 0, 0.0, 0};
  OtCfg cfg = { depth, eval_mode, 0, 0, 0, solve_empties, 0, 20 };
  TT_SALT = salt_of(&cfg);
  for (int i = 0; i < n; i++) {
    uint64_t sqb = 1ULL << squares[i];
    uint64_t nP, nO;
    do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
    int s = -negamax(nP, nO, depth, -INF_SC, INF_SC, 0, &c, &cfg);
    scores[i] = (double)s;
  }
  return n;
}

/* ------------------------------------------------------------ self-play --- */
typedef struct {
  int diff;          /* black - white */
  long long nodes_a, nodes_b;
  double time_a_ms, time_b_ms;
  int moves;
} OtGame;

static inline uint64_t rnd_from(uint64_t *s) {
  uint64_t x = *s;
  x ^= x << 13; x ^= x >> 7; x ^= x << 17;
  *s = x;
  return x;
}

/* choose a move for the side to move */
static int choose_move(uint64_t P, uint64_t O, const OtCfg *cfg, uint64_t *rng,
                       int ply, int random_plies, long long *nodes_acc, double *time_acc) {
  uint64_t moves = gen_moves(P, O);
  int n = pc(moves);
  if (n == 0) return NOMOVE;
  if (n == 1) return lsb(moves);
  int use_random = 0;
  if (ply < random_plies) use_random = 1;
  else if (cfg->noise > 0 && (int)(rnd_from(rng) % 1000) < cfg->noise) use_random = 1;
  if (use_random) {
    int pick = (int)(rnd_from(rng) % (uint64_t)n);
    uint64_t m = moves;
    while (pick--) m &= m - 1;
    return lsb(m);
  }
  OtResult res;
  ot_search(P, O, cfg, 0.0, &res);
  *nodes_acc += res.nodes;
  *time_acc  += res.time_ms;
  if (res.best == NOMOVE) return lsb(moves);
  return res.best;
}

EXPORT void ot_play_game(const OtCfg *a, const OtCfg *b, uint64_t seed,
                         int random_plies, OtGame *out) {
  ot_init();
  tt_alloc(20);
  uint64_t P = 0x0000000810000000ULL;   /* black to move */
  uint64_t O = 0x0000001008000000ULL;
  int side_a = 1;      /* A plays black */
  int mover_black = 1;
  int ply = 0, passes = 0;
  long long na = 0, nb = 0;
  double ta = 0, tb = 0;
  uint64_t rng = seed * 2654435761ULL + 1;

  while (1) {
    uint64_t moves = gen_moves(P, O);
    if (!moves) {
      if (!gen_moves(O, P)) break;   /* game over: nobody can move */
      uint64_t t = P; P = O; O = t;   /* pass */
      side_a = !side_a;
      mover_black = !mover_black;
      passes++;
      if (passes > 2) break;
      continue;
    }
    passes = 0;
    const OtCfg *cfg = side_a ? a : b;
    long long *pna = side_a ? &na : &nb;
    double *pta = side_a ? &ta : &tb;
    int sq = choose_move(P, O, cfg, &rng, ply, random_plies, pna, pta);
    if (sq == NOMOVE) break;
    uint64_t sqb = 1ULL << sq;
    uint64_t nP, nO;
    do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
    P = nP; O = nO;
    side_a = !side_a;
    mover_black = !mover_black;
    ply++;
  }
  /* P holds the colour of the side that cannot move */
  int black = mover_black ? pc(P) : pc(O);
  int white = mover_black ? pc(O) : pc(P);
  out->diff = black - white;
  out->nodes_a = na; out->nodes_b = nb;
  out->time_a_ms = ta; out->time_b_ms = tb;
  out->moves = ply;
}

/* generate self-play positions labelled with the final result.
   output lines: "<P> <O> <diff_from_mover_perspective> <empties>" */
EXPORT long long ot_gen_eval_data(int n_games, const OtCfg *cfg, uint64_t seed,
                                  int random_plies, int noise, const char *path) {
  ot_init();
  tt_alloc(20);
  FILE *f = fopen(path, "w");
  if (!f) return -1;
  long long written = 0;
  uint64_t rng = seed * 6364136223846793005ULL + 1442695040888963407ULL;

  uint64_t posP[64], posO[64];
  int posMoverBlack[64];

  for (int g = 0; g < n_games; g++) {
    uint64_t P = 0x0000000810000000ULL;
    uint64_t O = 0x0000001008000000ULL;
    int mover_black = 1;
    int ply = 0, passes = 0;
    OtCfg cfg2 = *cfg;
    cfg2.noise = noise;

    while (ply < 64) {
      uint64_t moves = gen_moves(P, O);
      if (!moves) {
        if (!gen_moves(O, P)) break;
        uint64_t t = P; P = O; O = t;
        mover_black = !mover_black;
        passes++;
        if (passes > 2) break;
        continue;
      }
      passes = 0;
      posP[ply] = P; posO[ply] = O; posMoverBlack[ply] = mover_black;
      long long nn = 0; double tt = 0;
      int sq = choose_move(P, O, &cfg2, &rng, ply, random_plies, &nn, &tt);
      uint64_t sqb = 1ULL << sq;
      uint64_t nP, nO;
      do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
      P = nP; O = nO;
      mover_black = !mover_black;
      ply++;
    }
    /* count final discs, with explicit colour identity */
    int finBlack = mover_black ? pc(P) : pc(O);
    int finWhite = mover_black ? pc(O) : pc(P);
    for (int i = 0; i < ply; i++) {
      int myCount = posMoverBlack[i] ? finBlack : finWhite;
      int opCount = posMoverBlack[i] ? finWhite : finBlack;
      int diff = myCount - opCount;
      int empties = 60 - pc(posP[i] | posO[i]);
      fprintf(f, "%llu %llu %d %d\n",
              (unsigned long long)posP[i], (unsigned long long)posO[i], diff, empties);
      written++;
    }
  }
  fclose(f);
  return written;
}

/* generate move-ordering training data: for sampled positions, every legal
   move is labelled with the exact score of a depth-`label_depth` search.
   output lines: "<bucket> <value> <f0> ... <f11>"                        */
EXPORT long long ot_gen_ord_data(int n_positions, int label_depth, int label_eval_mode,
                                 const OtCfg *game_cfg,
                                 uint64_t seed, int random_plies, const char *path) {
  ot_init();
  tt_alloc(20);
  FILE *f = fopen(path, "w");
  if (!f) return -1;
  long long written = 0;
  uint64_t rng = seed * 2862933555777941757ULL + 3037000493ULL;

  uint64_t P = 0x0000000810000000ULL;
  uint64_t O = 0x0000001008000000ULL;
  int ply = 0, passes = 0;
  int collected = 0;

  if (n_positions <= 0) { fclose(f); return 0; }

  while (collected < n_positions) {
    uint64_t moves = gen_moves(P, O);
    if (!moves) {
      if (!gen_moves(O, P)) {
        /* restart a game */
        P = 0x0000000810000000ULL; O = 0x0000001008000000ULL;
        ply = 0; passes = 0;
        continue;
      }
      uint64_t t = P; P = O; O = t;
      passes++;
      if (passes > 2) { P = 0x0000000810000000ULL; O = 0x0000001008000000ULL; ply = 0; passes = 0; }
      continue;
    }
    int empties = 60 - pc(P | O);
    int n_moves_here = pc(moves);
    if (ply >= random_plies && empties <= 44 && empties >= 8 && n_moves_here >= 2) {
      int bucket = bucket_of(empties);
      int sqs[MAX_MOVES];
      double vals[MAX_MOVES];
      int n = ot_root_scores(P, O, label_depth, label_eval_mode, 0, sqs, vals, MAX_MOVES);
      for (int i = 0; i < n; i++) {
        double fe[OR_DIM];
        move_features(P, O, sqs[i], fe);
        fprintf(f, "%d %d %.1f", collected, bucket, vals[i]);
        for (int k = 0; k < OR_DIM; k++) fprintf(f, " %.6f", fe[k]);
        fprintf(f, "\n");
        written++;
      }
      collected++;
    }
    long long nn = 0; double tt = 0;
    int sq = choose_move(P, O, game_cfg, &rng, ply, random_plies, &nn, &tt);
    if (sq == NOMOVE) { P = 0x0000000810000000ULL; O = 0x0000001008000000ULL; ply = 0; continue; }
    uint64_t sqb = 1ULL << sq;
    uint64_t nP, nO;
    do_move(P, O, sqb, flips_for(P, O, sqb), &nP, &nO);
    P = nP; O = nO;
    ply++;
    if (ply > 50) { P = 0x0000000810000000ULL; O = 0x0000001008000000ULL; ply = 0; }
  }
  fclose(f);
  return written;
}

/* count nodes + time for a fixed depth on a position (metrics helper) */
EXPORT long long ot_nodes_to_depth(uint64_t P, uint64_t O, int depth, int eval_mode,
                                   int ord_mode, int use_tt, int use_pvs,
                                   int solve_empties, double *out_ms, int *out_best) {
  OtCfg cfg;
  cfg.depth = depth; cfg.eval_mode = eval_mode; cfg.ord_mode = ord_mode;
  cfg.use_tt = use_tt; cfg.use_pvs = use_pvs; cfg.solve_empties = solve_empties;
  cfg.noise = 0; cfg.tt_bits = 20;
  OtResult res;
  ot_search_fixed(P, O, &cfg, &res);
  if (out_ms) *out_ms = res.time_ms;
  if (out_best) *out_best = res.best;
  return res.nodes;
}

EXPORT void ot_tt_clear(void) { ot_init(); tt_clear(); }
EXPORT void ot_tt_alloc(int bits) { ot_init(); tt_alloc(bits); }

/* board rendering helper for debugging / CLI */
EXPORT int ot_board_string(uint64_t P, uint64_t O, char *buf, int buflen) {
  ot_init();
  if (buflen < 200) return 0;
  int k = 0;
  for (int r = 0; r < 8; r++) {
    for (int c = 0; c < 8; c++) {
      int i = r * 8 + c;
      char ch = '.';
      if ((P >> i) & 1) ch = 'X';
      else if ((O >> i) & 1) ch = 'O';
      buf[k++] = ch;
      if (c != 7) buf[k++] = ' ';
    }
    buf[k++] = '\n';
  }
  buf[k] = 0;
  return k;
}
