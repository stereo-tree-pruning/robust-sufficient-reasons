// Exact analysis of all near-optimal depth-bounded decision trees, without enumerating them.
// Objective (integers): L(T) = misclassified rows + alpha * leaves(T).  H = all trees of depth <= d.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#define EXPORT __declspec(dllexport)
#else
#define __popcnt64 __builtin_popcountll
static inline void _BitScanForward64(unsigned long* b, unsigned long long q) { *b = (unsigned long)__builtin_ctzll(q); }
#define EXPORT
#endif
#include <omp.h>
#define API extern "C" EXPORT
typedef uint64_t u64; typedef int32_t i32; typedef int64_t i64;
static const i32 INF = 1 << 29;

struct Rule { u64 pos, neg; i32 cost; i32 y; };  // literals f=1 / f=0, cheapest tree containing the leaf

struct M {
  int n, p, d, alpha, G;
  std::vector<int> grp, typ, ord, full;      // group; 0 = one-hot, 1 = threshold (v<=t); rank; levels complete?
  std::vector<u64> gmask;
  std::vector<std::vector<i64>> C;           // binomials
  std::vector<std::vector<i32>> cnt[2], opt_dummy;
  std::vector<std::vector<i32>> opt, f;
  std::vector<i64> nset;
  std::vector<Rule> rules;                   // sorted by cost
  int delta;                                 // slack covered by `rules`

  i64 rank(const int* a, int k) const { i64 r = 0; for (int i = 0; i < k; i++) r += C[a[i]][i + 1]; return r; }
  void unrank(i64 r, int k, int* a) const {
    for (int i = k; i >= 1; i--) { int x = i - 1; while (x + 1 < p && C[x + 1][i] <= r) x++; a[i - 1] = x; r -= C[x][i]; }
  }
  // insert feature g into sorted a (k entries) with sign bits s (bit i = value of a[i])
  void ins(const int* a, int k, u64 s, int g, int v, int* b, u64& t) const {
    int j = 0; while (j < k && a[j] < g) j++;
    for (int i = 0; i < j; i++) b[i] = a[i];
    b[j] = g; for (int i = j; i < k; i++) b[i + 1] = a[i];
    u64 lo = s & ((1ull << j) - 1), hi = s >> j; t = lo | ((u64)v << j) | (hi << (j + 1));
  }
  i64 id(const int* a, int k, u64 s) const { return (rank(a, k) << k) | (i64)s; }

  bool sat(u64 pos, u64 neg) const {         // is the literal set satisfiable in the raw feature space?
    for (int g = 0; g < G; g++) {
      u64 P = pos & gmask[g], N = neg & gmask[g];
      if (!P && !N) continue;
      int t = -1; unsigned long b; _BitScanForward64(&b, gmask[g]); t = typ[b];
      if (t == 1) {
        int up = 1 << 30, lo = -1;
        for (u64 q = P; q; q &= q - 1) { _BitScanForward64(&b, q); up = std::min(up, ord[b]); }
        for (u64 q = N; q; q &= q - 1) { _BitScanForward64(&b, q); lo = std::max(lo, ord[b]); }
        if (lo >= up) return false;
      } else {
        if (__popcnt64(P) > 1) return false;
        if (!P && full[b] && N == gmask[g]) return false;
      }
    }
    return true;
  }
};

API void* rx_build(const uint8_t* X, const uint8_t* y, int n, int p, int d, int alpha,
                   const int* grp, const int* typ, const int* ord, const int* full, int G) {
  M* m = new M; m->n = n; m->p = p; m->d = d; m->alpha = alpha; m->G = G; m->delta = -1;
  m->grp.assign(grp, grp + p); m->typ.assign(typ, typ + p); m->ord.assign(ord, ord + p); m->full.assign(full, full + p);
  m->gmask.assign(G, 0); for (int i = 0; i < p; i++) m->gmask[grp[i]] |= 1ull << i;
  m->C.assign(p + 1, std::vector<i64>(d + 2, 0));
  for (int i = 0; i <= p; i++) { m->C[i][0] = 1; for (int j = 1; j <= d + 1; j++) m->C[i][j] = i ? m->C[i-1][j-1] + m->C[i-1][j] : 0; }
  int w = (n + 63) / 64;
  std::vector<u64> B((size_t)p * w, 0), Y(w, 0);
  for (int i = 0; i < n; i++) { if (y[i]) Y[i >> 6] |= 1ull << (i & 63);
    for (int j = 0; j < p; j++) if (X[(size_t)i * p + j]) B[(size_t)j * w + (i >> 6)] |= 1ull << (i & 63); }
  for (int c = 0; c < 2; c++) m->cnt[c].resize(d + 1);
  m->opt.resize(d + 1); m->f.resize(d + 1); m->nset.resize(d + 1);
  int n1 = 0; for (int i = 0; i < n; i++) n1 += y[i];
  m->nset[0] = 1; m->cnt[0][0] = {n - n1}; m->cnt[1][0] = {n1};
  // counts of all-positive itemsets by popcount, then signs by subtraction
  for (int k = 1; k <= d; k++) {
    i64 N = m->C[p][k]; m->nset[k] = N; i64 S = 1ll << k;
    m->cnt[0][k].assign(N * S, 0); m->cnt[1][k].assign(N * S, 0);
#pragma omp parallel
    { std::vector<u64> buf(w); int a[8], b[8], last[8]; for (int i = 0; i < 8; i++) last[i] = -1;
#pragma omp for schedule(static)
      for (i64 r = 0; r < N; r++) {
        m->unrank(r, k, a);
        if (k > 1 && !std::equal(a + 1, a + k, last + 1)) {   // a[0] varies fastest
          std::memcpy(buf.data(), &B[(size_t)a[1] * w], w * 8);
          for (int i = 2; i < k; i++) { const u64* q = &B[(size_t)a[i] * w]; for (int j = 0; j < w; j++) buf[j] &= q[j]; }
          std::copy(a, a + k, last);
        }
        const u64* q = &B[(size_t)a[0] * w]; i64 t = 0, t1 = 0;
        if (k > 1) for (int j = 0; j < w; j++) { u64 z = q[j] & buf[j]; t += __popcnt64(z); t1 += __popcnt64(z & Y[j]); }
        else for (int j = 0; j < w; j++) { t += __popcnt64(q[j]); t1 += __popcnt64(q[j] & Y[j]); }
        m->cnt[1][k][(r << k) | (S - 1)] = (i32)t1; m->cnt[0][k][(r << k) | (S - 1)] = (i32)(t - t1);
        for (i64 s = S - 2; s >= 0; s--) {     // lowest zero bit z: cnt(..f=0..) = cnt(without f) - cnt(..f=1..)
          int z = 0; while (s >> z & 1) z++;
          for (int i = 0, j = 0; i < k; i++) if (i != z) b[j++] = a[i];
          u64 t = (s & ((1ull << z) - 1)) | ((u64)(s >> (z + 1)) << z); i64 par = m->id(b, k - 1, t);
          for (int c = 0; c < 2; c++) m->cnt[c][k][(r << k) | s] = m->cnt[c][k-1][par] - m->cnt[c][k][(r << k) | (s | (1ll << z))];
        }
      }
    }
  }
  // optimal cost of every subproblem (a path of length k leaves depth d-k)
  for (int k = d; k >= 0; k--) {
    i64 N = m->nset[k], S = 1ll << k; m->opt[k].resize(N * S);
#pragma omp parallel for schedule(static)
    for (i64 r = 0; r < N; r++) { int a[8], b[8]; m->unrank(r, k, a);
      for (i64 s = 0; s < S; s++) { i64 i = (r << k) | s;
        i32 v = alpha + std::min(m->cnt[0][k][i], m->cnt[1][k][i]);
        if (k < d && v > 2 * alpha) for (int g = 0, j = 0; g < p; g++) {
          if (j < k && a[j] == g) { j++; continue; }
          u64 t0, t1; m->ins(a, k, s, g, 0, b, t0); m->ins(a, k, s, g, 1, b, t1);
          i64 q = m->rank(b, k + 1) << (k + 1);
          v = std::min(v, m->opt[k+1][q | t0] + m->opt[k+1][q | t1]);
        }
        m->opt[k][i] = v; } }
  }
  // f(A): cheapest total cost of the subtrees hanging off a path with literal set A, over all orders
  m->f[0] = {0};
  for (int k = 1; k <= d; k++) {
    i64 N = m->nset[k], S = 1ll << k; m->f[k].resize(N * S);
#pragma omp parallel for schedule(static)
    for (i64 r = 0; r < N; r++) { int a[8], b[8]; m->unrank(r, k, a);
      for (i64 s = 0; s < S; s++) { i32 v = INF;
        for (int z = 0; z < k; z++) {
          for (int i = 0, j = 0; i < k; i++) if (i != z) b[j++] = a[i];
          u64 t = (s & ((1ull << z) - 1)) | ((u64)(s >> (z + 1)) << z);
          v = std::min(v, m->f[k-1][m->id(b, k - 1, t)] + m->opt[k][(r << k) | (s ^ (1ll << z))]);
        }
        m->f[k][(r << k) | s] = v; } }
  }
  return m;
}
API void rx_free(void* h) { delete (M*)h; }
API int rx_opt(void* h) { return ((M*)h)->opt[0][0]; }

// all leaf rules that occur in some tree with L <= opt + delta; `raw` returns the number before pruning
API i64 rx_rules(void* h, int delta, i64* raw) {
  M* m = (M*)h; m->delta = delta; m->rules.clear(); i32 B = m->opt[0][0] + delta; i64 tot = 0;
  for (int k = 0; k <= m->d; k++) {
    i64 N = m->nset[k], S = 1ll << k;
#pragma omp parallel
    { std::vector<Rule> loc; i64 lt = 0;
#pragma omp for schedule(static)
      for (i64 r = 0; r < N; r++) { int a[8]; bool u = false;
        for (i64 s = 0; s < S; s++) { i64 i = (r << k) | s; i32 F = m->f[k][i] + m->alpha; if (F > B) continue;
          for (int y = 0; y < 2; y++) { i32 c = F + m->cnt[1-y][k][i]; if (c > B) continue; lt++;
            if (!u) { m->unrank(r, k, a); u = true; }
            u64 P = 0, Q = 0; for (int j = 0; j < k; j++) (s >> j & 1 ? P : Q) |= 1ull << a[j];
            if (!m->sat(P, Q)) continue;
            // pruned if dropping one literal gives a rule that is no more expensive (transitively closed)
            bool dom = false; int b[8];
            for (int z = 0; z < k && !dom; z++) { for (int q = 0, j = 0; q < k; q++) if (q != z) b[j++] = a[q];
              u64 t = (s & ((1ull << z) - 1)) | ((u64)(s >> (z + 1)) << z); i64 e = m->id(b, k - 1, t);
              if (m->f[k-1][e] + m->alpha + m->cnt[1-y][k-1][e] <= c) dom = true; }
            if (!dom) loc.push_back({P, Q, c, y}); } } }
#pragma omp critical
      { m->rules.insert(m->rules.end(), loc.begin(), loc.end()); tot += lt; } }
  }
  std::sort(m->rules.begin(), m->rules.end(), [](const Rule& a, const Rule& b) {
    if (a.cost != b.cost) return a.cost < b.cost; if (a.pos != b.pos) return a.pos < b.pos; if (a.neg != b.neg) return a.neg < b.neg; return a.y < b.y; });
  if (raw) *raw = tot; return (i64)m->rules.size();
}
API void rx_get_rules(void* h, u64* pos, u64* neg, i32* cost, i32* y) {
  M* m = (M*)h; for (size_t i = 0; i < m->rules.size(); i++) { auto& r = m->rules[i]; pos[i] = r.pos; neg[i] = r.neg; cost[i] = r.cost; y[i] = r.y; } }

static u64 conflict(const M* m, const Rule& r, u64 x) {   // raw features on which the rule disagrees with x
  u64 bad = (r.pos & ~x) | (r.neg & x), g = 0; unsigned long b;
  while (bad) { _BitScanForward64(&b, bad); g |= 1ull << m->grp[b]; bad &= bad - 1; } return g; }

// smallest slack at which some tree predicts != c on an input that agrees with x on S; delta+1 if none is covered
API int rx_radius(void* h, u64 x, int c, u64 S) {
  M* m = (M*)h; for (auto& r : m->rules) if (r.y != c && !(conflict(m, r, x) & S)) return r.cost - m->opt[0][0];
  return m->delta + 1; }

// ---- minimum hitting set by branch and bound ----
struct HS { std::vector<u64> s; int best; u64 arg; i64 nodes; };
static void minimal(std::vector<u64>& v) {
  std::sort(v.begin(), v.end(), [](u64 a, u64 b) { int x = (int)__popcnt64(a), y = (int)__popcnt64(b); return x != y ? x < y : a < b; });
  v.erase(std::unique(v.begin(), v.end()), v.end()); std::vector<u64> o;
  for (u64 a : v) { bool k = true; for (u64 b : o) if ((a & b) == b) { k = false; break; } if (k) o.push_back(a); } v.swap(o); }
static void bb(HS& H, const std::vector<u64>& s, u64 sel, u64 ban, int k) {
  H.nodes++; u64 used = 0; int lb = 0; u64 pick = 0; int ps = 99;
  for (u64 a : s) { if (a & sel) continue; u64 r = a & ~ban; int q = (int)__popcnt64(r); if (!q) return;
    if (q < ps) { ps = q; pick = r; } if (!(r & used)) { used |= r; lb++; } }
  if (!pick) { if (k < H.best) { H.best = k; H.arg = sel; } return; }
  if (k + lb >= H.best) return;
  int dg[64] = {0}; for (u64 a : s) if (!(a & sel)) for (u64 q = a & ~ban; q; q &= q - 1) { unsigned long b; _BitScanForward64(&b, q); dg[b]++; }
  std::vector<int> o; for (u64 q = pick; q; q &= q - 1) { unsigned long b; _BitScanForward64(&b, q); o.push_back(b); }
  std::sort(o.begin(), o.end(), [&](int a, int b) { return dg[a] > dg[b]; }); u64 bn = ban;
  for (int b : o) { bb(H, s, sel | 1ull << b, bn, k + 1); bn |= 1ull << b; } }
static u64 greedy(const std::vector<u64>& s) { u64 sel = 0;
  while (true) { int dg[64] = {0}; bool any = false; for (u64 a : s) if (!(a & sel)) { any = true; for (u64 q = a; q; q &= q - 1) { unsigned long b; _BitScanForward64(&b, q); dg[b]++; } }
    if (!any) return sel; sel |= 1ull << (std::max_element(dg, dg + 64) - dg); } }
static i64 hitting(std::vector<u64>& v, u64* out, u64* gr) {
  minimal(v); if (!v.empty() && !v[0]) { *out = *gr = 0; return -1; }
  *gr = greedy(v); HS H; H.best = (int)__popcnt64(*gr); H.arg = *gr; H.nodes = 0; H.s = v; bb(H, H.s, 0, 0, 0); *out = H.arg; return H.nodes; }
API i64 rx_hitting(const u64* s, int k, u64* out, u64* gr) { std::vector<u64> v(s, s + k); return hitting(v, out, gr); }

// minimum explanation valid for every tree with slack <= del; returns -1 if none exists (some tree flips x itself)
API i64 rx_explain(void* h, u64 x, int c, int del, u64* out, u64* gr, i32* nconf) {
  M* m = (M*)h; std::vector<u64> v; i32 B = m->opt[0][0] + del;
  for (auto& r : m->rules) { if (r.cost > B) break; if (r.y != c) v.push_back(conflict(m, r, x)); }
  i64 q = hitting(v, out, gr); *nconf = (i32)v.size(); return q; }

// size-radius frontier: rad[k] = largest radius reachable with k raw features, set[k] = a set reaching it; returns the largest useful k
API int rx_frontier(void* h, u64 x, int c, int kmax, i32* rad, u64* set) {
  M* m = (M*)h; std::vector<u64> v; std::unordered_set<u64> seen; u64 S = 0, g; int k = 0;
  for (auto& r : m->rules) { if (r.y == c) continue; u64 q = conflict(m, r, x);
    if (seen.insert(q).second) v.push_back(q);   // keep conflicts that S hits now: a later S may miss them
    if (q & S) continue;
    std::vector<u64> w = v; u64 o; i64 e = hitting(w, &o, &g); int z = e < 0 ? kmax + 1 : (int)__popcnt64(o);
    for (; k < z && k <= kmax; k++) { rad[k] = r.cost - m->opt[0][0]; set[k] = S; }
    if (e < 0 || z > kmax) { for (int j = k; j <= kmax; j++) { rad[j] = rad[k-1]; set[j] = set[k-1]; } return kmax; } S = o; }
  for (int j = k; j <= kmax; j++) { rad[j] = m->delta + 1; set[j] = S; } return k; }

// ---- trees: arrays feat (-1 = leaf), lab, left (f=0), right (f=1); returns the number of nodes ----
struct T { std::vector<i32> feat, lab, L, R; int leaf(int y) { feat.push_back(-1); lab.push_back(y); L.push_back(-1); R.push_back(-1); return (int)feat.size() - 1; } };
static int build(const M* m, T& t, int* a, int k, u64 s) {
  i64 i = m->id(a, k, s); i32 v = m->opt[k][i]; int c0 = m->cnt[0][k][i], c1 = m->cnt[1][k][i];
  if (v == m->alpha + std::min(c0, c1)) return t.leaf(c1 > c0);
  for (int g = 0, j = 0; g < m->p; g++) { if (j < k && a[j] == g) { j++; continue; } int b[8]; u64 t0, t1;
    m->ins(a, k, s, g, 0, b, t0); m->ins(a, k, s, g, 1, b, t1); i64 q = m->rank(b, k + 1) << (k + 1);
    if (m->opt[k+1][q | t0] + m->opt[k+1][q | t1] == v) { int u = t.leaf(0); t.feat[u] = g;
      int l = build(m, t, b, k + 1, t0), r = build(m, t, b, k + 1, t1); t.L[u] = l; t.R[u] = r; return u; } }
  return -1; }
static int dump(const T& t, i32* feat, i32* lab, i32* L, i32* R) { int n = (int)t.feat.size(); for (int i = 0; i < n; i++) { feat[i] = t.feat[i]; lab[i] = t.lab[i]; L[i] = t.L[i]; R[i] = t.R[i]; } return n; }
API int rx_tree(void* h, i32* feat, i32* lab, i32* L, i32* R) { T t; int a[8]; build((M*)h, t, a, 0, 0); return dump(t, feat, lab, L, R); }

// conflict sets of one tree for (x,c): one per reachable-in-principle leaf labelled != c
static void tconf(const M* m, const i32* feat, const i32* lab, const i32* L, const i32* R, int u, u64 P, u64 N, u64 x, int c, std::vector<u64>& v) {
  if (feat[u] < 0) { if (lab[u] != c && m->sat(P, N)) v.push_back(conflict(m, Rule{P, N, 0, 0}, x)); return; }
  u64 b = 1ull << feat[u]; tconf(m, feat, lab, L, R, L[u], P, N | b, x, c, v); tconf(m, feat, lab, L, R, R[u], P | b, N, x, c, v); }
API int rx_tree_conf(void* h, const i32* feat, const i32* lab, const i32* L, const i32* R, u64 x, int c, u64* out) {
  std::vector<u64> v; tconf((M*)h, feat, lab, L, R, 0, 0, 0, x, c, v); std::copy(v.begin(), v.end(), out); return (int)v.size(); }

// ---- counting and sampling trees with slack <= del (memoised over (literal set)) ----
struct Cnt {
  const M* m; int del; bool ne = false; std::map<std::pair<int, i64>, std::vector<double>> memo;
  // H(A)[s] = number of trees on A with cost opt(A)+s, for s <= sl
  const std::vector<double>& get(const int* a, int k, u64 s, int sl) {
    i64 i = m->id(a, k, s); auto key = std::make_pair(k, i); auto it = memo.find(key);
    if (it != memo.end() && (int)it->second.size() > sl) return it->second;
    std::vector<double> v(sl + 1, 0.0); i32 o = m->opt[k][i];
    for (int c = 0; c < 2; c++) { int z = m->alpha + m->cnt[1-c][k][i] - o; if (z <= sl) v[z] += 1; }
    if (k < m->d) for (int g = 0, j = 0; g < m->p; g++) { if (j < k && a[j] == g) { j++; continue; } int b[8]; u64 t0, t1;
      m->ins(a, k, s, g, 0, b, t0); m->ins(a, k, s, g, 1, b, t1); i64 q = m->rank(b, k + 1) << (k + 1);
      int e = m->opt[k+1][q | t0] + m->opt[k+1][q | t1] - o; if (e > sl) continue;
      if (ne && (!(m->cnt[0][k+1][q | t0] + m->cnt[1][k+1][q | t0]) || !(m->cnt[0][k+1][q | t1] + m->cnt[1][k+1][q | t1]))) continue;
      std::vector<double> l = get(b, k + 1, t0, sl - e), r = get(b, k + 1, t1, sl - e);
      for (int u = 0; u <= sl - e; u++) if (l[u] > 0) for (int w = 0; u + w <= sl - e; w++) v[e + u + w] += l[u] * r[w]; }
    return memo[key] = v; }
};
API void* rx_counter(void* h, int del, int nonempty) { Cnt* c = new Cnt; c->ne = nonempty; c->m = (M*)h; c->del = del; int a[8]; c->get(a, 0, 0, del); return c; }
API void rx_counter_free(void* q) { delete (Cnt*)q; }
API i64 rx_counter_size(void* q) { return (i64)((Cnt*)q)->memo.size(); }
API void rx_hist(void* q, double* out) { Cnt* c = (Cnt*)q; int a[8]; auto& v = c->get(a, 0, 0, c->del); std::copy(v.begin(), v.begin() + c->del + 1, out); }

// number of trees (by slack) for which S is sufficient for (x,c): only leaves labelled c may be reachable
struct Sup { Cnt* c; u64 x, S; int y; std::map<std::pair<int, i64>, std::vector<double>> memo;
  std::vector<double> get(const int* a, int k, u64 s, u64 P, u64 N, int sl) {
    const M* m = c->m; i64 i = m->id(a, k, s); auto key = std::make_pair(k, i); auto it = memo.find(key);
    if (it != memo.end() && (int)it->second.size() > sl) return it->second;
    std::vector<double> v(sl + 1, 0.0); i32 o = m->opt[k][i];
    { int z = m->alpha + m->cnt[1-y][k][i] - o; if (z <= sl) v[z] += 1; }
    if (k < m->d) for (int g = 0, j = 0; g < m->p; g++) { if (j < k && a[j] == g) { j++; continue; } int b[8]; u64 t[2];
      m->ins(a, k, s, g, 0, b, t[0]); m->ins(a, k, s, g, 1, b, t[1]); i64 q = m->rank(b, k + 1) << (k + 1);
      int e = m->opt[k+1][q | t[0]] + m->opt[k+1][q | t[1]] - o; if (e > sl) continue;
      std::vector<double> w[2];
      for (int z = 0; z < 2; z++) { u64 P2 = z ? P | 1ull << g : P, N2 = z ? N : N | 1ull << g;
        bool reach = !((S >> m->grp[g] & 1) && (int)(x >> g & 1) != z) && m->sat(P2, N2);
        w[z] = reach ? get(b, k + 1, t[z], P2, N2, sl - e) : c->get(b, k + 1, t[z], sl - e); }
      for (int u = 0; u <= sl - e; u++) if (w[0][u] > 0) for (int r = 0; u + r <= sl - e; r++) v[e + u + r] += w[0][u] * w[1][r]; }
    memo[key] = v; return v; }
};
API void rx_support(void* q, u64 x, int y, u64 S, double* out) { Sup s; s.c = (Cnt*)q; s.x = x; s.S = S; s.y = y; int a[8];
  auto v = s.get(a, 0, 0, 0, 0, s.c->del); std::copy(v.begin(), v.begin() + s.c->del + 1, out); }

static int draw(Cnt* c, T& t, const int* a, int k, u64 s, int sl, std::mt19937_64& g) {  // uniform tree with cost exactly opt+sl
  const M* m = c->m; i64 i = m->id(a, k, s); i32 o = m->opt[k][i]; double tot = c->get(a, k, s, sl)[sl];
  double r = std::uniform_real_distribution<double>(0, tot)(g);
  for (int y = 0; y < 2; y++) if (m->alpha + m->cnt[1-y][k][i] - o == sl) { r -= 1; if (r < 0) return t.leaf(y); }
  int F = -1, U = 0, W = 0;
  if (k < m->d) for (int h = 0, j = 0; h < m->p; h++) { if (j < k && a[j] == h) { j++; continue; } int b[8]; u64 t0, t1;
    m->ins(a, k, s, h, 0, b, t0); m->ins(a, k, s, h, 1, b, t1); i64 q = m->rank(b, k + 1) << (k + 1);
    int e = m->opt[k+1][q | t0] + m->opt[k+1][q | t1] - o; if (e > sl) continue;
    std::vector<double> l = c->get(b, k + 1, t0, sl - e), w = c->get(b, k + 1, t1, sl - e);
    for (int u = 0; u <= sl - e; u++) { double z = l[u] * w[sl - e - u]; if (z <= 0) continue; F = h; U = u; W = sl - e - u; r -= z; if (r < 0) goto done; } }
done: int b[8]; u64 t0, t1; m->ins(a, k, s, F, 0, b, t0); m->ins(a, k, s, F, 1, b, t1); int n = t.leaf(0); t.feat[n] = F;
  int L = draw(c, t, b, k + 1, t0, U, g), R = draw(c, t, b, k + 1, t1, W, g); t.L[n] = L; t.R[n] = R; return n; }
API int rx_sample(void* q, u64 seed, i32* feat, i32* lab, i32* L, i32* R) { Cnt* c = (Cnt*)q; std::mt19937_64 g(seed); int a[8];
  auto v = c->get(a, 0, 0, c->del); double r = std::uniform_real_distribution<double>(0, std::accumulate(v.begin(), v.begin() + c->del + 1, 0.0))(g); int s = 0;
  for (; s < c->del; s++) { r -= v[s]; if (r < 0) break; } while (v[s] <= 0) s--; T t; draw(c, t, a, 0, 0, s, g); return dump(t, feat, lab, L, R); }
