"""Python interface to rx.dll (Windows) or librx.so (Linux). Raw-feature sets and binary inputs are integers used as bitmasks."""
import ctypes as C, os
import numpy as np
_d = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rx.dll' if os.name == 'nt' else 'librx.so'))
P, I, U, L = C.c_void_p, C.c_int, C.c_uint64, C.c_int64
def _sig(n, r, *a): f = getattr(_d, n); f.restype = r; f.argtypes = a
_sig('rx_build', P, P, P, I, I, I, I, P, P, P, P, I); _sig('rx_free', None, P); _sig('rx_opt', I, P)
_sig('rx_rules', L, P, I, P); _sig('rx_get_rules', None, P, P, P, P, P); _sig('rx_radius', I, P, U, I, U)
_sig('rx_explain', L, P, U, I, I, P, P, P); _sig('rx_hitting', L, P, I, P, P); _sig('rx_tree', I, P, P, P, P, P)
_sig('rx_tree_conf', I, P, P, P, P, P, U, I, P); _sig('rx_counter', P, P, I, I); _sig('rx_frontier', I, P, U, I, I, P, P); _sig('rx_counter_free', None, P)
_sig('rx_counter_size', L, P); _sig('rx_hist', None, P, P); _sig('rx_support', None, P, U, I, U, P); _sig('rx_sample', I, P, U, P, P, P, P)
def _p(a): return a.ctypes.data
def mask(row): return int(sum(1 << int(j) for j in np.flatnonzero(row)))
def bits(m): return [i for i in range(64) if m >> i & 1]

class Tree:
    def __init__(s, a): s.feat, s.lab, s.L, s.R = a
    def predict(s, X):
        out = np.empty(len(X), int); st = [(0, np.arange(len(X)))]
        while st:
            u, ix = st.pop()
            if s.feat[u] < 0: out[ix] = s.lab[u]
            else: v = X[ix, s.feat[u]].astype(bool); st += [(s.L[u], ix[~v]), (s.R[u], ix[v])]
        return out
    @property
    def leaves(s): return int((s.feat < 0).sum())

def hitting(sets):
    a = np.array(sets, np.uint64); o, g = np.zeros(1, np.uint64), np.zeros(1, np.uint64)
    r = _d.rx_hitting(_p(a), len(a), _p(o), _p(g)); return None if r < 0 else (int(o[0]), int(g[0]))

class Rashomon:
    """All trees of depth <= d with errors + alpha*leaves within a slack of the optimum."""
    def __init__(s, X, y, d, alpha, grp=None, typ=None, ord=None, full=None):
        X = np.ascontiguousarray(X, np.uint8); y = np.ascontiguousarray(y, np.uint8); n, p = X.shape
        z = lambda a, v: np.ascontiguousarray(v if a is None else a, np.int32)
        s.grp, s.typ, s.ord, s.full = z(grp, np.arange(p)), z(typ, np.zeros(p)), z(ord, np.zeros(p)), z(full, np.zeros(p))
        s.G = int(s.grp.max()) + 1; s.d, s.p, s.n, s.alpha = d, p, n, alpha
        assert p <= 63 and d <= 7 and s.G <= 63
        s.h = _d.rx_build(_p(X), _p(y), n, p, d, alpha, _p(s.grp), _p(s.typ), _p(s.ord), _p(s.full), s.G); s.opt = _d.rx_opt(s.h); s.c = None
    def close(s):
        if s.c: _d.rx_counter_free(s.c); s.c = None
        if s.h: _d.rx_free(s.h); s.h = None
    def rules(s, delta):
        raw = np.zeros(1, np.int64); k = _d.rx_rules(s.h, delta, _p(raw)); s.nraw, s.nrules, s.delta = int(raw[0]), k, delta
        a = [np.zeros(k, t) for t in (np.uint64, np.uint64, np.int32, np.int32)]; _d.rx_get_rules(s.h, *map(_p, a)); return a
    def radius(s, x, c, S): return _d.rx_radius(s.h, x, c, S)
    def explain(s, x, c, delta):
        o, g, k = np.zeros(1, np.uint64), np.zeros(1, np.uint64), np.zeros(1, np.int32)
        assert delta <= s.delta; r = _d.rx_explain(s.h, x, c, delta, _p(o), _p(g), _p(k)); return None if r < 0 else (int(o[0]), int(g[0]))
    def frontier(s, x, c, kmax=None):
        k = kmax or s.G; r, o = np.zeros(k + 1, np.int32), np.zeros(k + 1, np.uint64); _d.rx_frontier(s.h, x, c, k, _p(r), _p(o)); return r, [int(v) for v in o]
    def _t(s, f, *a): b = [np.zeros(1 << (s.d + 1), np.int32) for _ in range(4)]; k = f(*a, *map(_p, b)); return Tree([v[:k] for v in b])
    def tree(s): return s._t(_d.rx_tree, s.h)
    def tree_conf(s, t, x, c):
        o = np.zeros(1 << s.d, np.uint64); a = [np.ascontiguousarray(v, np.int32) for v in (t.feat, t.lab, t.L, t.R)]
        k = _d.rx_tree_conf(s.h, *map(_p, a), x, c, _p(o)); return [int(v) for v in o[:k]]
    def counter(s, delta, nonempty=0):
        if s.c: _d.rx_counter_free(s.c)
        s.c, s.cd = _d.rx_counter(s.h, delta, nonempty), delta; o = np.zeros(delta + 1); _d.rx_hist(s.c, _p(o)); return o
    def support(s, x, c, S): o = np.zeros(s.cd + 1); _d.rx_support(s.c, x, c, S, _p(o)); return o
    def sample(s, seed): return s._t(_d.rx_sample, s.c, seed)
