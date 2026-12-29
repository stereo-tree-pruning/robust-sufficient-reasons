"""Theorem checks. (a) radius = fewest rows whose insertion breaks an explanation; (b) hypergraph vertex cover reduction; (c) support is monotone."""
import itertools, sys, numpy as np, rx
from test_core import trees, cost, pred
def breakdown(seed):
    g = np.random.default_rng(seed); p, d = (3, 2) if seed % 2 else (2, 2); dom = list(itertools.product((0, 1), repeat=p)); n = int(g.integers(4, 12))
    X = np.array([dom[i] for i in g.integers(0, len(dom), n)], np.uint8); y = (g.random(n) < .5).astype(np.uint8); al = int(g.integers(1, 3))
    TT = trees(d, list(range(p))); PR = np.array([[pred(t, z) for z in dom] for t in TT]); base = np.array([cost(t, X, y, al) for t in TT])
    K = 3; R = rx.Rashomon(X, y, d, al); R.rules(K); cells = [(i, c) for i in range(len(dom)) for c in (0, 1)]; err = np.array([(PR[:, i] != c) for i, c in cells]).astype(int)
    cid = np.array([cells.index((dom.index(tuple(r)), int(c))) for r, c in zip(X, y)]); k = 0; cnt = [0, 0]
    x = dom[int(g.integers(len(dom)))]; c = int(R.tree().predict(np.array([x], np.uint8))[0])
    for S in range(1 << p):
        ok = [i for i, z in enumerate(dom) if all(z[j] == x[j] for j in range(p) if S >> j & 1)]; bad = (PR[:, ok] != c).any(1); r = R.radius(rx.mask(x), c, S)
        if not bad.any(): continue
        def broken(L): m = L.min(); return bad[L == m].any(), bad[L == m].all()
        need = next((a for a in range(K + 1) if any(broken(base + err[list(I)].sum(0))[0] for I in itertools.combinations_with_replacement(range(len(cells)), a))), K + 1)
        assert need == r, (seed, S, need, r); cnt[0] += r <= K
        if r <= K:       # r+1 copies of one row break it for every optimal tree
            assert any(broken(base + (r + 1) * e)[1] for e in err)
        for a in range(0, min(r, 3)):    # mixed edits of total size a < r never break it
            for q in range(a + 1):
                for D in itertools.combinations(range(n), q):
                    L0 = base - err[cid[list(D)]].sum(0) if q else base
                    for I in itertools.combinations_with_replacement(range(len(cells)), a - q): assert not broken(L0 + (err[list(I)].sum(0) if I else 0))[0]
        k += 1
    R.close(); return k
def cover(seed):
    g = np.random.default_rng(seed); d = int(g.integers(2, 4)); p = int(g.integers(d + 1, 8)); al = [f for f in itertools.combinations(range(p), d) if g.random() < .4] or [tuple(range(d))]
    M = len(al) + 5; row = lambda A: [int(j in A) for j in range(p)]; rows, lab = [], []
    neg = {A for e in al for q in range(d) for A in itertools.combinations(e, q)}; s = d + 1      # rows are repeated s times so that alpha=1 satisfies d*alpha < s
    for e in al: rows += [row(e)] * s; lab += [1] * s
    for A in neg: rows += [row(A)] * (M * s); lab += [0] * (M * s)
    R = rx.Rashomon(np.array(rows), np.array(lab), d, 1); assert R.opt == s * (len(al) - 1) + d + 1; R.rules(0)
    e = R.explain(0, 0, 0); tau = min(len(C) for q in range(p + 1) for C in itertools.combinations(range(p), q) if all(set(C) & set(f) for f in al)); R.close()
    assert bin(e[0]).count('1') == tau; return 1
def mono(seed):
    g = np.random.default_rng(seed); X = (g.random((60, 6)) < .5).astype(np.uint8); y = ((X[:, 0] & X[:, 1]) ^ (g.random(60) < .2)).astype(np.uint8); R = rx.Rashomon(X, y, 3, 1); R.counter(4); x = rx.mask(X[0]); k = 0
    s = [R.support(x, 0, S).sum() for S in range(64)]
    for S in range(64):
        for j in range(6): assert s[S] <= s[S | 1 << j]; k += 1
    R.close(); return k
if __name__ == '__main__':
    w, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); print(w, 'ok', sum(globals()[w](s) for s in range(a, b)))
