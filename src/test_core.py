"""Brute force: enumerate every tree on tiny problems and compare with the compiled answers."""
import itertools, sys, numpy as np, rx
def trees(d, feats):
    out = [0, 1]
    if d: 
        for f in feats:
            sub = trees(d - 1, [g for g in feats if g != f]); out += [(f, a, b) for a in sub for b in sub]
    return out
def cost(t, X, y, al): return (al + int((y != t).sum())) if not isinstance(t, tuple) else cost(t[1], X[X[:, t[0]] == 0], y[X[:, t[0]] == 0], al) + cost(t[2], X[X[:, t[0]] == 1], y[X[:, t[0]] == 1], al)
def pred(t, z):
    while isinstance(t, tuple): t = t[1 + int(z[t[0]])]
    return t
def run(seed):
    g = np.random.default_rng(seed); kind = seed % 3
    if kind == 0: p, d, grp, typ, od, full = 3, 3, [0, 1, 2], [0]*3, [0]*3, [0]*3
    elif kind == 1: p, d, grp, typ, od, full = 4, 2, [0, 0, 1, 2], [1, 1, 0, 0], [0, 1, 0, 0], [0]*4      # two thresholds on one feature
    else: p, d, grp, typ, od, full = 4, 2, [0, 0, 1, 1], [0]*4, [0]*4, [1, 1, 0, 0]                         # complete one-hot pair, incomplete pair
    dom = [z for z in itertools.product((0, 1), repeat=p) if not (kind == 1 and z[0] and not z[1]) and not (kind == 2 and (z[0] + z[1] != 1 or z[2] + z[3] > 1))]
    n = int(g.integers(4, 14)); X = np.array([dom[i] for i in g.integers(0, len(dom), n)], np.uint8); y = (g.random(n) < .5).astype(np.uint8); al = int(g.integers(1, 3))
    TT = trees(d, list(range(p))); c = np.array([cost(t, X, y, al) for t in TT]); R = rx.Rashomon(X, y, d, al, grp, typ, od, full); assert R.opt == c.min()
    dl = int(g.integers(0, 5)); R.rules(dl); h = R.counter(dl); k = 0
    assert [int(v) for v in h] == [int((c == R.opt + s).sum()) for s in range(dl + 1)]
    t = R.tree(); assert (t.predict(X) != y).sum() + al * t.leaves == R.opt
    near = [i for i in np.flatnonzero(c <= R.opt + dl)]; PR = np.array([[pred(TT[i], z) for z in dom] for i in near]); cn = c[near]
    for _ in range(3): s = R.sample(int(g.integers(1 << 30))); assert (s.predict(X) != y).sum() + al * s.leaves <= R.opt + dl
    G = max(grp) + 1
    for x in dom:
        for cl in (0, 1):
            best = None; fr = {}
            for S in range(1 << G):
                ok = np.array([all(z[j] == x[j] for j in range(p) if S >> grp[j] & 1) for z in dom]); bad = (PR[:, ok] != cl).any(1)
                r = int(cn[bad].min() - R.opt) if bad.any() else dl + 1; assert R.radius(rx.mask(x), cl, S) == r, (seed, x, cl, S, r)
                fr[bin(S).count('1')] = max(fr.get(bin(S).count('1'), 0), r)
                sup = R.support(rx.mask(x), cl, S); assert int(sup.sum()) == int((~bad).sum())
                if r > dl and (best is None or bin(S).count('1') < best): best = bin(S).count('1')
                k += 1
            u, sets = R.frontier(rx.mask(x), cl); assert [int(v) for v in u] == [max(fr[j] for j in range(q + 1)) for q in range(G + 1)], (seed, x, cl, u, fr)
            assert all(R.radius(rx.mask(x), cl, a) == b and bin(a).count('1') <= q for q, (a, b) in enumerate(zip(sets, u)))
            e = R.explain(rx.mask(x), cl, dl); assert (e is None) == (best is None), (seed, x, cl)
            if e: assert bin(e[0]).count('1') == best and R.radius(rx.mask(x), cl, e[0]) > dl and R.radius(rx.mask(x), cl, e[1]) > dl
    R.close(); return k
if __name__ == '__main__': a, b = int(sys.argv[1]), int(sys.argv[2]); print('ok', sum(run(s) for s in range(a, b)), 'subset queries in', b - a, 'problems')
