import numpy as np, rx, data
from sklearn.model_selection import train_test_split
bc = lambda s: bin(s).count('1')
class Task:
    """One dataset and split: binarised data, the compiled class, the deployed optimal tree and the test inputs to explain."""
    def __init__(s, name, seed, d=4, lam=.005, pmax=40, ntest=200, top=.02):
        X, y = data.raw(name); a, b, s.y, s.yb = train_test_split(X, y, test_size=.2, random_state=seed, stratify=y); s.B = data.Binarizer().fit(a, s.y, pmax, seed)
        s.A, s.Q = s.B.transform(a), s.B.transform(b); s.n = len(s.A); s.d, s.name, s.seed = d, name, seed; s.al = max(1, round(lam * s.n))
        s.R = s.build(s.A, s.y); s.rules = s.R.rules(int(top * s.n)); s.T = s.R.tree(); s.pred = s.T.predict(s.Q); s.acc = float((s.pred == s.yb).mean())
        s.ix = np.random.default_rng(seed).permutation(len(s.Q))[:ntest]; s.x = [rx.mask(s.Q[i]) for i in s.ix]; s.c = [int(v) for v in s.pred[s.ix]]
    def build(s, A, y): return rx.Rashomon(A, y, s.d, s.al, s.B.grp, s.B.typ, s.B.ord, s.B.full)
    def retrain(s, kind, rep):
        g = np.random.default_rng([rep, int(1e4 * float(kind[3:])) if kind != 'boot' else 77, s.seed]); n = s.n
        ix = g.integers(0, n, n) if kind == 'boot' else np.sort(g.permutation(n)[int(float(kind[3:]) / 100 * n):]); return ix
    def permuted(s, rep):
        """Same rows, same objective, shuffled column order: only the choice among tied optimal trees can change."""
        o = np.random.default_rng([rep, 5]).permutation(s.A.shape[1]); Q = rx.Rashomon(s.A[:, o], s.y, s.d, s.al, s.B.grp[o], s.B.typ[o], s.B.ord[o], s.B.full[o]); T = Q.tree(); Q.close()
        T.feat = np.where(T.feat >= 0, o[np.maximum(T.feat, 0)], -1).astype(np.int32); return T
    def ok(s, conf, S): return all(q & S for q in conf)
    def single(s, i): v = s.R.tree_conf(s.T, s.x[i], s.c[i]); return rx.hitting(v)[0] if v else 0
    def witness(s, x, c, S):
        """Cheapest violating rule and a complete input that follows it, agrees with x on S and respects the raw features."""
        P, N, C, Y = s.rules
        for k in range(len(C)):
            if Y[k] == c: continue
            p, q = int(P[k]), int(N[k]); bad = (p & ~x) | (q & x); cf = 0
            for b in rx.bits(bad): cf |= 1 << int(s.B.grp[b])
            if cf & S: continue
            z = x
            for g in rx.bits(cf):
                j = np.flatnonzero(s.B.grp == g); pos = [b for b in j if p >> int(b) & 1]; neg = [b for b in j if q >> int(b) & 1]
                for b in j: z &= ~(1 << int(b))
                if s.B.typ[j[0]]: lo = max([s.B.ord[b] for b in neg], default=-1); on = [b for b in j if s.B.ord[b] > lo] if not pos else [b for b in j if s.B.ord[b] >= min(s.B.ord[u] for u in pos)]
                else: on = pos if pos else ([b for b in j if b not in neg][:1] if s.B.full[j[0]] else [])
                for b in on: z |= 1 << int(b)
            assert (z & p) == p and not (z & q); return int(C[k]) - s.R.opt, z, int(Y[k])
    def shapley(s, bg=100):
        """Exact interventional Shapley values of the deployed tree over raw features; returns features by |value|, largest first."""
        gs = sorted({int(s.B.grp[f]) for f in s.T.feat if f >= 0}); m = len(gs); back = s.A[np.random.default_rng(0).permutation(s.n)[:bg]]; from math import factorial as F
        w = np.array([F(k) * F(m - k - 1) / F(m) for k in range(m)]) if m else []; out = []
        cols = [np.flatnonzero(s.B.grp == g) for g in gs]; sub = np.arange(1 << m); size = np.array([bc(int(u)) for u in sub])
        for i in s.ix:
            Z = np.repeat(back[None], 1 << m, 0)
            for j, c in enumerate(cols): Z[np.ix_(sub >> j & 1 == 1, np.arange(len(back)), c)] = s.Q[i][c]
            v = s.T.predict(Z.reshape(-1, Z.shape[2])).reshape(1 << m, -1).mean(1); phi = []
            for j in range(m): u = sub[sub >> j & 1 == 0]; phi.append(float((w[size[u]] * (v[u | 1 << j] - v[u])).sum()))
            out.append([gs[j] for j in np.argsort(-np.abs(phi), kind='stable')])
        return out
