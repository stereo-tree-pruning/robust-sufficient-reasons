"""Splitting one leaf of an optimal tree costs alpha plus the net number of rows it turns wrong: upper bound on every radius."""
import sys, numpy as np, json, rx
from common import *
def run(name):
    K = Task(name, 0, ntest=100); R, T = K.R, K.T; tot = eq = emp = 0; L = []
    def walk(u, P, N, ix):
        if T.feat[u] < 0: L.append((P, N, ix, T.lab[u])); return
        f = T.feat[u]; v = K.A[ix, f].astype(bool); walk(T.L[u], P, N | 1 << int(f), ix[~v]); walk(T.R[u], P | 1 << int(f), N, ix[v])
    walk(0, 0, 0, np.arange(K.n)); cand = []
    for P, N, ix, lab in L:
        if bc(P) + bc(N) >= K.d: continue
        for f in range(R.p):
            if (P | N) >> f & 1: continue
            for v in (0, 1):
                m = K.y[ix][K.A[ix, f] == v]; cand.append((P | (v << f), N | ((1 - v) << f), lab, K.al + int((m == lab).sum()) - int((m != lab).sum()), len(m)))
    def sat(P, N):
        for g in range(R.G):
            j = np.flatnonzero(K.B.grp == g); pos = [b for b in j if P >> int(b) & 1]; neg = [b for b in j if N >> int(b) & 1]
            if K.B.typ[j[0]]:
                if pos and neg and max(K.B.ord[b] for b in neg) >= min(K.B.ord[b] for b in pos): return False
            elif len(pos) > 1 or (not pos and K.B.full[j[0]] and len(neg) == len(j)): return False
        return True
    cand = [c for c in cand if sat(c[0], c[1])]
    for i in range(len(K.x)):
        x, c = K.x[i], K.c[i]
        for S in {K.single(i), (R.explain(x, c, int(.0025 * K.n)) or [0])[0], (R.explain(x, c, int(.005 * K.n)) or [0])[0]}:
            b = [(q, m) for P, N, lab, q, m in cand if lab == c and not any(S >> int(K.B.grp[f]) & 1 for f in rx.bits((P & ~x) | (N & x)))]
            if not b: continue
            r = R.radius(x, c, S); lo = min(b); assert r <= max(lo[0], 0) or r == R.delta + 1, (name, i, S, r, lo); tot += 1; eq += r == lo[0]; emp += any(m == 0 for _, m in b)
    R.close(); return name, tot, eq, emp
if __name__ == '__main__':
    r = [run(n) for n in sys.argv[1:]]; [print(*q) for q in r]
