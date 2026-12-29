"""Tightness on real data: insert the witness row r and r+1 times, retrain from scratch, and check what the optimal trees say."""
import sys, numpy as np, pandas as pd, rx
from common import *
def run(name, seed=0):
    K = Task(name, seed, ntest=40); R = K.R; rows = []
    for i in range(len(K.x)):
        for m, S in (('single', K.single(i)), ('robust0.25', (R.explain(K.x[i], K.c[i], int(.0025 * K.n)) or [None])[0])):
            if S is None: continue
            w = K.witness(K.x[i], K.c[i], S); r = R.radius(K.x[i], K.c[i], S)
            if w is None: continue
            assert w[0] == r; z = np.array([w[1] >> j & 1 for j in range(R.p)], np.uint8); o = {}
            for a in sorted({max(r - 1, 0), r, r + 1}):
                Q = K.build(np.vstack([K.A, np.repeat(z[None], a, 0)]), np.r_[K.y, np.full(a, w[2], np.uint8)]); Q.rules(0); T = Q.tree()
                o[a] = (Q.radius(K.x[i], K.c[i], S) == 0, K.ok(Q.tree_conf(T, K.x[i], K.c[i]), S)); Q.close()   # (some optimal tree breaks S, the returned tree keeps S)
            if r > 0: assert not o[r - 1][0]
            assert o[r][0] and not o[r + 1][1]; rows.append(dict(data=name, method=m, inst=i, r=r, n=K.n))
    pd.DataFrame(rows).to_csv(f'../results/adv_{name}.csv', index=False); print(name, 'tight on', len(rows), 'explanations; median rows needed', pd.DataFrame(rows).groupby('method').r.median().to_dict(), flush=True); R.close()
if __name__ == '__main__': [run(n) for n in sys.argv[1:]]
