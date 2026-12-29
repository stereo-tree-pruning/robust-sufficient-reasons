"""Explanations that hold in at least a share q of the near-optimal trees (greedy deletion; support is monotone in S)."""
import sys, time, numpy as np, pandas as pd, rx
from common import *
def run(name, seed=0, N=60):
    K = Task(name, seed, ntest=N); N = len(K.x); R = K.R; D = int(.0025 * K.n); tot = R.counter(D).sum(); rows = []; Ts = []; t0 = time.time()
    for r in range(10): ix = K.retrain('boot', r); Q = K.build(K.A[ix], K.y[ix]); Ts.append(Q.tree()); Q.close()
    for i in range(N):
        x, c = K.x[i], K.c[i]; sup = lambda S: R.support(x, c, S).sum() / tot; cf = [R.tree_conf(T, x, c) for T in Ts]; full = (1 << R.G) - 1; u = sup(full)
        for q in (.5, .8, .9, .95, 1.):
            if u < q - 1e-12: rows.append(dict(data=name, inst=i, q=q, unanimity=u, size=np.nan)); continue
            S = full; t = time.time()
            for g in sorted(range(R.G), key=lambda g: sup(full & ~(1 << g)), reverse=True):
                if sup(S & ~(1 << g)) >= q - 1e-12: S &= ~(1 << g)
            e = R.explain(x, c, D); rows.append(dict(data=name, inst=i, q=q, unanimity=u, size=bc(S), support=sup(S), radius=R.radius(x, c, S), exact=bc(e[0]) if e else np.nan, boot=np.mean([K.ok(v, S) for v in cf]), sec=time.time() - t, n=K.n))
            if q == 1: assert e is not None and R.radius(x, c, S) > D
    pd.DataFrame(rows).to_csv(f'../results/support_{name}.csv', index=False); print(name, 'support done', f'{time.time()-t0:.0f}s', flush=True); R.close()
if __name__ == '__main__': [run(n) for n in sys.argv[1:]]
