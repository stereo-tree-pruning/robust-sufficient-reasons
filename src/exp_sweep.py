"""Sensitivity to the leaf penalty, the depth and the number of columns."""
import sys, time, numpy as np, pandas as pd, rx
from common import *
DS = 'diabetes german churn compas spambase heloc magic adult'.split()
def one(name, seed, d, lam, p, tag):
    t = time.time(); K = Task(name, seed, d=d, lam=lam, pmax=p, ntest=100); R, n = K.R, K.n; t = time.time() - t; o = []
    Ts = []
    for r in range(5): ix = K.retrain('boot', r); Q = K.build(K.A[ix], K.y[ix]); Ts.append(Q.tree()); Q.close()
    for i in range(len(K.x)):
        S = K.single(i); e = R.explain(K.x[i], K.c[i], int(.0025 * n)); cf = [R.tree_conf(T, K.x[i], K.c[i]) for T in Ts]
        o.append(dict(single=bc(S), radius=R.radius(K.x[i], K.c[i], S) / n * 100, cov=e is not None, robust=np.nan if e is None else bc(e[0]), single_paired=np.nan if e is None else bc(S), boot_single=np.mean([K.ok(c, S) for c in cf]), boot_robust=np.nan if e is None else np.mean([K.ok(c, e[0]) for c in cf]), boot_single_paired=np.nan if e is None else np.mean([K.ok(c, S) for c in cf])))
    r = dict(tag=tag, data=name, split=seed, d=d, lam=lam, p=K.A.shape[1], pmax=p, acc=K.acc, leaves=K.T.leaves, rules=R.nrules, **pd.DataFrame(o).mean().to_dict()); R.close(); return r
if __name__ == '__main__':
    tag, names = sys.argv[1], sys.argv[2:] or DS; rows = []
    grid = dict(lam=[(4, l, 40) for l in (.0025, .005, .01, .02)], d=[(d, .005, 40) for d in (1, 2, 3, 5)], p=[(4, .005, p) for p in (10, 20, 60)])[tag]
    for nm in names:
        for s in range(3):
            for d, l, p in grid: rows.append(one(nm, s, d, l, p, tag))
    pd.DataFrame(rows).to_csv(f'../results/sweep_{tag}_{names[0]}.csv', index=False); print(tag, names, 'done', len(rows))
