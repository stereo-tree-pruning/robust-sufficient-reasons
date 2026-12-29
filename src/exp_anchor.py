"""Anchors (Ribeiro et al. 2018) on the deployed tree, precision target 0.95, over raw-feature cells."""
import sys, time, numpy as np, pandas as pd, rx
from common import *
from anchor import anchor_tabular
def run(name, seed=0, N=40):
    K = Task(name, seed, ntest=N); R = K.R; G = R.G; cols = [np.flatnonzero(K.B.grp == g) for g in range(G)]; Z = np.vstack([K.A, K.Q]); code = np.zeros((len(Z), G), int); dec = []
    for g, c in enumerate(cols): u, code[:, g] = np.unique(Z[:, c], axis=0, return_inverse=True); dec.append(u)
    def f(M): M = np.asarray(M).astype(int); out = np.zeros((len(M), R.p), np.uint8); [out.__setitem__((slice(None), cols[g]), dec[g][M[:, g]]) for g in range(G)]; return K.T.predict(out)
    ex = anchor_tabular.AnchorTabularExplainer(['0', '1'], [str(g) for g in range(G)], code[:K.n], {g: [str(j) for j in range(len(dec[g]))] for g in range(G)}); rows = []; t = time.time(); np.random.seed(0); L = []
    for i in range(N): e = ex.explain_instance(code[K.n + K.ix[i]], f, threshold=.95); L.append(sum(1 << int(j) for j in e.features()))
    t = time.time() - t; o = {k: np.zeros(N) for k in ('perm', 'del1', 'del5', 'del10', 'boot')}
    for k in o:
        for r in range(10):
            if k == 'perm': T = K.permuted(r)
            else: ix = K.retrain(k, r); Q = K.build(K.A[ix], K.y[ix]); T = Q.tree(); Q.close()
            o[k] += [K.ok(R.tree_conf(T, K.x[i], K.c[i]), L[i]) / 10 for i in range(N)]
    pd.DataFrame(dict(data=name, inst=range(N), size=[bc(S) for S in L], radius=[R.radius(K.x[i], K.c[i], L[i]) for i in range(N)], valid_self=[K.ok(R.tree_conf(K.T, K.x[i], K.c[i]), L[i]) for i in range(N)], n=K.n, sec=t / N, **o)).to_csv(f'../results/anchor_{name}.csv', index=False); print(name, 'anchor', round(t / N, 2), 's each', flush=True); R.close()
if __name__ == '__main__': [run(n) for n in sys.argv[1:]]
