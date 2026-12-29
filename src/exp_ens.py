"""Explanations that hold for bootstrap-retrained trees, the direct alternative when only resampling matters. usage: exp_ens.py SPLITS DATASET...
bootB: smallest set that is valid for the deployed tree and for B trees retrained on bootstrap samples (B = 5, 10, 25); none if one of these trees changes the prediction
sameB: for the same input the set of the same length with the largest radius (keeps the bootB set on ties of the radius)
Tested on the ten bootstrap samples of the main experiment, on ten samples without 5% of the rows and on ten CART trees; the samples used to build the sets are different ones.
Settings are those of the main experiment and were fixed before the first run."""
import sys, time, numpy as np, pandas as pd, rx
from common import *
from sklearn.tree import DecisionTreeClassifier
BS = (5, 10, 25); REPS = 10
def run(name, seed):
    t0 = time.time(); K = Task(name, seed); R, n, N = K.R, K.n, len(K.x); tc = time.time() - t0; t1 = time.time(); sg = [[q for q in R.tree_conf(K.T, K.x[i], K.c[i])] for i in range(N)]; conf = [list(v) for v in sg]; E = {}; tm = {}
    for b in range(max(BS)):
        ix = K.retrain('boot', 1000 + b); Q = K.build(K.A[ix], K.y[ix]); T = Q.tree(); Q.close()
        for i in range(N): conf[i] += R.tree_conf(T, K.x[i], K.c[i])
        if b + 1 in BS:
            o = []
            for i in range(N): e = rx.hitting(conf[i]) if conf[i] else (0, 0); o.append(e and e[0])
            E[f'boot{b + 1}'] = o; tm[b + 1] = time.time() - t1
    fr = [R.frontier(K.x[i], K.c[i]) for i in range(N)]
    for b in BS: E[f'same{b}'] = [None if S is None else fr[i][1][bc(S)] if fr[i][0][bc(S)] > R.radius(K.x[i], K.c[i], S) else S for i, S in enumerate(E[f'boot{b}'])]
    for lv in (.0025, .005): E[f'cert{lv * 100:g}'] = [v and v[0] for v in (R.explain(K.x[i], K.c[i], int(lv * n)) for i in range(N))]
    E['single'] = [rx.hitting(v)[0] if v else 0 for v in sg]
    rows = {(m, i): dict(data=name, split=seed, inst=i, method=m, size=np.nan if S is None else bc(S), radius=np.nan if S is None else R.radius(K.x[i], K.c[i], S), n=n, alpha=K.al, seconds=tm.get(int(m[4:]) if m[:4] in ('boot', 'same') else 0, np.nan)) for m, L in E.items() for i, S in enumerate(L)}
    for k in ('boot', 'del5', 'cart'):
        ok = dict.fromkeys(rows, 0)
        for r in range(REPS):
            ix = K.retrain('boot' if k == 'cart' else k, r)
            if k == 'cart': t = DecisionTreeClassifier(max_depth=K.d, ccp_alpha=K.al / n, random_state=0).fit(K.A[ix], K.y[ix]).tree_; T = rx.Tree([np.where(t.children_left < 0, -1, t.feature), t.value[:, 0].argmax(1), t.children_left, t.children_right])
            else: Q = K.build(K.A[ix], K.y[ix]); T = Q.tree(); Q.close()
            for i in range(N):
                cf = R.tree_conf(T, K.x[i], K.c[i])
                for m, L in E.items():
                    if L[i] is not None: ok[m, i] += K.ok(cf, L[i])
        for q in rows: rows[q][k] = ok[q] / REPS if E[q[0]][q[1]] is not None else np.nan
    pd.DataFrame(rows.values()).to_csv(f'../results/ens_{name}_{seed}.csv', index=False); print(name, seed, round(time.time() - t0), 's', flush=True); R.close()
if __name__ == '__main__':
    for s in sys.argv[1].split(','):
        for nm in sys.argv[2:]: run(nm, int(s))
