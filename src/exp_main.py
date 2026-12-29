"""Main experiment: size, radius, support and survival after retraining for every explanation method."""
import sys, os, time, numpy as np, pandas as pd, rx
from common import *
KINDS = ['perm', 'del0.25', 'del1', 'del5', 'del10', 'boot']; REPS = 10; LV = [0, .001, .0025, .005, .01]
def run(name, seed):
    t0 = time.time(); K = Task(name, seed); R, n = K.R, K.n; full = (1 << R.G) - 1; N = len(K.x); E = {}
    sg = [K.single(i) for i in range(N)]; E['single'] = sg; fr = [R.frontier(K.x[i], K.c[i]) for i in range(N)]
    E['same_size'] = [fr[i][1][bc(sg[i])] if fr[i][0][bc(sg[i])] > R.radius(K.x[i], K.c[i], sg[i]) else sg[i] for i in range(N)]   # keep the deployed tree's own explanation on ties
    for f in LV:
        e = [R.explain(K.x[i], K.c[i], int(f * n)) for i in range(N)]; E[f'robust{f*100:g}'] = [v and v[0] for v in e]; E[f'greedy{f*100:g}'] = [v and v[1] for v in e]
    D = int(.0025 * n); h = R.counter(D); tr = [R.sample(1000 * seed + j) for j in range(100)]
    for m in (10, 100):
        o = []
        for i in range(N): v = [q for t in tr[:m] for q in R.tree_conf(t, K.x[i], K.c[i])]; e = rx.hitting(v) if v else (0, 0); o.append(e and e[0])
        E[f'sample{m}'] = o
    sh = K.shapley(); kk = [E['robust0.25'][i] for i in range(N)]
    E['shap'] = [None if kk[i] is None else sum(1 << g for g in sh[i][:bc(kk[i])]) for i in range(N)]
    # length control: the deployed tree's explanation padded to the same length with the most important forest features
    from sklearn.ensemble import RandomForestClassifier
    imp = np.bincount(K.B.grp, RandomForestClassifier(200, min_samples_leaf=5, random_state=seed, n_jobs=3).fit(K.A, K.y).feature_importances_, minlength=R.G); top = [int(g) for g in np.argsort(-imp)]
    for lv in ('0.25', '0.5'):
        o = []
        for i in range(N):
            if E['robust' + lv][i] is None: o.append(None); continue
            S, k = sg[i], bc(E['robust' + lv][i])
            for g in top:
                if bc(S) >= k: break
                S |= 1 << g
            o.append(S)
        E['pad' + lv] = o
    rows = {(m, i): dict(data=name, split=seed, inst=i, method=m, size=np.nan if S is None else bc(S), radius=np.nan if S is None else R.radius(K.x[i], K.c[i], S)) for m, L in E.items() for i, S in enumerate(L)}
    for m, L in E.items():
        for i in range(min(N, 50)):
            if L[i] is not None and not m.startswith('greedy'): rows[m, i]['support'] = R.support(K.x[i], K.c[i], L[i]).sum() / h.sum()
    flip = {}
    from sklearn.tree import DecisionTreeClassifier
    for k in KINDS + ['cart']:
        ok = {q: 0 for q in rows}; fl = np.zeros(N)
        for r in range(REPS):
            ix = np.arange(n) if k == 'perm' else K.retrain('boot' if k == 'cart' else k, r)
            if k == 'perm': T = K.permuted(r)
            elif k == 'cart':
                t = DecisionTreeClassifier(max_depth=K.d, ccp_alpha=K.al / n, random_state=0).fit(K.A[ix], K.y[ix]).tree_; T = rx.Tree([np.where(t.children_left < 0, -1, t.feature), t.value[:, 0].argmax(1), t.children_left, t.children_right])
            else: Q = K.build(K.A[ix], K.y[ix]); T = Q.tree(); Q.close()
            for i in range(N):
                cf = R.tree_conf(T, K.x[i], K.c[i]); fl[i] += 0 in cf
                for m, L in E.items():
                    if L[i] is not None: ok[m, i] += K.ok(cf, L[i])
        for q in rows: rows[q][k] = ok[q] / REPS if E[q[0]][q[1]] is not None else np.nan
        flip[k] = fl / REPS
    # theorem on real data: random edits within the budget never break a certified explanation
    for i in range(N):
        for f in LV[2:]: assert np.isnan(rows[f'robust{f*100:g}', i]['size']) or rows[f'robust{f*100:g}', i]['del0.25'] == 1
    df = pd.DataFrame(rows.values()); df['n'] = n; df['alpha'] = K.al; df.to_csv(f'../results/main_{name}_{seed}.csv', index=False)
    uni = [R.radius(K.x[i], K.c[i], full) for i in range(N)]
    pd.DataFrame(dict(data=name, split=seed, inst=range(N), unanimity=uni, n=n, alpha=K.al, G=R.G, **{'flip_' + k: v for k, v in flip.items()}, **{f'r{k}': [fr[i][0][k] if k < len(fr[i][0]) else fr[i][0][-1] for i in range(N)] for k in range(0, 13)})).to_csv(f'../results/front_{name}_{seed}.csv', index=False)
    print(name, seed, f'acc {K.acc:.3f} opt {R.opt} leaves {K.T.leaves} trees(.25%) {h.sum():.3g} rules {R.nrules} time {time.time()-t0:.0f}s', flush=True); R.close()
if __name__ == '__main__':
    for s in sys.argv[1].split(','): 
        for nm in sys.argv[2:]: run(nm, int(s))
