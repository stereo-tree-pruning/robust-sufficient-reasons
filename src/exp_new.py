"""Retraining that goes beyond the theorem: new rows arrive, the penalty changes, the binary tests are chosen again. usage: exp_new.py SPLITS DATASET...
grow g : the tree is deployed on a random part of the training rows and retrained when g% new rows have arrived (the penalty grows with the rows)
alpha f: same rows, penalty multiplied by f
rebin  : bootstrap sample, and the binary tests are chosen again on it (raw features are matched by name)
both   : 25% new rows and new binary tests
Every explanation keeps its raw features; it is valid if the new tree gives the old prediction for all inputs that agree with x on them."""
import sys, time, numpy as np, pandas as pd, rx, data
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from common import Task, bc
P, D, LAM, NT = 40, 4, .005, 100
def deploy(name, a, y, b, yb, seed):
    s = Task.__new__(Task); s.name, s.seed, s.d, s.y, s.yb = name, seed, D, y, yb; s.B = data.Binarizer().fit(a, y, P, seed); s.A, s.Q = s.B.transform(a), s.B.transform(b); s.n = len(s.A); s.al = max(1, round(LAM * s.n)); s.R = s.build(s.A, y); s.R.rules(int(.01 * s.n)); s.T = s.R.tree(); s.pred = s.T.predict(s.Q); s.ix = np.random.default_rng(seed).permutation(len(s.Q))[:NT]; s.x = [rx.mask(s.Q[i]) for i in s.ix]; s.c = [int(v) for v in s.pred[s.ix]]; return s
def explanations(K):
    N = len(K.x); E = dict(single=[K.single(i) for i in range(N)]); imp = np.bincount(K.B.grp, RandomForestClassifier(200, min_samples_leaf=5, random_state=K.seed, n_jobs=2).fit(K.A, K.y).feature_importances_, minlength=K.R.G); top = [int(g) for g in np.argsort(-imp)]
    for f, t in ((.0025, '0.25'), (.005, '0.5')):
        e = [K.R.explain(K.x[i], K.c[i], int(f * K.n)) for i in range(N)]; E['robust' + t] = [v and v[0] for v in e]; o = []
        for i in range(N):
            if e[i] is None: o.append(None); continue
            S = E['single'][i]
            for g in top:
                if bc(S) >= bc(e[i][0]): break
                S |= 1 << g
            o.append(S)
        E['pad' + t] = o
    return E
def check(K, E, ix_or_rows, y, al, B, b, rows, tag):
    """retrain on the raw rows, test every explanation against the new tree"""
    A = B.transform(ix_or_rows); R = rx.Rashomon(A, y, D, al, B.grp, B.typ, B.ord, B.full); T = R.tree(); Q = B.transform(b); old = {n: j for j, n in enumerate(K.B.raw)}; mp = [old.get(n, -1) for n in B.raw]
    for i in range(len(K.x)):
        cf = [sum(1 << mp[g] for g in rx.bits(q) if mp[g] >= 0) for q in R.tree_conf(T, rx.mask(Q[K.ix[i]]), K.c[i])]
        for m, L in E.items():
            if L[i] is not None: rows.append((K.name, K.seed, i, tag, m, bc(L[i]), all(q & L[i] for q in cf), 0 in cf, E['robust0.25'][i] is not None, E['robust0.5'][i] is not None))
    R.close()
def run(name, seed, reps=3):
    t0 = time.time(); X, y = data.raw(name); a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=seed, stratify=y); a = a.reset_index(drop=True); n = len(a); rows = []; K = deploy(name, a, ya, b, yb, seed); E = explanations(K)
    for f in (.5, .8, 1.25, 2.): check(K, E, a, ya, max(1, round(f * K.al)), K.B, b, rows, f'alpha{f:g}')
    for r in range(reps): ix = np.random.default_rng([seed, r, 1]).integers(0, n, n); z = a.iloc[ix].reset_index(drop=True); check(K, E, z, ya[ix], K.al, data.Binarizer().fit(z, ya[ix], P, seed + 100 * r + 1), b, rows, 'rebin'); check(K, E, z, ya[ix], K.al, K.B, b, rows, 'boot')
    K.R.close()
    for g in (.05, .25, 1.):
        for r in range(reps):
            ix = np.random.default_rng([seed, r, 2]).permutation(n); k = round(n / (1 + g)); z = a.iloc[ix].reset_index(drop=True); yz = ya[ix]; K = deploy(name, z.iloc[:k], yz[:k], b, yb, seed); E = explanations(K); check(K, E, z, yz, max(1, round(LAM * n)), K.B, b, rows, f'grow{100 * g:g}')
            if g == .25: check(K, E, z, yz, max(1, round(LAM * n)), data.Binarizer().fit(z, yz, P, seed), b, rows, 'both')
            K.R.close()
    pd.DataFrame(rows, columns='data split inst change method size valid flip cert25 cert50'.split()).to_csv(f'../results/new_{name}_{seed}.csv', index=False); print(name, seed, len(rows), round(time.time() - t0), 's', flush=True)
if __name__ == '__main__':
    for s in sys.argv[1].split(','):
        for nm in sys.argv[2:]: run(nm, int(s))
