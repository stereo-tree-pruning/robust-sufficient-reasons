"""OpenML tables -> binary features with raw-feature groups. Thresholds come from a small boosted model fitted on the training rows."""
import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
SETS = dict(heart=53, diabetes=37, german=31, ilpd=1480, blood=1464, breast=15, tictactoe=50, churn=40701, compas=42192, spambase=44, heloc=45023, bank=1461, credit=42477, adult=1590, mushroom=24, magic=1120)
def raw(name):
    f = os.path.join(D, name + '.pkl')
    if not os.path.exists(f):
        from sklearn.datasets import fetch_openml
        b = fetch_openml(data_id=SETS[name], as_frame=True, parser='liac-arff', data_home=os.path.join(D, 'openml')); X, y = b.data, b.target
        pd.to_pickle((X, y), f)
    X, y = pd.read_pickle(f); y = pd.Series(pd.factorize(y, sort=True)[0]); X = X.reset_index(drop=True); k = y.isin(y.value_counts().index[:2]); X, y = X[k].reset_index(drop=True), y[k]
    y = (y == y.max()).astype(np.uint8).to_numpy(); return X.loc[:, X.nunique(dropna=False) > 1], y
class Binarizer:
    """At most pmax columns, chosen by the split gain of a boosted ensemble of depth-2 trees."""
    def fit(s, X, y, pmax, seed=0):
        from sklearn.ensemble import GradientBoostingClassifier
        s.names = list(X.columns); cand = []; M = []
        for g, c in enumerate(X.columns):
            v = X[c]
            if v.dtype.kind in 'biuf' and v.nunique() > 2: a = v.astype(float).fillna(v.astype(float).median()).to_numpy(); M.append(a); cand.append((g, 'num', None))
            else:
                v = v.astype(str); lv = v.value_counts()
                if len(lv) == 2: lv = lv[1:]
                for l in lv.index[:12]: M.append((v == l).to_numpy(float)); cand.append((g, 'cat', l))
        s.med = {g: float(X.iloc[:, g].astype(float).median()) for g, k, _ in cand if k == 'num'}
        m = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=.1, subsample=min(1., 8000 / len(y)), random_state=seed).fit(np.column_stack(M), y); gain = {}
        for e in m.estimators_[:, 0]:
            t = e.tree_
            for u in np.flatnonzero(t.feature >= 0):
                l, r = t.children_left[u], t.children_right[u]; w = t.weighted_n_node_samples
                q = w[u] * t.impurity[u] - w[l] * t.impurity[l] - w[r] * t.impurity[r]; g, k, lv = cand[t.feature[u]]
                key = (g, k, float(t.threshold[u]) if k == 'num' else lv); gain[key] = gain.get(key, 0) + q
        keep = sorted(gain, key=lambda k: -gain[k])[:pmax]; s.cols = sorted(keep, key=lambda k: (k[0], k[1], k[2] if k[1] == 'num' else str(k[2])))
        old = sorted({c[0] for c in s.cols}); s.raw = [s.names[g] for g in old]; s.grp = np.array([old.index(c[0]) for c in s.cols]); s.typ = np.array([int(c[1] == 'num') for c in s.cols]); s.ord = np.zeros(len(s.cols), int)
        for g in set(s.grp): i = np.flatnonzero(s.grp == g); s.ord[i] = np.arange(len(i))
        s.full = np.zeros(len(s.cols), int)
        for g in set(s.grp[s.typ == 0]): i = np.flatnonzero((s.grp == g) & (s.typ == 0)); s.full[i] = int(len(i) == X.iloc[:, old[g]].astype(str).nunique())
        return s
    def transform(s, X):
        out = []
        for g, k, v in s.cols: c = X.iloc[:, g]; out.append((c.astype(float).fillna(s.med[g]).to_numpy() <= v) if k == 'num' else (c.astype(str) == v).to_numpy())
        return np.column_stack(out).astype(np.uint8)
if __name__ == '__main__':
    for n in SETS:
        try: X, y = raw(n); print(f'{n:10s} {X.shape} positive {y.mean():.3f} missing {X.isna().any(axis=1).mean():.2f}')
        except Exception as e: print(n, 'FAILED', repr(e)[:150])
