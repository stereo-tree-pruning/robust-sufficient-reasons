"""Does the radius tell in advance which explanations of the deployed tree fail? Smallest explanations of the deployed tree (method 'single' of exp_main.py), whose survival after retraining is already measured;
this script adds what can be read off the deployed tree alone: rows, purity and margin of the leaf that x reaches, and the smallest margin among the leaves that agree with the prediction on the explanation.
usage: exp_predict.py leaf SPLITS DATA... | exp_predict.py sum"""
import sys, glob, numpy as np, pandas as pd
def leaf(name, seed):
    from common import Task, rx; K = Task(name, seed); T = K.T; A = K.A.astype(bool); D = pd.read_csv(f'../results/main_{name}_{seed}.csv'); D = D[D.method == 'single'].sort_values('inst'); rows = {}
    def walk(u, ix): rows[u] = ix; T.feat[u] < 0 or (walk(T.L[u], ix[~A[ix, T.feat[u]]]), walk(T.R[u], ix[A[ix, T.feat[u]]]))
    walk(0, np.arange(K.n)); o = []
    for i, q in enumerate(K.ix):
        u = 0
        while T.feat[u] >= 0: u = T.R[u] if K.Q[q][T.feat[u]] else T.L[u]
        m = len(rows[u]); k = int((K.y[rows[u]] == T.lab[u]).sum()); o.append((m, k / max(m, 1), 2 * k - m))
    D[['leaf_rows', 'purity', 'margin']] = o; D.to_csv(f'../results/predict_{name}_{seed}.csv', index=False); K.R.close(); print(name, seed, len(D), flush=True)
def auc(s, y): r = pd.Series(s).rank().values; n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())
def table():
    from scipy.stats import wilcoxon; import json
    D = pd.concat([pd.read_csv(f) for f in glob.glob('../results/predict_*.csv')]); D['short'] = -D['size']; P = ['radius', 'margin', 'leaf_rows', 'purity', 'short', 'support']; out = {}
    for t in ('perm', 'del10', 'boot', 'cart'):
        for sub, E in (('all', D), ('first50', D[D.support.notna()]), ('radius>0', D[D.radius > 0])):
            R = []
            for (d, s), g in E.groupby(['data', 'split']):
                y = (g[t] >= .95).values
                if min(y.sum(), (~y).sum()) >= 5: R.append(dict(data=d, **{p: auc(g[p], y) for p in P if g[p].notna().all()}))
            if len({r['data'] for r in R}) < 5: continue
            R = pd.DataFrame(R); M = R.groupby('data').mean(); w = {p: float(wilcoxon(M.radius, M[p]).pvalue) for p in M.columns if p != 'radius'}; out[f'{t}|{sub}'] = dict(sets=len(M), splits=len(R), mean=M.mean().round(4).to_dict(), better={p: int((M.radius > M[p]).sum()) for p in w}, p=w); print(t, sub, len(M), len(R), M.mean().round(3).to_dict(), {p: (int((M.radius > M[p]).sum()), round(v, 4)) for p, v in w.items()})
    D['rel'] = 100 * D.radius / D.n; B = [('0', D.radius == 0), ('(0, 0.1]', (D.rel > 0) & (D.rel <= .1)), ('(0.1, 0.25]', (D.rel > .1) & (D.rel <= .25)), ('(0.25, 0.5]', (D.rel > .25) & (D.rel <= .5)), ('above 0.5', D.rel > .5)]
    for nm, k in B: g = D[k].groupby('data')[['perm', 'del10', 'boot', 'cart']].mean(); out['bin ' + nm] = dict(share=float(k.groupby(D.data).mean().mean()), sets=len(g), **(100 * g.mean()).round(2).to_dict()); print(nm, out['bin ' + nm])
    json.dump(out, open('../results/numbers_predict.json', 'w'), indent=1)
if __name__ == '__main__':
    if sys.argv[1] == 'sum': table()
    else: [leaf(d, int(s)) for d in sys.argv[3:] for s in sys.argv[2].split(',')]
