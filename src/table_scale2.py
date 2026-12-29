"""results/scale2.jsonl -> tables/scale2.tex, results/numbers_scale2.json"""
import os, json, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); Z = pd.DataFrame([json.loads(l) for l in open(f'{R}/scale2.jsonl')]); Z['sec'] = Z.build + Z['compile']; Z['rows'] = [r if r else 0 for r in Z.get('rows', pd.Series(0, index=Z.index)).fillna(0)]
A = Z[~((Z.data == 'adult') & (Z.d == 4) & (Z.p <= 45))]; B = Z[(Z.data == 'adult') & (Z.d == 4) & (Z.p <= 45)].sort_values('n'); L = []; N = {}; assert not A.duplicated(['data', 'd']).any() and (A.groupby('d').size() == 16).all() and len(B) == 4
sec = lambda v: f'{v:.1f}' if v >= .095 else f'{v:.2f}'; row = lambda n, k, s, m, a, c, z, t: L.append(f'{n} & {k} & {s} & {m} & {a:.3f} & {c:.0f} & {z:.1f} & {t}' + r' \\')
for d, g in A.groupby('d'):
    N[f'd{d}'] = dict(p_max=int(g.p.max()), sec_median=g.sec.median(), sec_max=g.sec.max(), gb_max=g.gb.max(), acc=g.acc.mean(), train_acc=g.train_acc.mean(), cert=100 * g.cert.mean(), size=g['size'].mean(), ms_median=g.ms.median(), ms_max=g.ms.max(), slowest=g.loc[g.sec.idxmax(), 'data'])
    row(f'$d={d}$, 16 data sets', int(g.p.max()), f'{sec(g.sec.median())} ({sec(g.sec.max())})', f'{g.gb.max():.2f}', g.acc.mean(), 100 * g.cert.mean(), g['size'].mean(), f'{1000 * g.ms.mean():.0f}')
L[-1] += r'\midrule'
for _, r in B.iterrows(): N[f'adult {r.n}'] = dict(sec=r.sec, gb=r.gb, acc=r.acc, cert=100 * r.cert, size=r['size'], ms=r.ms, rules=int(r.rules)); row(f'Adult, $d=4$, {int(r.n):,} rows', int(r.p), sec(r.sec), f'{r.gb:.2f}', r.acc, 100 * r.cert, r['size'], f'{1000 * r.ms:.0f}')
open(f'{R}/../tables/scale2.tex', 'w', newline='\n').write('\\begin{tabular}{lrrrrrrr}\n\\toprule\n & $p$ & seconds & GB & acc. & cert.\\ (\\%) & size & $\\mu$s per input \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n'); json.dump(N, open(f'{R}/numbers_scale2.json', 'w'), indent=1); print(open(f'{R}/../tables/scale2.tex').read()); print(json.dumps(N))
