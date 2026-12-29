"""tables/slack.tex from the raw explanations of the main experiment: certified explanations by slack, over all inputs that have one (same averages as own_coverage in tables.py)."""
import json, os, glob, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(R, 'results')
src = open(os.path.join(R, 'src', 'tables.py'), encoding='utf8').read().split('\n')[:6]; ns = {'__file__': os.path.join(R, 'src', 'tables.py'), '__name__': 'x'}; exec('\n'.join(src), ns); d = ns['d']   # loading and unit conversion of tables.py, unchanged
d = d.assign(cov=d['size'].notna()); u = d.groupby(['method', 'data'])[['cov', 'size', 'boot', 'cart']].mean().groupby('method').mean(); o = json.load(open(os.path.join(RES, 'numbers.json')))['own_coverage']
for m in u.index:
    if m in o: assert abs(u.boot[m] - o[m]['boot']) < 1e-9 and abs(u['cov'][m] - o[m]['cov']) < 1e-9, m
f = lambda m: f"{100 * u['cov'][m]:.0f} & {u['size'][m]:.2f} & {100 * u.boot[m]:.0f} & {100 * u.cart[m]:.0f}" + r'\\'
L = [f'{s} & ' + f('robust' + s) for s in ('0', '0.1', '0.25', '0.5', '1')] + [r'\midrule deployed tree & ' + f('single')]
open(os.path.join(R, 'tables', 'slack.tex'), 'w', newline='\n').write('\\begin{tabular}{lrrrr}\\toprule slack & exists & & \\multicolumn{2}{c}{valid (\\%)}\\\\\\cmidrule(lr){4-5} (\\% rows) & (\\%) & size & bootstrap & CART\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\\end{tabular}\n'); print('\n'.join(L))
