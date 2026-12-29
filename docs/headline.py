"""Explanations that are still valid after retraining (block of Table 3 for inputs with a certificate at a slack of 0.5% of the rows). usage: python docs/headline.py"""
import os, re, json, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TH = dict(light=dict(bg='#ffffff', ink='#191919', sec='#666666', grid='#e7e7e7', blue='#3965bb', orange='#e0813c', aqua='#2fa08c'), dark=dict(bg='#0d1117', ink='#efefef', sec='#9c9c9c', grid='#303030', blue='#5b86dc', orange='#d9793a', aqua='#2fa08c'))
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'], 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True})
def num(s): return float(re.sub(r'\\$|\\^.*|\\\\%|,', '', s.replace('$-$', '-')).strip())
def table(name): return [[c.strip() for c in l.split('&')] for l in open(os.path.join(H, 'tables', name + '.tex'), encoding='utf8').read().replace('\\midrule', '').replace('\\\\', '\n').split('\n') if '&' in l]
def axes(a, t, axis='x'):
    a.tick_params(length=0, colors=t['sec']); a.grid(axis=axis, color=t['grid'], lw=.8); a.spines['bottom'].set_color(t['grid']); a.set_facecolor('none')
def legend(f, t, items, x, y):
    f.legend(handles=[plt.Line2D([], [], marker=m, color=t[c] if m == 'none' else 'none', lw=2, ls=ls, markerfacecolor=t[c], markeredgecolor='none', markersize=9, label=l) for l, c, m, ls in items], loc='upper left', bbox_to_anchor=(x, y), ncol=len(items), frameon=False, labelcolor=t['ink'], handletextpad=.4, columnspacing=1.8, borderaxespad=0, borderpad=0, handlelength=1.4)
def title(f, t, s, sub): f.text(.012, .985, s, ha='left', va='top', fontsize=14.5, fontweight='bold', color=t['ink']); f.text(.012, .9, sub, ha='left', va='top', fontsize=11, color=t['sec'])
def dot(a, t, x, y, c, s=95): a.scatter(x, y, s=s, color=t[c], edgecolor=t['bg'], lw=1.6, zorder=4, clip_on=False)
B = table('methods'); K = [i for i, r in enumerate(B) if 'Smallest for the deployed tree' in r[0]][-1]; S = [r for r in B[K:] if r[0].startswith(("Deployed tree's, padded", 'Certified')) or r is B[K]]; assert len(S) == 3 and '0.5' in S[2][0]
X = ['columns in another order', '1% of the rows deleted', '5% of the rows deleted', '10% of the rows deleted', 'bootstrap sample', 'CART on a bootstrap sample']; V = [[num(c) for c in r[5:11]] for r in S]
def draw(t):
    f, a = plt.subplots(figsize=(9.6, 4.1)); f.subplots_adjust(left=.27, right=.965, top=.7, bottom=.12); axes(a, t); title(f, t, 'Certified explanations survive retraining', 'Share of explanations still sufficient for the retrained tree (%), mean over 16 data sets')
    for i, n in enumerate(X):
        a.plot([V[0][i], V[2][i]], [-i, -i], color=t['grid'], lw=2.5, zorder=2)
        for j, c, s in ((0, 'orange', 95), (1, 'aqua', 95), (2, 'blue', 150)): dot(a, t, V[j][i], -i, c, s)
        if i > 2: a.text(V[0][i] - 1.2, -i, f'{V[0][i]:.0f}', ha='right', va='center', fontsize=10, color=t['sec']); a.text(V[2][i] + 1.4, -i, f'{V[2][i]:.0f}', ha='left', va='center', fontsize=10, color=t['ink'])
    a.set_yticks([-i for i in range(6)], X, color=t['ink']); a.set_ylim(-5.5, .5); a.set_xlim(45, 102); a.set_xticks(range(50, 101, 10))
    legend(f, t, [('certified', 'blue', 'o', ''), ('one tree, padded to the same length', 'aqua', 'o', ''), ('one tree, smallest', 'orange', 'o', '')], .012, .82); return f
for mode, t in TH.items(): f = draw(t); f.savefig(os.path.join(H, 'docs', f'headline-{mode}.png'), dpi=190, transparent=True); plt.close(f)
