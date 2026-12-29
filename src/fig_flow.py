"""Flow of Algorithm 1 on the example of Figure 1 (breast cancer data, split 0, test input 2). All numbers are recomputed here."""
from figures import *; from flow import Flow; import rx; from common import Task
K = Task('breast', 0); i = 2; x, c = K.x[i], K.c[i]; P, N, W, Y = K.R.rules(9); DEL = 2; NM = dict(Clump_Thickness='clump thickness', Cell_Size_Uniformity='cell size', Cell_Shape_Uniformity='cell shape', Single_Epi_Cell_Size='epithelial size', Bare_Nuclei='bare nuclei', Bland_Chromatin='chromatin'); best = {}
def conf(p, q): return sum(1 << g for g in {int(K.R.grp[b]) for b in rx.bits((p & ~x) | (q & x))})
for u in np.argsort(W, kind='stable'):
    if Y[u] != c: best.setdefault(conf(int(P[u]), int(N[u])), u)
rows, C_ = [], []
for cf, u in sorted(best.items(), key=lambda t: (W[t[1]], bin(t[0]).count('1'))):
    if not any(m & ~cf == 0 for m in C_): C_.append(cf); rows.append((int(W[u]), cf, u))
rows = [r for r in rows if r[0] <= 31]; S = K.R.explain(x, c, DEL)[0]; rad = int(K.R.radius(x, c, S)); opt = K.R.opt; name = lambda g: NM[K.B.raw[g]]; assert (opt, rad, [name(g) for g in rx.bits(S)]) == (27, 3, ['cell shape', 'bare nuclei']) and all(cf & S for w, cf, _ in rows if w <= opt + DEL) and min(w for w, cf, _ in rows if not cf & S) == opt + rad
def lit(b, yes): g, _, t = K.B.cols[b]; return f'{NM[K.B.names[g]]} {"≤" if yes else ">"} {t:g}'
def rule(u): return ', '.join([lit(b, 1) for b in rx.bits(int(P[u]))] + [lit(b, 0) for b in rx.bits(int(N[u]))])
u = rows[1][2]; on = np.ones(K.n, bool)
for b in rx.bits(int(P[u])): on &= K.A[:, b] == 1
for b in rx.bits(int(N[u])): on &= K.A[:, b] == 0
err = int((K.y[on] != Y[u]).sum()); f_ = rows[1][0] - K.al - err; print([(w, rule(u)) for w, _, u in rows], 'f', f_, 'err', err)
OR, BL, AQ = C['orange'], C['blue'], C['aqua']; d = Flow(FULL, 2.02)
# compile
d.head(0, 1.6, 'a', 'Compile once', ic='data-sheet'); d.text(.05, 1.71, f'{K.n} training rows, trees of depth ≤ {K.R.d}', 6, SEC, 'left')
def tri(X, Y_): d.a.add_patch(plt.Polygon([(X, Y_), (X - .17, Y_ - .25), (X + .17, Y_ - .25)], closed=True, fc=TINT['grey'], ec='#8b93a0', lw=.6, zorder=2)); d.text(X, Y_ - .17, 'rest', 5.6, SEC)
n1, n2, lf = (.86, 1.49), (.6, 1.14), (.34, .79)
for p, q, on_ in ((n1, n2, 1), (n2, lf, 1), (n1, (1.16, 1.23), 0), (n2, (.9, .88), 0)): d.a.plot([p[0], q[0]], [p[1], q[1]], color=OR if on_ else '#a9b0bb', lw=2.4 if on_ else .7, zorder=1)
tri(1.16, 1.23); tri(.9, .88); L = [lit(b, 1) for b in rx.bits(int(P[u]))]
for p, s in zip((n1, n2), L): d.text(*p, s, 6, bbox=dict(boxstyle='square,pad=.28', fc=TINT['orange'], ec=OR, lw=.7))
d.text(*lf, 'benign', 6, 'white', weight='bold', bbox=dict(boxstyle='round,pad=.28,rounding_size=.35', fc=OR, ec='none'))
d.area(0, .04, 1.6, .5, PALE); d.text(.05, .45, 'cheapest tree with this rule:', 6, SEC, 'left'); d.text(.05, .29, r'$W=f(\pi)+\alpha+\mathrm{errors}$', 6.6, ha='left'); d.text(.05, .13, f'{rows[1][0]} = {f_} + {K.al} + {err}', 6.4, ha='left')
# rules against the input
d.line((1.44, 1.14), (1.76, 1.14))
x0, x1, xc, st, y0, h = 1.98, 2.1, 4.33, .165, 1.29, .15; F = [g for g in range(len(K.B.raw)) if any(cf >> g & 1 for _, cf, _ in rows)]
d.head(1.8, 3.56, 'b', 'Rules that say “benign”'); d.icon('microscope', 1.93, 1.63, .19); d.text(2.1, 1.63, 'the test input $x$ is predicted malignant;', 6, ha='left'); d.a.plot(2.13, 1.51, 'o', ms=4.6, color=INK, mec='none'); d.text(2.2, 1.51, 'marks where $x$ breaks the rule', 6, ha='left')
for k in range(0, len(rows), 2): d.area(1.8, y0 - h * k - h / 2, 3.44, h, PALE)
for j, g in enumerate(F):
    if S >> g & 1: d.a.add_patch(plt.Rectangle((xc + st * j - .075, y0 - h * (len(rows) - .5)), .15, h * len(rows), fc=TINT['aqua'], ec=AQ, lw=.6, zorder=1))
    d.text(xc + st * j - .02, y0 + .105, name(g), 5.9, DARK['aqua'] if S >> g & 1 else INK, 'left', 'bottom', check=False, rotation=41, rotation_mode='anchor')
d.text(x0, y0 + .13, '$W$', 6.6, ha='right'); cut = sum(w <= opt + DEL for w, _, _ in rows)
for k, (w, cf, u) in enumerate(rows):
    y = y0 - h * k; hit = w > opt + DEL; first = hit and not any(not q & S for _, q, _ in rows[:k]); d.text(x0, y, str(w), 6.2, SEC if hit and not first else INK, 'right'); d.text(x1, y, rule(u), 5.9, SEC if hit and not first else INK, 'left')
    for j, g in enumerate(F):
        if cf >> g & 1: d.dot(xc + st * j, y, INK if not hit else C['grey'], 4.6)
yc = y0 - h * (cut - .5); d.a.plot([1.8, 5.24], [yc, yc], color=INK, lw=.8, ls=(0, (4, 2)), zorder=3)
d.text(1.82, .1, f'dashed: optimum {opt} + slack $\\Delta={DEL}$; more expensive rules do not constrain $S$', 6, SEC, 'left')
# answer
X = 5.56; d.head(X, 1.44, 'c', 'Explanation'); d.text(X + .04, 1.44, 'smallest set that hits every\nrow above the dashed line:', 6, SEC, 'left')
ya, yb = y0 - h * (cut - 1), y0 - h * cut; d.line((5.28, ya), (5.5, ya)); d.line((5.28, yb), (5.5, yb)); d.a.add_patch(plt.Rectangle((X, ya - .07), 1.44, .14, fc=TINT['aqua'], ec=AQ, lw=.6, zorder=1)); d.text(X + .05, ya, '$S$ = {cell shape, bare nuclei}', 6, ha='left')
d.text(X + .05, yb - .005, f'first row missed: radius {opt + rad} − {opt} = {rad}', 6, ha='left')
d.icon('guarantee', X + .13, .5, .21); d.text(X + .3, .52, f'< {rad} rows changed: $S$ holds\nfor every optimal tree', 6, ha='left'); d.text(X + .3, .22, f'{rad} copies of one row: some\noptimal tree breaks $S$', 6, ha='left')
p = d.check(); print(*p, sep='\n'); save(d.f, 'fig3_flow'); assert not p
