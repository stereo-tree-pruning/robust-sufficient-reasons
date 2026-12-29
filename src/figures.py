"""All figures, drawn from results/ and (Fig. 1) from two trees recomputed here. Vector PDF + PNG preview."""
from style import *
SHORT = dict(Clump_Thickness='clump thickness', Cell_Shape_Uniformity='cell shape', Single_Epi_Cell_Size='epithelial size', Bare_Nuclei='bare nuclei')
def example():
    """Two trees with the same objective on the Wisconsin breast data, one test patient."""
    import rx; from common import Task
    K = Task('breast', 0); i = 2; x, c = K.x[i], K.c[i]; S = K.single(i); w = K.witness(x, c, S); z = np.array([w[1] >> j & 1 for j in range(K.R.p)], np.uint8)
    Q = K.build(np.vstack([K.A, z[None]]), np.r_[K.y, np.uint8(w[2])]); T2 = Q.tree(); cost = lambda T: int((T.predict(K.A) != K.y).sum() + K.al * T.leaves); e = K.R.explain(x, c, int(.0025 * K.n))[0]
    assert cost(K.T) == cost(T2) == K.R.opt and w[0] == 0 and c == 1; names = lambda S: [K.B.raw[g] for g in rx.bits(S)]; assert names(S) == ['Clump_Thickness'] and names(e) == ['Cell_Shape_Uniformity', 'Bare_Nuclei']
    f = plt.figure(figsize=(FULL, 1.95)); ax = [f.add_axes(b) for b in ([0, 0, .335, .91], [.37, 0, .375, .91], [.80, .16, .195, .737])]; row = K.Q[K.ix[i]]
    def path(T, v):
        u, p = 0, [0]
        while T.feat[u] >= 0: u = T.R[u] if v[T.feat[u]] else T.L[u]; p.append(u)
        return p
    for a, T, v, col, ti in ((ax[0], K.T, row, C['blue'], ('a', 'Tree A (deployed), objective 27')), (ax[1], T2, z, C['orange'], ('b', 'Tree B, objective 27'))):
        P = path(T, v); a.axis('off'); panel(a, *ti, 0, .05); xs, k = {}, [0]
        def lay(u, d):          # leaves left to right; "yes" (value <= t) on the left
            if T.feat[u] < 0: xs[u] = (k[0], d); k[0] += 1; return
            lay(T.R[u], d + 1); lay(T.L[u], d + 1); xs[u] = ((xs[T.R[u]][0] + xs[T.L[u]][0]) / 2, d)
        lay(0, 0)
        for u in xs:
            if T.feat[u] < 0: continue
            for q, lab in ((T.R[u], 'yes'), (T.L[u], 'no')):
                on = u in P and q in P; a.plot([xs[u][0], xs[q][0]], [-xs[u][1], -xs[q][1]], color=col if on else '#a9b0bb', lw=2.4 if on else .7, zorder=1)
                if u == 0: a.text((xs[u][0] + xs[q][0]) / 2 + (-.26 if lab == 'yes' else .26), -.5, lab, fontsize=6.3, color=SEC, ha='right' if lab == 'yes' else 'left', va='center')
        for u, (px, d) in xs.items():
            if T.feat[u] < 0: s = 'malignant' if T.lab[u] else 'benign'; a.text(px, -d, s, ha='center', va='center', fontsize=6, bbox=dict(boxstyle='round,pad=.28,rounding_size=.35', fc=TINT['grey'] if u not in P else col, ec='none'), color='white' if u in P else INK, weight='bold' if u in P else 'normal', zorder=3)
            else: g, _, t = K.B.cols[T.feat[u]]; a.text(px, -d, f'{SHORT[K.B.names[g]]} ≤ {t:g}', ha='center', va='center', fontsize=6.1, bbox=dict(boxstyle='square,pad=.28', fc=TINT['blue' if col == C['blue'] else 'orange'] if u in P else 'white', ec=col if u in P else '#8b93a0', lw=.7), zorder=3)
        a.set_xlim(-.6, k[0] - .4); a.set_ylim(-max(d for _, d in xs.values()) - .3, .3)
    r = K.R.frontier(x, c)[0]; a = ax[2]; k = np.arange(1, len(r))
    a.fill_between(k, 0, r[1:], step='post', color=TINT['aqua'], lw=0); a.step(k, r[1:], where='post', color=C['aqua'], lw=1.3); a.plot(k, r[1:], 'o', ms=4.4, color=C['aqua'], clip_on=False, **DOT); a.set_xticks(k); a.set_xlabel('features in the explanation'); a.set_ylabel('largest radius (rows)'); panel(a, 'c', 'Best radius per length', -.3); a.axhline(K.al, color=INK, lw=.6, ls=(0, (4, 2))); a.text(9.2, K.al - .2, r'$\alpha=3$', fontsize=7, color=SEC, ha='right', va='top'); a.set_ylim(0, 8.8); a.set_xlim(.6, 9.3)
    json.dump(dict(n=K.n, alpha=K.al, opt=K.R.opt, frontier=[int(v) for v in r], radius_single=int(K.R.radius(x, c, S)), radius_pair=int(K.R.radius(x, c, e)), trees_opt=float(K.R.counter(0).sum()), refuted_by=float(K.R.counter(0).sum() - K.R.support(x, c, S).sum())), open(os.path.join(R, 'example.json'), 'w')); print(open(os.path.join(R, 'example.json')).read()); save(f, 'fig1_example')
def results():
    d = load('main_*_*.csv'); d['r'] = d.radius / d.n * 100; f, ax = plt.subplots(1, 3, figsize=(FULL, 1.95), gridspec_kw=dict(wspace=.36, left=.055, right=.995, bottom=.17, top=.91))
    k5 = d[d.method == 'robust0.25'].set_index(['data', 'split', 'inst'])['size'].notna(); same = pd.MultiIndex.from_frame(d[['data', 'split', 'inst']]); d['paired'] = k5.reindex(same).values
    a = ax[0]; g = np.linspace(0, 1.0, 201); 
    for m, c, ls, nm in (('single', C['orange'], '-', 'deployed tree'), ('pad0.25', C['violet'], (0, (4, 1.5)), 'padded'), ('robust0.25', C['blue'], '-', r'certified, $\Delta=0.25\%$')):
        q = d[(d.method == m) & d.paired]; F = np.mean([[(v > t).mean() for t in g] for _, v in q.groupby('data').r], 0); a.plot(g, F * 100, color=c, ls=ls, label=nm)
    a.plot([.5, .5], [0, 68], color=INK, lw=.6, ls=(0, (4, 2))); a.text(.52, 60, r'$\alpha$', fontsize=7.2); a.set_xlabel('inserted rows (% of training rows)'); a.set_ylabel('explanations not yet refutable (%)'); a.set_ylim(0, 102); a.set_xlim(0, 1); a.legend(loc='upper right', bbox_to_anchor=(1.02, 1.02), handlelength=1.6, labelspacing=.25, borderaxespad=0)
    k = d[d.method == 'robust0.5'].set_index(['data', 'split', 'inst'])['size'].notna(); q = d.set_index(['data', 'split', 'inst']); q = q[k.reindex(q.index).values]; h = q.groupby(['method', 'data'])[['size', 'boot']].mean().groupby('method').mean()
    an = load('anchor_*.csv').set_index(['data', 'inst']); ok = k.xs(0, level='split'); an = an[ok.reindex(an.index).values]; h.loc['anchor'] = an.groupby('data')[['size', 'boot']].mean().mean()
    a = ax[1]; m = ['robust0', 'robust0.1', 'robust0.25', 'robust0.5']; a.plot(h.loc[m, 'size'], h.loc[m, 'boot'] * 100, '-o', color=C['blue'], ms=5, **DOT)
    for q_, t in zip(m, ('0', '0.1%', '0.25%', r'$\Delta=0.5\%$')): a.annotate(t, (h.loc[q_, 'size'], h.loc[q_, 'boot'] * 100), xytext=(-3, 3.5), textcoords='offset points', ha='right', fontsize=6.3, color=DARK['blue'])
    for q_, mk, c, t, off, ha in (('single', 'o', C['orange'], 'deployed tree', (0, -11), 'center'), ('pad0.25', 'D', C['violet'], '', (5, -4), 'left'), ('pad0.5', 'D', C['violet'], 'padded', (0, -10), 'center'), ('shap', 's', C['grey'], 'SHAP', (5, -4), 'left'), ('anchor', '^', C['grey'], 'Anchors', (5, -3), 'left')):
        a.plot(h.loc[q_, 'size'], h.loc[q_, 'boot'] * 100, mk, color=c, ms=5, zorder=4, **DOT); a.annotate(t, (h.loc[q_, 'size'], h.loc[q_, 'boot'] * 100), xytext=off, textcoords='offset points', ha=ha, fontsize=6.4)
    a.set_xlim(.6, 5.4); a.set_ylim(38, 97); a.set_xlabel('features in the explanation'); a.set_ylabel('valid after bootstrap retraining (%)')
    a = ax[2]; L = [json.loads(l) for l in open(os.path.join(R, 'scale_delta.txt')) if l[0] == '{']; CM = [r for r in map(json.loads, open(os.path.join(R, 'scale_compile.txt'))) if r['lam'] == .001]; o = {(r['data'], r['delta']): r for r in L if r['who'] == 'ours'}
    for w, c, mk, nm in (('praxis_exact', C['violet'], 's', 'PRAXIS, exact oracle'), ('praxis', C['grey'], '^', 'PRAXIS, default oracle'), ('ours', C['blue'], 'o', 'this paper')):
        v = np.array([(o[r['data'], r['delta']]['trees'], r['time']) for r in (L if w != 'ours' else CM) if r['who'].startswith(w) and (w != 'praxis' or r['who'] == 'praxis')]); a.loglog(v[:, 0], v[:, 1], mk, color=c, ms=4.4, label=nm, **DOT)
    a.set_xlabel('near-optimal trees'); a.set_ylabel('seconds, one thread'); a.legend(loc='upper left', handletextpad=.2, labelspacing=.25, borderaxespad=.1); a.set_ylim(.01, 900); a.set_yticks([.01, 1, 100]); a.set_xticks([1e6, 1e10, 1e14, 1e18, 1e22]); a.minorticks_off()
    for b, l, t in zip(ax, 'abc', ('Rows needed to refute', 'Length and survival', 'Time to compile the class')): panel(b, l, t, -.34)
    h.round(4).to_csv(os.path.join(R, 'fig2b.csv')); print(h.round(3)); save(f, 'fig2_results')
if __name__ == '__main__': [globals()[n]() for n in (sys.argv[1:] or ['example', 'results'])]
