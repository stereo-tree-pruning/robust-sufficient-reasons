"""A second class of models: integer scorecards. h(x) = 1 iff sum_j w_j t_j(x) >= theta, at most 4 binary tests t_j on different raw features, w_j in {-2,-1,1,2}, integer theta; objective = training errors + alpha * number of tests.
Same data, splits, tests, alpha and test inputs (the first 100) as the main experiment. For every set of tests, every cell z of their values and every label y, W = least objective of a scorecard on exactly these tests that maps z to y.
The rules (z, y) with these costs take the place of the paths of trees: an explanation is a hitting set, its radius the least W of a rule that it misses, minus the optimum.   usage: exp_score.py SPLITS DATASETS..."""
import sys, time, itertools, numpy as np, pandas as pd, rx, data
from sklearn.model_selection import train_test_split
from common import Task, bc
LV = [0, .0025, .005]; TOP = .02; REPS = 10
def functions(k):
    """distinct threshold functions of k bits that depend on all of them: matrix functions x cells"""
    Z = np.array(list(itertools.product((0, 1), repeat=k))); out = {}
    for w in itertools.product((-2, -1, 1, 2), repeat=k):
        for th in range(-2 * k, 2 * k + 2):
            f = (Z @ np.array(w) >= th); m = tuple(f)
            if m not in out and all((f[Z[:, j] == 0] != f[Z[:, j] == 1]).any() for j in range(k)): out[m] = 1
    return np.array(list(out), np.float32).reshape(-1, 2 ** k), Z
FN = {k: functions(k) for k in (1, 2, 3, 4)}
class Cards:
    def __init__(s, X, y, alpha, grp, rules=True, top=0):
        n, p = X.shape; s.n = n; s.alpha = alpha; n1 = int(y.sum()); s.opt, s.best, L = min((n - n1, (0, (), 1)), (n1, (0, (), 0)))[0], None, []; s.best = ((), None, int(n1 > n - n1)); s.const = (n1, n - n1)   # cost of predicting 0, 1
        d = np.where(y, -1., 1.).astype(np.float32); X = X.astype(np.float32); pr = np.array([(a, b) for a in range(p) for b in range(a + 1, p)]); P = X[:, pr[:, 0]] * X[:, pr[:, 1]]; id2 = np.zeros((p, p), int); id2[pr[:, 0], pr[:, 1]] = np.arange(len(pr))
        S0, S1, S2 = float(d.sum()), d @ X, d @ P; S3, S4 = (P * d[:, None]).T @ X, (P * d[:, None]).T @ P
        s.err1 = n1
        for k in (1, 2, 3, 4):
            F, Z = FN[k]; T = np.array(list(itertools.combinations(range(p), k))); g = grp[T]; T = T[(np.diff(np.sort(g, 1), axis=1) > 0).all(1)] if k > 1 else T
            if not len(T): continue
            C = np.zeros((len(T), 2 ** k), np.float32)                                # sum of d over rows with ones in the subset
            for z in range(2 ** k):
                u = [T[:, j] for j in range(k) if Z[z, j]]; C[:, z] = S0 if not u else S1[u[0]] if len(u) == 1 else S2[id2[u[0], u[1]]] if len(u) == 2 else S3[id2[u[0], u[1]], u[2]] if len(u) == 3 else S4[id2[u[0], u[1]], id2[u[2], u[3]]]
            for j in range(k): lo = Z[:, j] == 0; C[:, np.flatnonzero(lo)] -= C[:, np.flatnonzero(~lo)]   # Moebius: rows with exactly this cell
            for a in range(0, len(T), 20000):
                E = C[a:a + 20000] @ F.T; m = E.min(1); i = int(m.argmin()); v = int(round(n1 + float(m[i]))) + alpha * k
                if v < s.opt: s.opt, s.best = v, (tuple(T[a + i]), F[int(E[i].argmin())], None)
                if rules:
                    for z in range(2 ** k):
                        on = F[:, z] > 0
                        for lab, sel in ((1, on), (0, ~on)):
                            if sel.any(): w = E[:, sel].min(1) + n1 + alpha * k; q = np.flatnonzero(w <= top + n1 + n); L.append((T[a + q], np.repeat(Z[z][None], len(q), 0), np.round(w[q]).astype(int), np.full(len(q), lab))) if k == 0 else L.append((k, T[a:a + 20000], z, np.round(w).astype(np.int64), lab))
        if rules:
            P_, N_, W_, Y_ = [np.zeros(2, np.uint64)], [np.zeros(2, np.uint64)], [np.array(s.const)], [np.array([0, 1])]; bit = np.uint64(1) << np.arange(p, dtype=np.uint64)
            for k, T, z, w, lab in L:
                q = np.flatnonzero(w <= s.opt + top); z = FN[k][1][z].astype(bool); b = bit[T[q]]; P_.append(np.bitwise_or.reduce(np.where(z, b, np.uint64(0)), 1)); N_.append(np.bitwise_or.reduce(np.where(~z, b, np.uint64(0)), 1)); W_.append(w[q]); Y_.append(np.full(len(q), lab))
            o = np.argsort(np.concatenate(W_), kind='stable'); s.rules = tuple(np.concatenate(v)[o] for v in (P_, N_, W_, Y_)); s.grp = grp; s.gm = [np.uint64(sum(1 << int(j) for j in np.flatnonzero(grp == g))) for g in range(int(grp.max()) + 1)]
    def predict(s, X):
        T, f, c = s.best
        if f is None: return np.full(len(X), c)
        return f[(X[:, list(T)].astype(int) * (1 << np.arange(len(T))[::-1])).sum(1)].astype(int)
    def conflicts(s, x, c):
        """conflict set (raw features) and cost of every rule against class c, cheapest first; one entry per conflict set"""
        P, N, W, Y = s.rules; q = Y != c; bad = (P[q] & ~np.uint64(x)) | (N[q] & np.uint64(x)); cf = np.zeros(len(bad), np.uint64)
        for g, m in enumerate(s.gm): cf |= np.where(bad & m, np.uint64(1 << g), np.uint64(0))
        u, i = np.unique(cf, return_index=True); return u, W[q][i]
    def own(s, x, c):
        T, f, k = s.best; out = []
        if f is None: return [] if k == c else [0]
        for z, v in zip(FN[len(T)][1], f):
            if int(v) != c: out.append(sum(1 << int(s.grp[t]) for t, b in zip(T, z) if (x >> int(t) & 1) != b))
        return out
def hit(u): return rx.hitting([int(v) for v in u])[0] if len(u) else 0
def ok(cf, S): return all(int(q) & S for q in cf)
def setup(name, seed):
    X, y = data.raw(name); a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=seed, stratify=y); B = data.Binarizer().fit(a, ya, 40, seed); A, Q = B.transform(a), B.transform(b); return A, ya, Q, yb, B, max(1, round(.005 * len(A))), np.random.default_rng(seed).permutation(len(Q))[:100]
def run(name, seed):
    t0 = time.time(); A, y, Q, yb, B, al, ix = setup(name, seed); n = len(A); top = int(TOP * n); H = Cards(A, y, al, B.grp, True, top); pred = H.predict(Q); acc = float((pred == yb).mean()); assert int((H.predict(A) != y).sum()) + al * len(H.best[0]) == H.opt
    from sklearn.ensemble import RandomForestClassifier
    imp = np.bincount(B.grp, RandomForestClassifier(200, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(A, y).feature_importances_, minlength=int(B.grp.max()) + 1); order = [int(g) for g in np.argsort(-imp)]
    X = [rx.mask(Q[i]) for i in ix]; c = [int(pred[i]) for i in ix]; rows = []; ex = []
    for x, k in zip(X, c):
        u, w = H.conflicts(x, k); rad = lambda S: int(min((w[(u & np.uint64(S)) == 0]).min(initial=H.opt + top + 1), H.opt + top + 1) - H.opt); e = dict(single=hit(H.own(x, k)))
        for f in LV: v = u[w <= H.opt + int(f * n)]; e[f'cert{f * 100:g}'] = None if (v == 0).any() else hit(v)
        S = e['single']
        if e['cert0.25'] is not None:
            for g in order:
                if bc(S) >= bc(e['cert0.25']): break
                S |= 1 << g
        e['pad'] = S if e['cert0.25'] is not None else None; ex.append(e); rows.append(dict(data=name, split=seed, n=n, alpha=al, acc=acc, tests=len(H.best[0]), **{m + '_size': np.nan if S is None else bc(S) for m, S in e.items()}, **{m + '_rad': np.nan if S is None else rad(S) for m, S in e.items()}))
        for m, f in (('cert0', 0), ('cert0.25', .0025), ('cert0.5', .005)): assert e[m] is None or rad(e[m]) > int(f * n)
    val = {m: np.zeros(len(X)) for m in ex[0]}; flip = np.zeros(len(X))
    for r in range(REPS):
        j = np.random.default_rng([r, 77, seed]).integers(0, n, n); M = Cards(A[j], y[j], al, B.grp, False); M.grp = B.grp
        for i, (x, k) in enumerate(zip(X, c)):
            cf = M.own(x, k); flip[i] += 0 in cf
            for m in val: val[m][i] += ex[i][m] is not None and ok(cf, ex[i][m])
    for i, q in enumerate(rows): q.update({m + '_boot': val[m][i] / REPS if ex[i][m] is not None else np.nan for m in val}, flip=flip[i] / REPS)
    # Theorem 1: r copies of one input make some optimal scorecard refute the explanation, r - 1 copies do not
    chk = 0; W = type('W', (), dict(rules=H.rules, B=B, R=type('R', (), dict(opt=H.opt))))
    for i in np.random.default_rng([9, seed]).permutation(len(X)):
        S = ex[i]['single']; r = rows[i]['single_rad']
        if not 0 < r <= top or chk >= 2 or time.time() - t0 > 400: continue
        r_, z, lab = Task.witness(W, X[i], c[i], S); assert r_ == r; zz = np.array([z >> b & 1 for b in range(A.shape[1])], A.dtype)
        for a in (r - 1, r):
            G = Cards(np.r_[A, np.repeat(zz[None], a, 0)], np.r_[y, np.full(a, lab, y.dtype)], al, B.grp, True, 0); u, w = G.conflicts(X[i], c[i]); hits = bool((((u & np.uint64(S)) == 0) & (w <= G.opt)).any()); assert hits == (a == r), (name, seed, i, a, r)
        chk += 1
    d = pd.DataFrame(rows); d['checked'] = chk; d.to_csv(f'../results/score_{name}_{seed}.csv', index=False); m = d.mean(numeric_only=True)
    print(name, seed, f"n {n} acc {acc:.3f} tests {len(H.best[0])} opt {H.opt} rules {len(H.rules[0])} | radius 0: {(d.single_rad == 0).mean():.2f} size {m.single_size:.2f} exists {d['cert0.25_size'].notna().mean():.2f} size {m['cert0.25_size']:.2f} | boot {m.single_boot:.2f} pad {m.pad_boot:.2f} cert {m['cert0.25_boot']:.2f} | checked {chk} | {time.time() - t0:.0f}s", flush=True)
if __name__ == '__main__':
    for s in sys.argv[1].split(','):
        for nm in sys.argv[2:]: run(nm, int(s))
