"""Scorecards (exp_score.py) against brute force over all tests, weights and thresholds on small random data: optimum, cost of every rule, smallest certified explanation and radius of every set of features."""
import itertools, numpy as np, exp_score as E
g = np.random.default_rng(0); n = 0
for t in range(12):
    p = 5; grp = np.array([[0, 1, 2, 3, 4], [0, 0, 1, 2, 3]][t % 2]); N = int(g.integers(15, 40)); X = (g.random((N, p)) < g.uniform(.3, .7, p)).astype(np.uint8)
    if t % 2: X[:, 1] &= X[:, 0]                                   # two thresholds on one raw feature
    y = (X[:, 0] + X[:, 2] + g.random(N) > 1.4).astype(np.uint8); al = int(g.integers(1, 3)); top = N; H = E.Cards(X, y, al, grp, True, top); M = []
    for k in range(5):
        for T in itertools.combinations(range(p), k):
            if len({grp[j] for j in T}) < k: continue
            for w in itertools.product((-2, -1, 1, 2), repeat=k):
                for th in range(-2 * k, 2 * k + 2): M.append((T, np.array(w, int), th, int(((X[:, list(T)] @ np.array(w, int) >= th if k else np.full(N, 0 >= th)) != y).sum()) + al * k))
    assert min(m[3] for m in M) == H.opt; G = int(grp.max()) + 1; assert int((H.predict(X) != y).sum()) + al * len(H.best[0]) == H.opt
    Z = np.array([z for z in itertools.product((0, 1), repeat=p) if not (t % 2 and z[1] > z[0])], np.uint8); V = np.stack([(Z[:, list(T)] @ w >= th) if len(T) else np.full(len(Z), 0 >= th) for T, w, th, _ in M]); L = np.array([m[3] for m in M])
    for i in g.permutation(len(Z))[:4]:
        x = int((Z[i].astype(int) << np.arange(p)).sum()); c = int(g.integers(2)); u, w = H.conflicts(x, c); R = {}
        for S in range(1 << G):
            a = (Z == Z[i])[:, [bool(S >> grp[j] & 1) for j in range(p)]].all(1); v = (V[:, a] != c).any(1); true = L[v].min(initial=10 ** 6) - H.opt; mine = w[(u & np.uint64(S)) == 0].min(initial=10 ** 6) - H.opt; assert true == mine or (true > top and mine > top), (t, S, true, mine); R[S] = true; n += 1
        for D in (0, 1, 3): v = u[w <= H.opt + D]; good = [E.bc(S) for S in R if R[S] > D]; assert (not good) == bool((v == 0).any()) and (not good or min(good) == E.bc(E.hit(v)))
print('passed:', n, 'radii,', t + 1, 'data sets')
