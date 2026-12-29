"""Check of the corollary on a changed penalty: if the leaf penalty moves by delta, the radius falls by at most |delta| * (2^d - 1)."""
import numpy as np, rx
g = np.random.default_rng(3); n = tight = 0
for _ in range(300):
    N, p, d = int(g.integers(8, 60)), int(g.integers(2, 7)), int(g.integers(1, 4)); X = g.integers(0, 2, (N, p)); y = (X[:, 0] ^ (g.random(N) < .2)).astype(int); a = int(g.integers(1, 6)); R = rx.Rashomon(X, y, d, a); T = R.tree(); x = rx.mask(X[0]); c = int(T.predict(X[:1])[0])
    R.rules(4 * N); r = [R.radius(x, c, S) for S in range(1 << p)]
    for b in g.permutation(np.arange(1, 9))[:3].tolist():
        if b == a: continue
        Q = rx.Rashomon(X, y, d, b); Q.rules(4 * N)
        for S in range(1 << p):
            v = Q.radius(x, c, S); lo = min(r[S], N) - abs(a - b) * (2 ** d - 1)
            if lo > 0: assert v >= min(lo, N) or v > N, (r[S], v, a, b, d); tight += v == lo; n += 1
        Q.close()
    R.close()
print('changed penalty:', n, 'comparisons, bound attained in', tight)
