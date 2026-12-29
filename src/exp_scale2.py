"""Deeper trees, more tests and more rows. One process per setting. usage: exp_scale2.py one NAME D PMAX ROWS | list | sum      (ROWS 0: the training rows; otherwise that many rows drawn with replacement from them)
deep: depth 4 to 7 on the 16 data sets, split 0; the number of tests is the largest multiple of ten up to 60 for which the four tables of 32-bit integers, 16 sum_k C(p, k) 2^k bytes, take at most 4e9 bytes. rows: adult, depth 4, 40 tests, up to a million rows.
Time to build the class and to compile the rules at slack .25%, peak memory, accuracy of the optimal tree, and for up to 200 test inputs: certified share, length, time per explanation. 8 threads."""
import sys, os, json, time, glob, numpy as np; from math import comb
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
def pmax(d): return max(p for p in range(10, 61, 10) if 16 * sum(comb(p, k) * 2 ** k for k in range(d + 1)) <= 4e9)
def one(name, d, pm, rows):
    import psutil, rx, data; from common import bc; from sklearn.model_selection import train_test_split; X, y = data.raw(name); a, b, s, t = train_test_split(X, y, test_size=.2, random_state=0, stratify=y); B = data.Binarizer().fit(a, s, pm); A, Q = B.transform(a), B.transform(b)
    if rows: i = np.random.default_rng(0).integers(0, len(A), rows); A, s = A[i], s[i]
    n = len(A); al = max(1, round(.005 * n)); D = int(.0025 * n); P = psutil.Process(); m0 = P.memory_info().rss; t0 = time.perf_counter(); K = rx.Rashomon(A, s, d, al, B.grp, B.typ, B.ord, B.full); t1 = time.perf_counter(); K.rules(D); t2 = time.perf_counter(); T = K.tree(); pr = T.predict(Q); ix = np.random.default_rng(0).permutation(len(Q))[:200]; e = []; tt = []
    for i in ix: q = time.perf_counter(); z = K.explain(rx.mask(Q[i]), int(pr[i]), D); tt.append(time.perf_counter() - q); e.append(None if z is None else bc(z[0]))
    c = [v for v in e if v is not None]; print(json.dumps(dict(data=name, d=d, p=A.shape[1], n=n, G=K.G, build=t1 - t0, compile=t2 - t1, gb=(P.memory_info().peak_wset - m0) / 1e9, rules=K.nrules, opt=K.opt / n, leaves=T.leaves, train_acc=float((T.predict(A) == s).mean()), acc=float((pr == t).mean()), cert=len(c) / len(e), size=float(np.mean(c)) if c else None, ms=1e3 * float(np.mean(tt)), ms_max=1e3 * float(np.max(tt)))), flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'one': one(sys.argv[2], *map(int, sys.argv[3:6]))
    elif sys.argv[1] == 'list':
        import data
        for d in (4, 5, 6, 7):
            for nm in data.SETS: print(nm, d, pmax(d), 0)
        for r in (100000, 300000, 1000000): print('adult', 4, 40, r)
        print('adult', 4, 40, 0)
    else:
        import pandas as pd; Z = pd.DataFrame([json.loads(l) for l in open(f'{R}/scale2.jsonl')]); print(Z.round(3).to_string())
