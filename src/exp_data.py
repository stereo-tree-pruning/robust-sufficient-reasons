"""Certified explanations when only inputs that occur in the training data count, against all inputs. usage: exp_data.py run NAME... | sum
Theorem 1(a) holds for every set of inputs Z: S certifies (x, c) at slack D on Z iff S meets the set of raw features on which x and z differ, for every z in Z that some tree within D classifies differently from c. A row z is such a row iff it satisfies a compiled rule of the other class with cost <= opt + D.
Slack .25% of the training rows; up to 200 test inputs per split; five splits. held: test rows other than x that agree with x on S; flip: some tree within the slack gives them another class than c."""
import sys, os, glob, time, numpy as np, pandas as pd, rx, data; from common import Task, bc
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
def pack(A): return (A.astype(np.uint64) << np.arange(A.shape[1], dtype=np.uint64)).sum(1, dtype=np.uint64)
def hits(rows, P, N):
    """rows (uint64) that satisfy at least one rule"""
    o = np.zeros(len(rows), bool)
    for k in range(len(P)):
        j = np.flatnonzero(~o); o[j] = ((rows[j] & P[k]) == P[k]) & ((rows[j] & N[k]) == 0)
        if o.all(): break
    return o
def differ(rows, x, G):
    """raw features on which each row differs from x"""
    v = rows ^ np.uint64(x); o = np.zeros(len(rows), np.uint64)
    for g, m in enumerate(G): o |= ((v & m) != 0).astype(np.uint64) << np.uint64(g)
    return o
def one(name, seed):
    t0 = time.time(); K = Task(name, seed); D = int(.0025 * K.n); P, N, C, Y = K.rules; q = C <= K.R.opt + D; tr, te = np.unique(pack(K.A)), pack(K.Q); G = [np.uint64(sum(1 << int(b) for b in np.flatnonzero(K.B.grp == g))) for g in range(K.R.G)]; out = []
    bad = {c: (tr[hits(tr, P[q & (Y != c)], N[q & (Y != c)])], hits(te, P[q & (Y != c)], N[q & (Y != c)])) for c in (0, 1)}
    for i, x, c in zip(K.ix, K.x, K.c):
        e = K.R.explain(x, c, D); r = dict(data=name, seed=seed, i=int(i), n=K.n, cert=e is not None)
        if e is not None:
            v = np.unique(differ(bad[c][0], x, G)); assert (v != 0).all(); S2 = rx.hitting([int(a) for a in v])[0] if len(v) else 0; dt = differ(te, x, G); me = np.arange(len(te)) != i
            assert not (dt[(dt & np.uint64(e[0])) == 0].size and bad[c][1][(dt & np.uint64(e[0])) == 0].any())      # the explanation over all inputs is never refuted by a row
            m = me & ((dt & np.uint64(S2)) == 0); r.update(all_size=bc(e[0]), data_size=bc(S2), radius_all=K.R.radius(x, c, S2) / K.n * 100, held=int(m.sum()), flip=int((m & bad[c][1]).sum()), held_all=int((me & ((dt & np.uint64(e[0])) == 0)).sum()))
        out.append(r)
    K.R.close(); print(name, seed, K.n, len(tr), 'rows', round(time.time() - t0), 's', flush=True); return out
if __name__ == '__main__':
    if sys.argv[1] == 'run':
        for nm in sys.argv[2:]: pd.DataFrame([r for s in range(5) for r in one(nm, s)]).to_csv(f'{R}/data_{nm}.csv', index=False)
    else:
        d = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/data_*.csv')]); e = d[d.cert]; g = e.groupby('data'); t = pd.DataFrame(dict(n=g.n.first(), cert=d.groupby('data').cert.mean() * 100, all_size=g.all_size.mean(), data_size=g.data_size.mean(), shorter=g.apply(lambda z: (z.data_size < z.all_size).mean() * 100), zero_radius=g.apply(lambda z: (z.radius_all <= 0).mean() * 100), any_flip=g.apply(lambda z: (z.flip > 0).mean() * 100), flip_share=g.flip.sum() / g.held.sum() * 100, held=g.held.median(), held_all=g.held_all.median())); print(t.round(2).to_string()); print('mean over data sets', t.mean().round(2).to_dict()); t.to_csv(f'{R}/data_summary.csv')
