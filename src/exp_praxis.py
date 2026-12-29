"""Cross-check of tree counts and running time against PRAXIS with its exact oracle (one process per setting, one thread each)."""
import sys, time, json, os, numpy as np, psutil
if __name__ == '__main__':
    who, name, d, lam, dl, pm = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
    import data; from sklearn.model_selection import train_test_split
    X, y = data.raw(name); a, _, ya, _ = train_test_split(X, y, test_size=.2, random_state=0, stratify=y); B = data.Binarizer().fit(a, ya, pm); A = B.transform(a); n = len(A); al = max(1, round(lam * n)); D = int(dl * n)
    pr = psutil.Process(); m0 = pr.memory_info().rss; o = dict(who=who, data=name, n=n, p=A.shape[1], d=d, lam=lam, delta=D, alpha=al)
    if who.startswith('ours'):
        import rx; t = time.time(); R = rx.Rashomon(A, ya, d, al, B.grp, B.typ, B.ord, B.full); o['build'] = time.time() - t; R.rules(D); o['time'] = time.time() - t; o['opt'] = R.opt; o['rules'] = R.nrules; o['raw_rules'] = R.nraw
        if who == 'ours' and d < 6 and D < 200: t = time.time(); o['trees'] = float(R.counter(D, 1).sum()); o['trees_all'] = float(R.counter(D, 0).sum()); o['count_time'] = time.time() - t
    else:
        from praxis import PRAXIS; import rx; R = rx.Rashomon(A, ya, d, al); opt = R.opt; R.close(); m0 = pr.memory_info().rss
        M = PRAXIS(); t = time.time(); M.fit(A, ya.astype(int), lambda_reg=al / n, depth_budget=d, root_budget=opt + D, lookahead_k=d - 1 if who == 'praxis_exact' else 1, key_mode='exact' if who == 'praxis_exact' else 'hash')
        o['time'] = time.time() - t; o['trees'] = float(M.count_trees()); o['opt'] = float(M.get_min_objective())
    mi = pr.memory_info(); o['mem_mb'] = (getattr(mi, 'peak_wset', mi.rss) - m0) / 2**20; print(json.dumps(o), flush=True)
