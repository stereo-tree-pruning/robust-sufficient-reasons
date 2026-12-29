"""Explain one prediction so that the explanation holds for every near-optimal tree. Uses the breast cancer table that comes with scikit-learn; build the library in src/ first."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from sklearn.datasets import load_breast_cancer
from data import Binarizer
from rx import Rashomon, mask, bits, hitting

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
B = Binarizer().fit(X, y, pmax=30)                      # numeric columns -> 30 threshold tests
Z = B.transform(X)
R = Rashomon(Z, y, d=4, alpha=2, grp=B.grp, typ=B.typ, ord=B.ord, full=B.full)      # depth 4, two errors per leaf
slack = 1                                               # all trees whose objective is at most one training row worse than the optimum
R.rules(slack)
print(f'{len(y)} rows, {len(B.raw)} features, optimal objective {R.opt}, {R.counter(slack).sum():.3g} trees within slack {slack}')

tree = R.tree()                                         # the tree that is deployed, one of the optimal ones
names = lambda s: ', '.join(B.raw[j] for j in bits(s))
for i in (1, 40, 200):
    x, c = mask(Z[i]), int(tree.predict(Z[i:i + 1])[0])
    single = hitting(R.tree_conf(tree, x, c))           # smallest explanation of the deployed tree alone
    robust = R.explain(x, c, slack)                     # smallest explanation of all trees within the slack; None if there is none
    print(f'\nrow {i}, class {c}')
    for label, found in (('deployed tree', single), ('all near-optimal trees', robust)):
        print(f'  {label:24}', f'{{{names(found[0])}}}, radius {R.radius(x, c, found[0])}' if found else 'no such explanation')
