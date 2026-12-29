<div align="center">

# Robust Sufficient Reasons

**Sufficient Reasons That Survive Retraining: Explaining All Near-Optimal Decision Trees at Once**

Explanations of a decision that hold for every near-optimal tree, with a margin counted in training rows.

<img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-257de0">
<img alt="C++: 17" src="https://img.shields.io/badge/C++-17-00b894">
<img alt="data sets: 16" src="https://img.shields.io/badge/data%20sets-16-f47230">
<a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-555555"></a>

<a href="#idea">Idea</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#reproduce">Reproduce</a> · <a href="#scripts-and-results">Scripts and results</a> · <a href="#data-and-licences">Data and licences</a>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/headline-dark.png">
  <img alt="Share of explanations that are still sufficient after retraining: certified 91 percent after a bootstrap, 64 percent for the smallest explanation of one tree" src="docs/headline-light.png">
</picture>

## Idea

A **sufficient reason** explains a prediction by a set of features that forces it, whatever the other features are. It holds for one model. If the tree is trained again on slightly different data, or if the solver returns another tree with the same objective value, the explanation may be wrong.

This library looks for the smallest explanation that holds for **every tree whose objective is within Δ of the optimum**. Its margin, the *radius* $r$, counts training rows: fewer than $r$ insertions or deletions of rows cannot refute it, and $r$ copies of one input can.

<p align="center"><img src="docs/example.png" alt="Two optimal trees for the breast cancer data that explain the same input differently" width="100%"></p>

Both trees are optimal, but the explanation of tree A does not hold for tree B. The curve on the right shows the largest radius for each size of the explanation.

### How it works

The trees are never listed. For each path and label the library computes the cheapest tree that contains this leaf. A leaf that predicts the other class and is cheap enough is a conflict, and an explanation is a smallest set of features that hits all conflicts.

<p align="center"><img src="docs/method.png" alt="Rule costs, conflict sets and the smallest hitting set for the example above" width="100%"></p>

<p align="right"><sub>Icons in the figure by <a href="https://icons8.com">Icons8</a></sub></p>

## Results

Explanations that are still sufficient for the retrained tree, in percent, mean over 16 data sets (trees of depth 4, inputs that have a certificate at a slack of 0.5% of the rows):

| Explanation | Size | Other column order | 5% of rows deleted | 10% deleted | Bootstrap | CART |
|:--|--:|--:|--:|--:|--:|--:|
| Smallest, one tree | 1.99 | 89 | 90 | 85 | 64 | 50 |
| One tree, padded to the same length | 4.80 | 97 | 97 | 96 | 86 | 77 |
| **Certified, all near-optimal trees** | 4.80 | **100** | **100** | **99** | **91** | **84** |

* At a slack of 0.25% of the rows, **87%** of the inputs have a certified explanation, with 2.99 features instead of 2.02.
* Compilation takes **0.2 seconds for 10²¹ near-optimal trees**.
* A million training rows take 0.3 seconds (depth 4, 40 tests); depth 7 works with 20 tests.
* For one tree of fixed depth a smallest explanation takes polynomial time. For all optimal trees the problem is NP-complete from depth 2.

<details>
<summary><b>Result figure</b></summary>
<br>

![Refuted explanations, validity after bootstrap retraining and compilation time](docs/results.png)

(a) Explanations not yet refuted after inserting adversarial rows. (b) Validity after bootstrap retraining. (c) Compilation time against the number of near-optimal trees, compared with PRAXIS.

</details>

> [!NOTE]
> A good part of the gain after bootstrap and CART comes from the greater length, as the padded row shows. 13% of the inputs (slack 0.25%) or 25% (slack 0.5%) have no certified explanation; the library then says so. Memory grows as $p^d$ in the number of tests $p$ and the depth $d$.

## Quick start

Build the library once, in `src/`:

```bash
# Linux
g++ -O3 -mavx2 -mpopcnt -fopenmp -std=c++17 -shared -fPIC rx.cpp -o librx.so
# Windows (finds Visual Studio by itself)
build.bat
```

Then run the example, which needs no download:

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

```text
569 rows, 10 features, optimal objective 25, 6.07e+03 trees within slack 1

row 1, class 0
  deployed tree            {worst radius, worst texture}, radius 0
  all near-optimal trees   {worst radius, worst texture, worst perimeter, worst area, worst concavity}, radius 2

row 40, class 1
  deployed tree            {worst radius, worst texture, worst concave points}, radius 0
  all near-optimal trees   no such explanation

row 200, class 1
  deployed tree            {worst radius, worst texture, worst concave points}, radius 0
  all near-optimal trees   {mean concave points, worst radius, worst texture, worst area, worst concave points}, radius 2
```

With your own table:

```python
from data import Binarizer
from rx import Rashomon, mask, bits

B = Binarizer().fit(X, y, pmax=30)              # data frame -> at most 30 yes/no tests
Z = B.transform(X)
R = Rashomon(Z, y, d=4, alpha=2, grp=B.grp, typ=B.typ, ord=B.ord, full=B.full)
R.rules(slack)                                  # compile all trees within the slack
found = R.explain(mask(Z[i]), c, slack)         # smallest explanation of class c for row i, or None
[B.raw[j] for j in bits(found[0])]              # names of the features
R.radius(mask(Z[i]), c, found[0])               # its margin in training rows
```

## Reproduce

The result tables and data figures can be rebuilt from the stored results. This takes less than a minute and needs neither the library nor the data.

```bash
python reproduce.py          # rebuilds them and compares them with the shipped version
python reproduce.py --list   # shows the commands
```

Checks that need the library but no data (`test_core.py` compares it with a list of all trees):

```bash
cd src
python test_core.py 0 240
python test_theory.py breakdown 0 60
python test_theory.py cover 0 300
python test_theory.py mono 0 40
python test_penalty.py
```

The complete experiments, in order and with running times, are described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Scripts and results

Scripts are in `src/`. Names without a folder are LaTeX tables in `tables/`; `tables_color/` holds the same tables with row colours and marked best values.

| Result | Runs | Evaluation | Output |
|:--|:--|:--|:--|
| Two optimal trees and the steps of the method | | `figures.py`, `fig_flow.py` | `figures/fig1_example`, `figures/fig3_flow` (needs icons that are not included) |
| Main comparison on 16 data sets | `exp_main.py`, `exp_anchor.py`, `exp_support.py`, `exp_adv.py`, `scale.sh` | `figures.py`, `tables.py` | `figures/fig2_results`, `datasets`, `methods` |
| New rows, other penalties, new tests | `exp_new.py` | `tables_new.py` | `newdata` |
| Leaf cost, depth, number of tests | `exp_sweep.py` | `tables.py` | `sensitivity` |
| Share of the trees, comparison with PRAXIS | `exp_support.py`, `exp_praxis.py` | `tables.py` | `share`, `scaling` |
| Explanations from bootstrap ensembles | `exp_ens.py` | `tables_ens.py` | `ensemble` |
| The radius as a predictor of survival | `exp_predict.py` | `tables_predict.py` | `predict` |
| Integer scorecards | `exp_score.py` | `table_score.py` | `score` |
| Certified explanations by slack | `exp_main.py` | `table_slack.py` | `slack` |
| Only inputs that occur | `exp_data.py` | `table_data.py` | `observed` |
| Deeper trees, more tests, more rows | `exp_scale2.py` | `table_scale2.py` | `scale2` |

The library is [`src/rx.cpp`](src/rx.cpp) with the Python interface [`src/rx.py`](src/rx.py).

## Layout

```text
robust-sufficient-reasons
├── src/            library (rx.cpp, rx.py), experiments, analysis
├── examples/       quickstart.py, uses a table that comes with scikit-learn
├── results/        results per data set and split, and summary numbers
├── figures/        figures as PDF and PNG
├── tables/         LaTeX tables, in tables_color/ with colours
├── docs/           list of all experiments, images of this page
└── reproduce.py    rebuilds all tables and figures
```

## Data and licences

* Code and results: **MIT** (see [LICENSE](LICENSE)).
* The 16 tables come from [OpenML](https://www.openml.org) and are downloaded on first use to `data/`; their ids are in [`src/data.py`](src/data.py). They keep their own licences and are not included.
