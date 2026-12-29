# All experiments

All results in `results/`, `tables/` and `figures/` come from these steps. Running a step again overwrites the stored results.

## Setup
Python 3.12; numpy 2.5, pandas 3.1, scikit-learn 1.10, scipy 1.18, matplotlib 3.11. For the baselines also anchor-exp (Anchors) and tree-praxis 0.0.30 (PRAXIS).
Tested on one Windows laptop with 16 threads and 32 GB of memory. On Linux we checked only that the library compiles. No GPU is used.

Build the library in `src`:
- Windows: `build.bat` (finds Visual Studio through vswhere)
- Linux: `g++ -O3 -mavx2 -mpopcnt -fopenmp -std=c++17 -shared -fPIC rx.cpp -o librx.so`

## Checks that need no data (run in `src`)
    python test_core.py 0 240
    python test_theory.py breakdown 0 60
    python test_theory.py cover 0 300
    python test_theory.py mono 0 40
    python test_penalty.py

`test_core.py` compares the library with an enumeration of all trees. Ranges can be split over several processes.

## Data
16 public tables from OpenML; the ids are in `src/data.py`. They are downloaded on first use to `data/`.

## Experiments (create `data/` and `results/` next to `src/`, then run in `src`)
1. `python exp_main.py 0,1,2,3,4 heart german ...` (`datasets`, `methods`, `figures/fig2_results`); then `exp_anchor.py`, `exp_support.py` and `exp_adv.py` with data set names; `test_leaf.py` with data set names checks the upper bound on the radius that follows from splitting one leaf
2. `exp_sweep.py lam|d|p` with data set names (`sensitivity`)
3. `scale.sh out` reads settings from standard input and calls `exp_praxis.py` (panel (c) of `figures/fig2_results`)
4. `exp_new.py 0,1,2 heart german ...` (new rows, other penalties, new tests), then `tables_new.py` (`newdata`)
5. `python exp_ens.py 0,1,2,3,4 heart german ...` (explanations built from bootstrap-retrained trees), then `tables_ens.py` (`ensemble`)
6. `python exp_predict.py leaf 0,1,2,3,4 heart german ...` after step 1, then `python exp_predict.py sum` and `tables_predict.py` (does the radius predict survival; `predict`)
7. `python exp_score.py 0,1,2,3,4 heart german ...`, then `table_score.py` (integer scorecards; `score`); `test_score.py` compares with brute force
8. `python exp_data.py run heart german ...`, then `table_data.py` (only inputs that occur; `observed`); `bash src/run_scale2.sh` from the folder above `src` (deeper trees, more tests, more rows; `scale2`; needs psutil, about 4 minutes on an idle machine)
9. `tables.py` and `table_slack.py` (`slack`), then `figures.py` and `fig_flow.py` (`figures/fig3_flow`; its icons are not included)

`style_tables.py` adds the row colours and marks the best values of the finished tables; it changes no number.
