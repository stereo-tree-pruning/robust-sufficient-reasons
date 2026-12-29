#!/bin/bash
# one process at a time on an otherwise idle machine; from the top folder
P=${P:-python}; export PYTHONIOENCODING=utf-8; : > results/scale2.jsonl
$P src/exp_scale2.py list | tr -d '\r' | while read -r n d p r; do $P src/exp_scale2.py one $n $d $p $r < /dev/null >> results/scale2.jsonl || echo "FAILED $n $d $p $r"; done; $P src/table_scale2.py
