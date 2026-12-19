#!/bin/bash
# surrogate x planes ablation, 3 seeds each. usage: bash run_ablation.sh [python]
PY=${1:-python3}
run() { # name surrogate planes seed
  OMP_NUM_THREADS=1 $PY train.py --data data/mnist --out abl/$1_s$4 --epochs 30 --surrogate $2 --planes $3 --seed $4 > abl/$1_s$4.log 2>&1
}
export -f run; export PY
for seed in 0 1 2; do
  for cfg in "hardtanh_2p hardtanh 2" "tanh_2p tanh 2" "ste_2p ste 2" "hardtanh_1p hardtanh 1"; do
    echo "$cfg $seed"
  done
done | xargs -P 2 -L 1 bash -c 'run $0 $1 $2 $3'
