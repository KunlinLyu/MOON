#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p ./save ./trainlogs

method=moon
lr=1e-3
w_lr=1e-4
seed=42
gamma=0.001

python trainer_muon.py --method=$method --lr=$lr --method-params-lr=$w_lr --gamma=$gamma --seed=$seed > trainlogs/moon_1e-3_1e-4_1e-3.log 2>&1 &
