#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p ./save ./trainlogs

method=moon
lr=1e-3
w_lr=1e-4
gamma=1e-3
seed=42

python trainer_muon_vit.py --method=$method --lr=$lr --method-params-lr=$w_lr --gamma=$gamma --seed=$seed > trainlogs/moon.log 2>&1 &
