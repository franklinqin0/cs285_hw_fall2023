#!/usr/bin/env bash
# Usage: bash experiments/run_p1234.sh {A|B|C}   (runs one stream sequentially on GPU 1)
set -u
hw4_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$hw4_dir"
source activate_env.sh
export CUDA_VISIBLE_DEVICES=1
LOGS="$hw4_dir/data/_logs"
mkdir -p "$LOGS"

run() {
    python cs285/scripts/run_hw4.py --config_file "experiments/mpc/$1.yaml" > "$LOGS/$1.log" 2>&1
    echo "$1 exit=$?" >> "$LOGS/status.txt"
}

case "$1" in
    A) for c in obstacles_1_iter obstacles_multi_iter halfcheetah_multi_iter; do run "$c"; done ;;
    B) for c in reacher_multi_iter reacher_ablation reacher_ablation_ens1; do run "$c"; done ;;
    C) for c in reacher_ablation_ens5 reacher_ablation_seq100 reacher_ablation_seq3000 reacher_ablation_hor5 reacher_ablation_hor20; do run "$c"; done ;;
esac
