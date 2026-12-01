#!/bin/bash
# Out-of-distribution tests: new test sets (CPU), then evaluation of the already trained models (results/seed0-2).
#   control           : same kind of maps as in training, new seeds (should give back ~98%)
#   low_noise         : a·λ₂² between 0.10 and 0.15 (training: 0.15 to 0.28)
#   high_noise        : a·λ₂² between 0.28 and 0.35
#   shift_naive       : lattice shifted by an unknown translation, method as is (it assumes a known origin)
#   shift_recentered  : same clouds, candidates searched on |z|, shift estimated and removed for each candidate
# Usage (from verifier-2d/): bash submit_ood.sh
set -e
mkdir -p logs data_ood results/ood
ENV='module load miniforge && source activate nn'
GEN="python3 -W ignore verif_data.py --n 2000 --workers 64 --rules"

J1=$(sbatch --parsable -p mit_preemptable,mit_normal -c 64 --mem=128G -t 01:30:00 -J ood-data -o logs/%x-%j.out --wrap "$ENV && \
  $GEN --seed0 7300000 --out data_ood/control && \
  $GEN --seed0 7000000 --aeff 0.10 0.15 --out data_ood/low_noise && \
  $GEN --seed0 7100000 --aeff 0.28 0.35 --out data_ood/high_noise && \
  $GEN --seed0 7200000 --shift --out data_ood/shift_naive && \
  $GEN --seed0 7200000 --shift --recenter --out data_ood/shift_recentered")
echo "data=$J1"

EV="python3 -W ignore ood_eval.py"
J2=$(sbatch --parsable -d afterok:$J1 -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=64G -t 01:00:00 -J ood-eval -o logs/%x-%j.out --wrap "$ENV && \
  $EV --data data_ood/control.npz --name 'control (same kind of maps, new seeds)' --out results/ood/control && \
  $EV --data data_ood/low_noise.npz --name 'lower noise (a·λ₂² from 0.10 to 0.15)' --out results/ood/low_noise && \
  $EV --data data_ood/high_noise.npz --name 'higher noise (a·λ₂² from 0.28 to 0.35)' --out results/ood/high_noise && \
  $EV --data data_ood/shift_naive.npz --name 'unknown translation, naive method' --out results/ood/shift_naive && \
  $EV --data data_ood/shift_recentered.npz --name 'unknown translation, recentered method' --out results/ood/shift_recentered")
echo "eval=$J2"
