#!/bin/bash
# Final 2D verifier on a SLURM cluster:
#   1. data: 32,000 training seeds (~16,000 maps below R_c, 10% held out for validation) and the 4,000-seed test set;
#   2. three models with different seeds, then their ensemble.
# Adapt the partitions and the environment line to your cluster.
# Usage (from verifier-2d/): bash submit_verif3.sh
set -e
mkdir -p logs data_verif results
ENV='module load miniforge && source activate nn'
TR=data_verif/train_big.npz
TE=data_verif/test.npz

J1=$(sbatch --parsable -p mit_preemptable,mit_normal -c 64 --mem=128G -t 02:00:00 -J verif-data -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore verif_data.py --split test --n 4000 --workers 64 --out data_verif/test && \
  python3 -W ignore verif_data.py --split train --n 32000 --workers 64 --out data_verif/train_big")
echo "data=$J1"

for s in 0 1 2; do
  J=$(sbatch --parsable -d afterok:$J1 -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=96G -t 04:00:00 -J verif-s$s -o logs/%x-%j.out --wrap "$ENV && \
    nvidia-smi -L && python3 -W ignore verif_train3.py --train $TR --test $TE --out results/seed$s --seed $s")
  echo "seed$s=$J"
done
echo "then: python3 verif_ensemble3.py results/seed0 results/seed1 results/seed2 --out results/ensemble"
