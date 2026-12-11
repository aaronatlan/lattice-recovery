#!/bin/bash
# Neural verifier on a SLURM cluster, R/R_c from 0.3 to 1:
#   1. data (CPU): training 32,000 maps (f uniform on [0.3, 1]), validation 1,600, calibration 6,400 and test 6,400
#      (800 per value of f), with every candidate refined by hard EM (refine.py); in chunks, then joined. Plus the
#      original Fourier algorithm on the test maps;
#   2. three models with different seeds;
#   3. evaluation: threshold on calibration, test results, bootstrap.
# Adapt the partitions and the environment line to your cluster.
# Usage (from verifier-2d/): bash submit.sh
set -e
mkdir -p logs data results
ENV='module load miniforge && source activate nn && export OMP_NUM_THREADS=1'
GEN="python3 -W ignore gen_data.py --workers 64"
CPU="-p mit_preemptable,mit_normal -c 64 --mem=120G -t 04:00:00"
GPU="-p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=160G -t 05:00:00"

DEPS=""
for S in 0 4000 8000 12000 16000 20000 24000 28000; do
  J=$(sbatch --parsable $CPU -J data-train-$S -o logs/%x-%j.out --wrap "$ENV && \
    $GEN --split train --start $S --n 4000 --out data/train")
  DEPS="$DEPS:$J"
done
for SP in calib test; do
  for S in 0 3200; do
    J=$(sbatch --parsable $CPU -J data-$SP-$S -o logs/%x-%j.out --wrap "$ENV && \
      $GEN --split $SP --start $S --n 3200 --out data/$SP")
    DEPS="$DEPS:$J"
  done
done
J=$(sbatch --parsable $CPU -J data-val -o logs/%x-%j.out --wrap "$ENV && $GEN --split val --start 0 --n 1600 --out data/val")
DEPS="$DEPS:$J"
JM=$(sbatch --parsable -d afterok$DEPS -p mit_preemptable,mit_normal -c 4 --mem=200G -t 01:00:00 -J data-merge \
  -o logs/%x-%j.out --wrap "$ENV && \
  for s in train val calib test; do python3 -W ignore gen_data.py --split \$s --merge --out data/\$s && rm data/\${s}_*.npz; done")
JB=$(sbatch --parsable $CPU -J verif-base -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore baseline.py --split test --n 6400 --workers 64 --out results/baseline/test.jsonl")
echo "data=$JM baseline=$JB"

E=""
for s in 0 1 2; do
  J=$(sbatch --parsable -d afterok:$JM $GPU -J verif-s$s -o logs/%x-%j.out --wrap "$ENV && \
    nvidia-smi -L && python3 -W ignore train.py --train data/train.npz --val data/val.npz \
      --pred data/calib.npz data/test.npz --seed $s --out results/seed$s")
  E="$E:$J"; echo "seed$s=$J"
done

JE=$(sbatch --parsable -d afterok$E:$JB -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=96G -t 01:00:00 -J verif-eval -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz \
    --test data/test.npz --baseline results/baseline/test.jsonl --out results/ensemble")
echo "evaluation=$JE"
