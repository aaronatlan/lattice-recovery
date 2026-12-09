#!/bin/bash
# Neural verifier on a SLURM cluster, R/R_c from 0.3 to 1:
#   1. data (CPU): training 16,000 maps (f uniform on [0.3, 1]), validation 1,600, calibration 6,400 and test 6,400
#      (800 per value of f), plus the original Fourier algorithm on the test maps;
#   2. three models with different seeds;
#   3. evaluation: threshold on calibration, test results, bootstrap.
# Adapt the partitions and the environment line to your cluster.
# Usage (from verifier-2d/): bash submit.sh
set -e
mkdir -p logs data results
ENV='module load miniforge && source activate nn'
GEN="python3 -W ignore gen_data.py --workers 64"
CPU="-p mit_preemptable,mit_normal -c 64 --mem=160G -t 02:00:00"

JD=$(sbatch --parsable $CPU -J verif-data -o logs/%x-%j.out --wrap "$ENV && \
  $GEN --split train --n 16000 --out data/train && \
  $GEN --split val --n 1600 --out data/val && \
  $GEN --split calib --n 6400 --out data/calib && \
  $GEN --split test --n 6400 --out data/test")
JB=$(sbatch --parsable $CPU -J verif-base -o logs/%x-%j.out --wrap "$ENV && \
  OMP_NUM_THREADS=1 python3 -W ignore baseline.py --split test --n 6400 --workers 64 --out results/baseline/test.jsonl")
echo "data=$JD baseline=$JB"

DEPS=""
for s in 0 1 2; do
  J=$(sbatch --parsable -d afterok:$JD -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=96G -t 04:00:00 -J verif-s$s -o logs/%x-%j.out --wrap "$ENV && \
    nvidia-smi -L && python3 -W ignore train.py --train data/train.npz --val data/val.npz \
      --pred data/calib.npz data/test.npz --seed $s --out results/seed$s")
  DEPS="$DEPS:$J"; echo "seed$s=$J"
done

JE=$(sbatch --parsable -d afterok$DEPS:$JB -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=96G -t 01:00:00 -J verif-eval -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz \
    --test data/test.npz --baseline results/baseline/test.jsonl --out results/ensemble")
echo "evaluation=$JE"
