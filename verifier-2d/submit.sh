#!/bin/bash
# Neural verifier on a SLURM cluster, R/R_c from 0.3 to 1:
#   1. data (CPU): training 32,000 maps (f uniform on [0.3, 1]), validation 1,600, calibration 6,400 and test 6,400
#      (800 per value of f), plus the original Fourier algorithm on the test maps;
#   2. likelihood features of every candidate (CPU, about 3.5 s per map; training set in 4 chunks);
#   3. three models with different seeds, with the likelihood features;
#   4. evaluation: threshold on calibration, test results, bootstrap.
# Adapt the partitions and the environment line to your cluster.
# Usage (from verifier-2d/): bash submit.sh
set -e
mkdir -p logs data results features/raw
ENV='module load miniforge && source activate nn && export OMP_NUM_THREADS=1'
GEN="python3 -W ignore gen_data.py --workers 64"
LIK="python3 -W ignore likelihood.py compute --workers 64"
CPU="-p mit_preemptable,mit_normal -c 64 --mem=160G -t 03:00:00"
GPU="-p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=160G -t 05:00:00"

JD=$(sbatch --parsable $CPU -J verif-data -o logs/%x-%j.out --wrap "$ENV && \
  $GEN --split train --n 32000 --out data/train && \
  $GEN --split val --n 1600 --out data/val && \
  $GEN --split calib --n 6400 --out data/calib && \
  $GEN --split test --n 6400 --out data/test")
JB=$(sbatch --parsable $CPU -J verif-base -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore baseline.py --split test --n 6400 --workers 64 --out results/baseline/test.jsonl")
echo "data=$JD baseline=$JB"

DEPS=""
for S in 0 8000 16000 24000; do
  J=$(sbatch --parsable -d afterok:$JD $CPU -J lik-train-$S -o logs/%x-%j.out --wrap "$ENV && \
    $LIK --data data/train.npz --split train --start $S --n 8000 --out features/raw/train")
  DEPS="$DEPS:$J"
done
for SP in val:1600 calib:6400 test:6400; do
  J=$(sbatch --parsable -d afterok:$JD $CPU -J lik-${SP%:*} -o logs/%x-%j.out --wrap "$ENV && \
    $LIK --data data/${SP%:*}.npz --split ${SP%:*} --n ${SP#*:} --out features/raw/${SP%:*}")
  DEPS="$DEPS:$J"
done
JF=$(sbatch --parsable -d afterok$DEPS -p mit_preemptable,mit_normal -c 4 --mem=200G -t 01:00:00 -J lik-build -o logs/%x-%j.out --wrap "$ENV && \
  for s in train val calib test; do python3 -W ignore likelihood.py build --data data/\$s.npz --raw features/raw/\$s --out features; done")
echo "features=$JF"

E=""
for s in 0 1 2; do
  J=$(sbatch --parsable -d afterok:$JF $GPU -J verif-s$s -o logs/%x-%j.out --wrap "$ENV && \
    nvidia-smi -L && python3 -W ignore train.py --train data/train.npz --val data/val.npz \
      --pred data/calib.npz data/test.npz --extra features --seed $s --out results/seed$s")
  E="$E:$J"; echo "seed$s=$J"
done

JE=$(sbatch --parsable -d afterok$E:$JB -p mit_normal_gpu,mit_preemptable -G 1 -c 8 --mem=96G -t 01:00:00 -J verif-eval -o logs/%x-%j.out --wrap "$ENV && \
  python3 -W ignore evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz \
    --test data/test.npz --baseline results/baseline/test.jsonl --out results/ensemble")
echo "evaluation=$JE"
