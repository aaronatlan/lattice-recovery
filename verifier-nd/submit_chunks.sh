#!/bin/bash
# Runs one data_d.py data set as 16-core chunks (easier to schedule than whole nodes), then merges them.
# Usage: bash submit_chunks.sh NAME D N SEED0 CHUNK TIME "OPTIONS"   (e.g. bash submit_chunks.sh d3_test 3 2000 1000000 250 04:00:00 "--K 8 8 8")
set -e
NAME=$1; D=$2; N=$3; SEED0=$4; CH=$5; TIME=$6; OPTS=$7
ENV='module load miniforge && source activate nn && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'
mkdir -p logs data
DEPS=""; PARTS=""
for ((s=0; s<N; s+=CH)); do
  n=$(( N - s < CH ? N - s : CH ))
  P=data/${NAME}_p$((s / CH))
  J=$(sbatch --parsable --requeue -p mit_preemptable,mit_normal -c 16 --mem=32G -t $TIME -J dimd-$NAME -o logs/%x-%j.out \
      --wrap "$ENV && python -W ignore data_d.py --d $D --n $n --seed0 $((SEED0 + s)) --workers 16 $OPTS --out $P")
  DEPS="$DEPS:$J"; PARTS="$PARTS $P"
done
M=$(sbatch --parsable -d afterok$DEPS -p mit_preemptable,mit_normal -c 1 --mem=8G -t 00:20:00 -J dimd-merge-$NAME -o logs/%x-%j.out \
    --wrap "$ENV && python merge_d.py --out data/$NAME $PARTS")
echo "$NAME: chunks${DEPS//:/ }; merge $M"
echo "MERGE=$M"
