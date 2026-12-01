#!/bin/bash
# Full data set (test + training) then the learned verifier, for one dimension and one candidate configuration.
# Usage: bash submit_stage.sh D TAG "OPTIONS" NTEST NTRAIN CHUNK_TEST CHUNK_TRAIN TIME
#   final runs: beam search, ρ grid, extra features, 2,000 test / 16,000 training maps
#     bash submit_stage.sh 3 beam "--K 8 20 8 --beam 200 --grid rho --extra" 2000 16000 250 500 06:00:00
#     bash submit_stage.sh 4 beam "--K 8 6 30 3 --beam 150 --grid rho --extra" 2000 16000 250 500 08:00:00
set -e
D=$1; TAG=$2; OPTS=$3; NT=$4; NR=$5; CT=$6; CR=$7; TIME=$8
ENV='module load miniforge && source activate nn && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'
MT=$(bash submit_chunks.sh d${D}_${TAG}_test $D $NT 1000000 $CT $TIME "$OPTS" | grep MERGE= | cut -d= -f2)
MR=$(bash submit_chunks.sh d${D}_${TAG}_train $D $NR 3000000 $CR $TIME "$OPTS" | grep MERGE= | cut -d= -f2)
R=$(sbatch --parsable -d afterok:$MT:$MR -p mit_preemptable,mit_normal -c 16 --mem=64G -t 03:00:00 -J dimd-rank-d$D-$TAG \
    -o logs/%x-%j.out --wrap "$ENV && python -W ignore rank_d.py --train data/d${D}_${TAG}_train --test data/d${D}_${TAG}_test \
    --out results/d${D}-${TAG}")
echo "d=$D $TAG: test=$MT train=$MR rank=$R"
