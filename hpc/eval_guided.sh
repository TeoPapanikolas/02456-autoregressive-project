#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval_guided
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 8:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_guided.out
#BSUB -e hpc/logs/eval_guided.err

# Score the guided sample sets on a GPU, structures included:   bsub < hpc/eval_guided.sh
#
# Run `uv run python hpc/prep_guided.py` first: it combines the per-lambda CSVs into one file
# per method, with a `setting` column, so eval.py reports one row per guidance strength.
#
# 2400 sequences in all, so the walltime is longer than hpc/eval.sh. Comment out one of the two
# sets below to run them as separate, shorter jobs.

set -eu
cd "${LS_SUBCWD:-$(dirname "$0")/..}"

SETS="guided_CG guided_CGF"

for NAME in $SETS; do
    SAMPLES="results/sequences/$NAME.csv"
    if [ ! -f "$SAMPLES" ]; then
        echo "== $NAME: no $SAMPLES, run hpc/prep_guided.py first; skipping"
        continue
    fi
    echo "== $NAME"
    bash hpc/run_eval.sh "$SAMPLES"
done

echo "Done. Each set is in results/eval/<name>/, one summary row per lambda."