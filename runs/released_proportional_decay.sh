#!/bin/bash
# Run from the staged study root with the 2f77788 library in src/ and both data splits.
set -eu
export PYTHONPATH="${PYTHONPATH:-src:.}" COSINE=1 OPENBLAS_NUM_THREADS=4
while read -r name seed equal; do
    rank=$(awk -v name="$name" '$1 == name {print $2}' runs/released_joint_ranks.txt)
    budget=published-steps
    if [[ $equal == 1 ]]; then budget=equal-compute; fi
    folder="experiments/released-proportional-decay/$name-$budget-seed$seed"
    if [[ -s $folder/test_mmd_pooled.csv ]]; then continue; fi
    echo "$(date -Is) $name $seed $budget"
    EQUAL=$equal FEWER=$equal python -u -m experiments.published_recipes.released_rerun "$name" "$seed" "$rank"
done < "$1"
