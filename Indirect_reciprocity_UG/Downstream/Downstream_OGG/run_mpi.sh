#!/bin/bash
set -e

ROLE_O=0
ROLE_A=1

roles=($ROLE_O $ROLE_A)

declare -A T_rounds_map
T_rounds_map[100]=4950

pop_sizes=(100)

NP=28
run_id=1

mkdir -p logs

for offer_ref_role in "${roles[@]}"; do
  for demand_ref_role in "${roles[@]}"; do
    for n in "${pop_sizes[@]}"; do

      T_rounds=${T_rounds_map[$n]}

      echo "========================================="
      echo "Run $run_id"
      echo "offer_ref_role=$offer_ref_role"
      echo "demand_ref_role=$demand_ref_role"
      echo "n=$n | T_rounds=$T_rounds"
      echo "Started at $(date)"
      echo "========================================="

      mpirun -np "$NP" python3 -u Indirect_down_Fairness.py \
        "$offer_ref_role" \
        "$demand_ref_role" \
        "$n" \
        "$T_rounds"

      echo "Finished at $(date)"
      echo ""

      ((run_id++))

    done
  done
done

echo "All runs completed at $(date)"
