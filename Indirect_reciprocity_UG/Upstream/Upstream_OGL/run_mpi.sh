#!/bin/bash

roles=("AO" "AA")
pop_sizes=(100)

declare -A T_rounds_map
T_rounds_map[100]=4950

NP=28

for n in "${pop_sizes[@]}"; do
    T_rounds=${T_rounds_map[$n]}

    for scenario in "${roles[@]}"; do

        echo "Running n=$n T_rounds=$T_rounds scenario=$scenario"

        mpirun --oversubscribe -np $NP python3 -u Indirect_Upstream.py \
            "$n" "$T_rounds" "$scenario"

    done
done
