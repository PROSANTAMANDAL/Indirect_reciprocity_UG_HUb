#!/bin/bash
set -e

down_offer_roles=(0 1)
down_demand_roles=(0 1)

up_scenarios=("AA" "AO" "OA" "OO")

pop_sizes=(100)

declare -A T_rounds_map
T_rounds_map[100]=4950

NP=28

for n in "${pop_sizes[@]}"; do
    T_rounds=${T_rounds_map[$n]}

    for down_offer_role in "${down_offer_roles[@]}"; do
        for down_demand_role in "${down_demand_roles[@]}"; do
            for up_scenario in "${up_scenarios[@]}"; do

                echo "Running down_offer_role=$down_offer_role down_demand_role=$down_demand_role up_scenario=$up_scenario n=$n T_rounds=$T_rounds"

                mpirun -np $NP python3 -u Combined.py \
                    "$down_offer_role" \
                    "$down_demand_role" \
                    "$up_scenario" \
                    "$n" \
                    "$T_rounds"

            done
        done
    done
done