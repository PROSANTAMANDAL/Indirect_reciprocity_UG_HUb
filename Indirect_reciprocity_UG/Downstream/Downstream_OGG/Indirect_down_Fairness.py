import os
import sys
import time
from datetime import datetime

import numpy as np
from mpi4py import MPI
from numba import njit


if len(sys.argv) != 5:
    print("Usage: python3 main.py offer_ref_role demand_ref_role n T_rounds")
    sys.exit(1)

offer_ref_role = int(sys.argv[1])
demand_ref_role = int(sys.argv[2])
n = int(sys.argv[3])
T_rounds = int(sys.argv[4])

# =========================================================
# Constants
# =========================================================
H = np.int8(1)
L = np.int8(0)

ROLE_O = 0
ROLE_A = 1


if offer_ref_role not in (ROLE_O, ROLE_A):
    raise ValueError("offer_ref_role must be 0 or 1")

if demand_ref_role not in (ROLE_O, ROLE_A):
    raise ValueError("demand_ref_role must be 0 or 1")

if n < 2:
    raise ValueError("Population size n must be at least 2")

if T_rounds <= 0:
    raise ValueError("T_rounds must be positive")
# =========================================================
# Build all 16 pure strategies
# strategy = [p_o, q_o, p_a, q_a]
# =========================================================
def build_16_strategies():
    strategies = []
    for p_o in (0, 1):
        for q_o in (0, 1):
            for p_a in (0, 1):
                for q_a in (0, 1):
                    strategies.append((p_o, q_o, p_a, q_a))
    return np.array(strategies, dtype=np.int64)

# =========================================================
# Action rules
# =========================================================
@njit
def offerer_action(strategy_idx, observed_image, strategies):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]
    if observed_image == H:
        return p_o
    else:
        return q_o


@njit
def accepter_action(strategy_idx, observed_image, strategies):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]
    if observed_image == H:
        return p_a
    else:
        return q_a

# =========================================================
# Payoff
# =========================================================
@njit
def mini_ug_payoff(offer, demand, h, l):
    if offer == H and demand == H:
        return 1.0 - h, h
    elif offer == H and demand == L:
        return 1.0 - h, h
    elif offer == L and demand == H:
        return 0.0, 0.0
    else:
        return 1.0 - l, l
# =========================================================
# Update public images
# =========================================================
@njit
def update_images(memory, offerer, accepter, offer, demand):
    memory[offerer, ROLE_O] = offer
    memory[accepter, ROLE_A] = demand
# =========================================================
# Pick two distinct individuals
# =========================================================
@njit
def pick_two_distinct(n):
    i = np.random.randint(0, n)
    j = np.random.randint(0, n - 1)
    if j >= i:
        j += 1
    return i, j


@njit
def action_to_value(action, h, l):
    if action == H:
        return h
    else:
        return l

# =========================================================
# One interaction
# =========================================================
@njit
def play_one_interaction(player_strategies, memory, payoffs, interaction_counts, strategies, h, l, offer_ref_role, demand_ref_role):
    n = player_strategies.shape[0]

    i, j = pick_two_distinct(n)

    if np.random.random() < 0.5:
        offerer = i
        accepter = j
    else:
        offerer = j
        accepter = i

    observed_by_offerer = memory[accepter, offer_ref_role]
    observed_by_accepter = memory[offerer, demand_ref_role]

    offer = offerer_action(player_strategies[offerer],
                            observed_by_offerer,
                            strategies)

    demand = accepter_action(player_strategies[accepter],
                              observed_by_accepter,
                              strategies)

    pi_p, pi_r = mini_ug_payoff(offer, demand, h, l)

    payoffs[offerer] += pi_p
    payoffs[accepter] += pi_r

    # Count how many interactions each player participated in
    interaction_counts[offerer] += 1
    interaction_counts[accepter] += 1

    update_images(memory, offerer, accepter, offer, demand)

    return offer, demand

# =========================================================
# One generation
# =========================================================
@njit
def run_one_generation(player_strategies, memory, strategies, T_rounds, h, l, offer_ref_role, demand_ref_role):
    n = player_strategies.shape[0]      # size of the array along each dimension

    payoffs = np.zeros(n, dtype=np.float64)
    interaction_counts = np.zeros(n, dtype=np.int64)

    sum_offer = 0.0
    sum_demand = 0.0
    sum_return_payoff = 0.0
    offerer_payoff = 0.0
    accepter_payoff = 0.0
    hh_count = 0

    for _ in range(T_rounds):
        offer, demand = play_one_interaction(player_strategies, memory, payoffs, interaction_counts, strategies, h, l, offer_ref_role, demand_ref_role
        )
        if offer == H and demand == H:
            hh_count += 1

    hh_fraction = hh_count / T_rounds
    return payoffs, hh_fraction


@njit
def fermi_probability(payoff_difference, beta):
    x = beta * payoff_difference

    if x > 500.0:
        return 1.0
    elif x < -500.0:
        return 0.0
    else:
        return 1.0 / (1.0 + np.exp(-x))


@njit
def fermi_update(player_strategies, new_player_strategies, payoffs, beta, mutation_rate, i):

    n = player_strategies.shape[0]

    # Select comparison individual j, excluding i
    j = np.random.randint(0, n - 1)
    if j >= i:
        j += 1

    # Fermi imitation probability
    prob = fermi_probability(payoffs[j] - payoffs[i], beta)

    if np.random.random() < prob:
        if np.random.random() > mutation_rate:
            new_player_strategies[i] = player_strategies[j]
        else:
            new_player_strategies[i] = np.random.randint(0, 16)
# # =========================================================
# 16-strategy frequencies
# =========================================================
@njit
def strategy_frequencies(player_strategies):
    n = player_strategies.shape[0]
    freq = np.zeros(16, dtype=np.float64)

    for i in range(n):
        freq[player_strategies[i]] += 1.0

    freq /= n
    return freq
# =========================================================
# One ensemble run
# =========================================================

@njit
def seed_numba(seed):
    np.random.seed(seed)


def run_one_ensemble(n, T_rounds, n_generations, h, l, beta, offer_ref_role, demand_ref_role, seed, mutation_rate):
    np.random.seed(seed)
    seed_numba(seed)

    initial_strategy_idx = np.int8(0)   # (0,0,0,0)
    player_strategies = np.full(n, initial_strategy_idx, dtype=np.int8)

    memory = np.full((n, 2), H, dtype=np.int8)  

    hh_fraction_gen = np.zeros(n_generations, dtype=np.float64)
    freq_history = np.zeros((n_generations, 16), dtype=np.float64)

    STRATEGIES = build_16_strategies()

    for gen in range(n_generations):
       
        payoffs, hh_fraction = run_one_generation(player_strategies, memory, STRATEGIES, T_rounds, h, l, offer_ref_role, demand_ref_role)

        hh_fraction_gen[gen] = hh_fraction
        freq_history[gen, :] = strategy_frequencies(player_strategies)      #pre-update frequency
        n_imitation = max(1, int(round(0.1 * n)))

        # Randomly select distinct focal individuals
        selected = np.random.permutation(n)[:n_imitation]

        # Store proposed strategy updates separately
        new_player_strategies = player_strategies.copy()

        for i in selected:
            fermi_update(player_strategies, new_player_strategies, payoffs, beta, mutation_rate, i)

        # Apply all strategy updates simultaneously
        player_strategies[:] = new_player_strategies
        
        # Global reset of the entire population
        memory[:, ROLE_O] = H
        memory[:, ROLE_A] = H
        
    return hh_fraction_gen, freq_history

# =========================================================
# Main ensemble average using MPI
# =========================================================
def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    n_generations = 200000
    n_ensembles = 5000

    h = 0.5
    l = 0.05
    beta = 1.0
    mutation_rate = 0.01

    if rank == 0:
        os.makedirs("Data", exist_ok=True)     # FIX 5: make sure Data/ exists
        print(f"n_players: {n}")
        print(f"n_generations: {n_generations}")
        print(f"T_rounds: {T_rounds}")
        print(f"n_ensembles: {n_ensembles}")
        print(f"MPI processes: {size}")
        print(f"offer_ref_role_demand_ref_role: {(offer_ref_role, demand_ref_role)}")
    comm.Barrier()

    # -----------------------------------------------------
    # Divide ensembles among MPI ranks
    # -----------------------------------------------------
    base = n_ensembles // size
    rem = n_ensembles % size

    if rank < rem:
        start_ens = rank * (base + 1)
        end_ens = start_ens + base + 1
    else:
        start_ens = rem * (base + 1) + (rank - rem) * base
        end_ens = start_ens + base

    local_count = end_ens - start_ens
    print(f"Rank {rank}: running ensembles {start_ens} to {end_ens - 1}")

    # -----------------------------------------------------
    # Local accumulators: SUM and SUM OF SQUARES
    # -----------------------------------------------------
    local_sum_hh = np.zeros(n_generations, dtype=np.float64)
    local_sum_freq = np.zeros((n_generations, 16), dtype=np.float64)
    local_sumsq_hh = np.zeros(n_generations, dtype=np.float64)
    local_sumsq_freq = np.zeros((n_generations, 16), dtype=np.float64)

    for ens in range(start_ens, end_ens):
        hh_fraction_gen, freq_history = run_one_ensemble(
            n=n, T_rounds=T_rounds, n_generations=n_generations,
            h=h, l=l, beta=beta,
            offer_ref_role=offer_ref_role, demand_ref_role=demand_ref_role,
            seed=42 + ens, mutation_rate=mutation_rate
        )

        local_sum_hh += hh_fraction_gen
        local_sum_freq += freq_history
        local_sumsq_hh += hh_fraction_gen ** 2
        local_sumsq_freq += freq_history ** 2

        if (ens - start_ens + 1) % 10 == 0:
            print(f"Rank {rank}: completed {ens - start_ens + 1}/{local_count}")

    # -----------------------------------------------------
    # MPI reductions (sums on rank 0)
    # -----------------------------------------------------
    def reduce_sum(local):
        out = np.zeros_like(local) if rank == 0 else None
        comm.Reduce(local, out, op=MPI.SUM, root=0)
        return out

    sum_hh = reduce_sum(local_sum_hh)
    sum_freq = reduce_sum(local_sum_freq)
    sumsq_hh = reduce_sum(local_sumsq_hh)
    sumsq_freq = reduce_sum(local_sumsq_freq)

    # -----------------------------------------------------
    # Rank 0: mean, s, SEM, and save
    # -----------------------------------------------------
    if rank == 0:
        N = n_ensembles

        # FIX 2/3: turn sums into mean, sample std s (N-1), and SEM = s/sqrt(N)
        def mean_std_sem(total, total_sq):
            mean = total / N
            var = (total_sq - N * mean ** 2) / (N - 1)
            var = np.maximum(var, 0.0)         # guard against round-off
            s = np.sqrt(var)
            return mean, s, s / np.sqrt(N)

        m_hh, s_hh, e_hh = mean_std_sem(sum_hh, sumsq_hh)
        m_fr, s_fr, e_fr = mean_std_sem(sum_freq, sumsq_freq)

        gens = np.arange(n_generations)
        tag = (f"gen_{n_generations}_n_players:{n}_T_rounds:{T_rounds}"
               f"_offer_{offer_ref_role}_demand_{demand_ref_role}")

        # Fairness level (HH fraction): mean, s, SEM vs generation
        np.savetxt(
            f"Data/fairness_stats_{tag}.dat",
            np.column_stack((gens, m_hh, s_hh, e_hh)),
            header="g hh_mean hh_s hh_sem",
            fmt=["%d", "%.8f", "%.8f", "%.8f"]
        )

        # 16 strategy frequencies: mean, s, SEM vs generation (3 files)
        hdr = "g " + " ".join(f"s{k}" for k in range(16))
        fmt = ["%d"] + ["%.8f"] * 16

        np.savetxt(f"Data/strategy_freq_mean_{tag}.dat",
                   np.column_stack((gens, m_fr)), header=hdr, fmt=fmt)
        np.savetxt(f"Data/strategy_freq_std_{tag}.dat",
                   np.column_stack((gens, s_fr)), header=hdr, fmt=fmt)
        np.savetxt(f"Data/strategy_freq_sem_{tag}.dat",
                   np.column_stack((gens, e_fr)), header=hdr, fmt=fmt)

        print("All MPI ensemble runs completed.")
        print("Files saved successfully.")


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    start = time.perf_counter()

    if rank == 0:
        print(f"Process started at: {datetime.now().strftime('%H:%M:%S')}")

    main()

    if rank == 0:
        end = time.perf_counter()
        print(f"\nTotal runtime: {end - start:.4f} seconds")
        print(f"Total runtime: {(end - start)/60:.2f} minutes")
        print(f"Process finished at: {datetime.now():%H:%M:%S}")