import sys
import os

import numpy as np
from numba import njit
from mpi4py import MPI
import time
from datetime import datetime
# ==================================
# Read command-line arguments
# ==================================
if len(sys.argv) != 4:
    print("Usage: python main.py n T_rounds scenario_name")
    sys.exit(1)

n = int(sys.argv[1])             
T_rounds = int(sys.argv[2])      
scenario_name = sys.argv[3]

# =========================================================
# Constants
# =========================================================
H = 1
L = 0

# Which memory source is consulted
USE_OFFER_MEMORY = 0   # last offer received from opponent: H/L
USE_ACCEPT_MEMORY = 1  # last demand received from opponent: H/L

# =========================================================
# Mini ultimatum game payoff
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
# Get relevant memory state
# Returned state is binary 0/1
# =========================================================
@njit
def get_memory_state(player, memory_source, offer_mem, accept_mem):             # individual-specific (private) memory,
    if memory_source == USE_OFFER_MEMORY:
        return offer_mem[player]    # H / L
    else:
        return accept_mem[player]   # H / L

@njit
def choose_offer(strategy, player, offer_mem, accept_mem, offerer_source):
    p_o, q_o, p_a, q_a = strategy
    state = get_memory_state(player, offerer_source, offer_mem, accept_mem)

    if state == 1:
        return H if p_o == 1 else L
    else:
        return H if q_o == 1 else L


# =========================================================
# Accepter action
# if consulted state == 1 use p_a, else q_a
# =========================================================
@njit
def choose_demand(strategy, player, offer_mem, accept_mem, accepter_source):
    p_o, q_o, p_a, q_a = strategy
    state = get_memory_state(player, accepter_source, offer_mem, accept_mem)

    if state == 1:
        return H if p_a == 1 else L
    else:
        return H if q_a == 1 else L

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

@njit
def update_upstream_memory(offerer, accepter, offer, demand, offer_mem, accept_mem):

    # Offerer's memory:
    # remember the last demand received from the opponent
    accept_mem[offerer] = demand  

    # Accepter's memory:
    # remember the last offer received from the opponent
    offer_mem[accepter] = offer   

# =========================================================
# One interaction under chosen scenario
# =========================================================
@njit
def one_interaction_up(
    player_strategies,
    strategies,
    offer_mem,
    accept_mem,
    payoffs,
    interaction_counts,
    h,
    l,
    offerer_source,
    accepter_source
):
    n = player_strategies.shape[0]

    # choose two distinct players
    i, j = pick_two_distinct(n)

    # random role assignment
    if np.random.random() < 0.5:
        offerer = i
        accepter = j
    else:
        offerer = j
        accepter = i

    strat_o = strategies[player_strategies[offerer]]
    strat_a = strategies[player_strategies[accepter]]

    # choose actions according to scenario
    offer = choose_offer(strat_o, offerer, offer_mem, accept_mem, offerer_source)
    demand = choose_demand(strat_a, accepter, offer_mem, accept_mem, accepter_source)


    # payoffs
    pi_p, pi_r = mini_ug_payoff(offer, demand, h, l)
    payoffs[offerer] += pi_p
    payoffs[accepter] += pi_r

    # Count how many interactions each player participated in
    interaction_counts[offerer] += 1
    interaction_counts[accepter] += 1

    # update role-specific memories
    update_upstream_memory(offerer, accepter, offer, demand, offer_mem, accept_mem)

    return offer, demand


# =========================================================
# One generation
# Each generation = T_rounds random anonymous interactions
# =========================================================
@njit
def run_one_generation(player_strategies, offer_mem, accept_mem, strategies, T_rounds, h, l, offerer_source, accepter_source ):
    n = player_strategies.shape[0]

    payoffs = np.zeros(n, dtype=np.float64)
    interaction_counts = np.zeros(n, dtype=np.int64)

    hh_count = 0

    for _ in range(T_rounds):
        offer, demand = one_interaction_up(player_strategies, strategies, offer_mem, accept_mem, payoffs, interaction_counts, h, l, offerer_source, accepter_source)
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
# =========================================================
# Fermi update
# =========================================================
@njit
def fermi_update(player_strategies, new_player_strategies, payoffs, beta, mu, i):

    n = player_strategies.shape[0]

    # Select comparison individual j, different from i
    j = np.random.randint(0, n - 1)
    if j >= i:
        j += 1

    # Fermi imitation probability
    prob = fermi_probability(payoffs[j] - payoffs[i], beta)

    if np.random.random() < prob:

        # Imitation
        if np.random.random() > mu:
            new_player_strategies[i] = player_strategies[j]

        # Mutation
        else:
            new_player_strategies[i] = np.random.randint(0, 16)

# =========================================================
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
# Scenario helper
# OO : offerer uses offer-memory, accepter uses offer-memory
# OA : offerer uses offer-memory, accepter uses accept-memory
# AO : offerer uses accept-memory, accepter uses offer-memory
# AA : offerer uses accept-memory, accepter uses accept-memory
# =========================================================
def scenario_to_sources(scenario_name):
    if scenario_name == "OO":
        return USE_OFFER_MEMORY, USE_OFFER_MEMORY
    elif scenario_name == "OA":
        return USE_OFFER_MEMORY, USE_ACCEPT_MEMORY
    elif scenario_name == "AO":
        return USE_ACCEPT_MEMORY, USE_OFFER_MEMORY
    elif scenario_name == "AA":
        return USE_ACCEPT_MEMORY, USE_ACCEPT_MEMORY
    else:
        raise ValueError("scenario_name must be one of: 'OO', 'OA', 'AO', 'AA'")

# =========================================================
# Initialize memories of gratitude correctly
# =========================================================
def initialize_memories(n_players, init_offer_memory, init_accept_memory):

    # Offer memory: player's previous offer H/L
    if init_offer_memory == "random":
        offer_mem = np.random.randint(0, 2, size=n_players, dtype=np.int64)
    elif init_offer_memory == "H":
        offer_mem = np.full(n_players, H, dtype=np.int64)
    elif init_offer_memory == "L":
        offer_mem = np.full(n_players, L, dtype=np.int64)
    else:
        raise ValueError("init_offer_memory must be 'random', 'H', or 'L'")

    # Accept memory: player's previous demand H/L
    if init_accept_memory == "random":
        accept_mem = np.random.randint(0, 2, size=n_players, dtype=np.int64)
    elif init_accept_memory == "H":
        accept_mem = np.full(n_players, H, dtype=np.int64)
    elif init_accept_memory == "L":
        accept_mem = np.full(n_players, L, dtype=np.int64)
    else:
        raise ValueError("init_accept_memory must be 'random', 'H', or 'L'")

    return offer_mem, accept_mem

# =========================================================
# One ensemble run
# =========================================================
@njit
def seed_numba(seed):
    np.random.seed(seed)


def run_one_ensemble(n_players, n_generations, T_rounds, h, l, beta, mu, scenario_name=None, init_offer_memory=None, init_accept_memory=None, seed=None ):
    np.random.seed(seed)
    seed_numba(seed)

    strategies = build_16_strategies()
    offerer_source, accepter_source = scenario_to_sources(scenario_name)

    # random initial strategies for population
    # player_strategies = np.random.randint(0, 16, size=n_players, dtype=np.int64)
    initial_strategy_idx = np.int8(0)   # (0,0,0,0)
    player_strategies = np.full(n_players, initial_strategy_idx, dtype=np.int8)

    # correct memory initialization
    offer_mem, accept_mem = initialize_memories(n_players, init_offer_memory=init_offer_memory, init_accept_memory=init_accept_memory)

    hh_fraction_gen = np.zeros(n_generations, dtype=np.float64)
    freq_history = np.zeros((n_generations, 16), dtype=np.float64)

    for gen in range(n_generations):
        payoffs, hh_fraction = run_one_generation(player_strategies, offer_mem, accept_mem, strategies, T_rounds, h, l, offerer_source, accepter_source)

        hh_fraction_gen[gen] = hh_fraction
        freq_history[gen, :] = strategy_frequencies(player_strategies)
        
        # imitation updates: do 10 % updates per generation
        n_updates = max(1, int(round(0.1 * n_players)))
        # Select distinct individuals without replacement
        selected = np.random.permutation(n_players)[:n_updates]

        # Temporary array for synchronous updating
        new_player_strategies = player_strategies.copy()

        for i in selected:
            fermi_update(player_strategies, new_player_strategies, payoffs, beta, mu, i)
        # Apply all updates simultaneously
        player_strategies[:] = new_player_strategies

        # Global memory reset: all individuals
        offer_mem[:] = H
        accept_mem[:] = H
        
    return hh_fraction_gen, freq_history


# =========================================================
# Main ensemble average
# =========================================================

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---------------- parameters ----------------
    # # ==================================
    # # Initial memory settings
    # # ==================================
    init_offer_memory = "H"   
    init_accept_memory = "H" 
    
    n_players = n        # use your global n
    # n_players = 100
    # T_rounds = 4950
    n_generations = 200000
    n_ensembles = 5000

    h = 0.5
    l = 0.05
    beta = 1.0
    mu = 0.01
    # scenario_name = "OO"   # choose from "OO", "OA", "AO", "AA"

    if rank == 0:
        print(f"MPI processes: {size}")
        print(f"n_players: {n_players}")
        print(f"n_generations: {n_generations}")
        print(f"T_rounds: {T_rounds}")
        print(f"n_ensembles: {n_ensembles}")
        print(f"scenario_name: {scenario_name}")

    # ---------------- divide ensembles ----------------
    base = n_ensembles // size
    rem = n_ensembles % size

    if rank < rem:
        start_ens = rank * (base + 1)
        end_ens = start_ens + base + 1
    else:
        start_ens = rem * (base + 1) + (rank - rem) * base
        end_ens = start_ens + base

    local_count = end_ens - start_ens
    if rank == 0:
        print(f"Rank {rank}: running ensembles {start_ens} to {end_ens - 1}")

    # ---------------- local accumulators ----------------
    local_sum_hh = np.zeros(n_generations, dtype=np.float64)
    local_sum_freq = np.zeros((n_generations, 16), dtype=np.float64)
    local_sumsq_hh = np.zeros(n_generations, dtype=np.float64)
    local_sumsq_freq = np.zeros((n_generations, 16), dtype=np.float64)

    # ---------------- run ensembles ----------------
    for ens in range(start_ens, end_ens):

        hh_fraction_gen, freq_history = run_one_ensemble(n_players=n_players, n_generations=n_generations, T_rounds=T_rounds, h=h, l=l, 
            beta=beta, mu=mu, scenario_name=scenario_name, init_offer_memory=init_offer_memory, 
            init_accept_memory=init_accept_memory, seed=ens + 1)


        local_sum_hh += hh_fraction_gen
        local_sum_freq += freq_history
        local_sumsq_hh += hh_fraction_gen ** 2
        local_sumsq_freq += freq_history ** 2

        if (ens - start_ens + 1) % 10 == 0:
            print(f"Rank {rank}: completed {ens - start_ens + 1}/{local_count}")

    # ---------------- MPI reduce (sums on rank 0) ----------------
    def reduce_sum(local):
        out = np.zeros_like(local) if rank == 0 else None
        comm.Reduce(local, out, op=MPI.SUM, root=0)
        return out

    sum_hh = reduce_sum(local_sum_hh)
    sum_freq = reduce_sum(local_sum_freq)
    sumsq_hh = reduce_sum(local_sumsq_hh)
    sumsq_freq = reduce_sum(local_sumsq_freq)

    # ---------------- rank 0: mean, s, SEM, save ----------------
    if rank == 0:
        N = n_ensembles

        # mean, sample std s (N-1), SEM = s / sqrt(N)
        def mean_std_sem(total, total_sq):
            mean = total / N
            var = (total_sq - N * mean ** 2) / (N - 1)
            var = np.maximum(var, 0.0)         # guard against round-off
            s = np.sqrt(var)
            return mean, s, s / np.sqrt(N)

        m_hh, s_hh, e_hh = mean_std_sem(sum_hh, sumsq_hh)
        m_fr, s_fr, e_fr = mean_std_sem(sum_freq, sumsq_freq)

        os.makedirs("Data", exist_ok=True)
        gens = np.arange(n_generations)
        tag = (f"gen_{n_generations}_n_players:{n_players}_T_rounds:{T_rounds}"
               f"_scenario_name_{scenario_name}")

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

        STRATEGIES = build_16_strategies()
        final_freq = m_fr[-1]

        print("\nFinal ensemble-averaged frequencies:")
        for k in range(16):
            print(f"{k:2d}  {STRATEGIES[k]} : {final_freq[k]:.4f}")

        print("\nAll MPI ensemble runs completed.")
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
