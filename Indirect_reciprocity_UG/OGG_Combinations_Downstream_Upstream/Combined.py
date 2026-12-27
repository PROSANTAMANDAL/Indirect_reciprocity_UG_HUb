import sys
import os
import time
from datetime import datetime
import numpy as np
from mpi4py import MPI
from numba import njit

if len(sys.argv) != 6:
    print("Usage: python3 Combine.py down_offer_ref_role down_demand_ref_role up_scenario n T_rounds")
    sys.exit(1)

down_offer_role = int(sys.argv[1])
down_demand_role = int(sys.argv[2])
up_scenario = sys.argv[3]
n = int(sys.argv[4])
T_rounds = int(sys.argv[5])
# =========================================================
# Constants
# =========================================================
H = np.int8(1)
L = np.int8(0)

ROLE_O = 0
ROLE_A = 1

USE_OFFER_MEMORY = 0
USE_ACCEPT_MEMORY = 1

MECH_DOWN = 0
MECH_UP = 1

if down_offer_role not in (ROLE_O, ROLE_A):
    raise ValueError("down_offer_role must be 0 or 1")

if down_demand_role not in (ROLE_O, ROLE_A):
    raise ValueError("down_demand_role must be 0 or 1")

if up_scenario not in ("OO", "OA", "AO", "AA"):
    raise ValueError("up_scenario must be OO, OA, AO, or AA")

if n < 2:
    raise ValueError("Population size n must be at least 2")

if T_rounds <= 0:
    raise ValueError("T_rounds must be positive")
# =========================================================
# Scenario helper for upstream memory source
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
        raise ValueError("scenario_name must be OO, OA, AO, or AA")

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
# Downstream action rules
# =========================================================
@njit
def proposer_action_down(strategy_idx, observed_image, strategies):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]

    if observed_image == H:
        return H if p_o == 1 else L
    else:
        return H if q_o == 1 else L

@njit
def responder_action_down(strategy_idx, observed_image, strategies):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]

    if observed_image == H:
        return H if p_a == 1 else L
    else:
        return H if q_a == 1 else L

@njit
def update_images_down(public_memory, proposer, responder, offer, demand):
    public_memory[proposer, ROLE_O] = offer
    public_memory[responder, ROLE_A] = demand

# =========================================================
# Upstream action rules
# =========================================================
@njit
def get_up_memory_state(player, memory_source, offer_mem, accept_mem):
    if memory_source == USE_OFFER_MEMORY:
        return offer_mem[player]
    else:
        return accept_mem[player]

@njit
def choose_offer_up(strategy_idx, player, strategies, offer_mem, accept_mem, offer_ref_role):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]

    state = get_up_memory_state(player, offer_ref_role, offer_mem, accept_mem)

    if state == H:
        return H if p_o == 1 else L
    else:
        return H if q_o == 1 else L

@njit
def choose_demand_up(strategy_idx, player, strategies, offer_mem, accept_mem, demand_ref_role):
    p_o, q_o, p_a, q_a = strategies[strategy_idx]

    state = get_up_memory_state(player, demand_ref_role, offer_mem, accept_mem)

    if state == H:
        return H if p_a == 1 else L
    else:
        return H if q_a == 1 else L

@njit
def update_up_memory(proposer, responder, offer, demand, offer_mem, accept_mem):
    offer_mem[responder] = offer
    accept_mem[proposer] = demand

# =========================================================
# Mini ultimatum payoff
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
# One interaction
# =========================================================
@njit
def play_one_interaction(
    player_strategy,
    player_mechanism,
    public_memory,
    offer_mem,
    accept_mem,
    payoffs,
    interaction_counts,
    strategies,
    h,
    l,
    down_offer_role,
    down_demand_role,
    offer_ref_role,
    demand_ref_role,
):

    n = player_strategy.shape[0]

    i, j = pick_two_distinct(n)

    if np.random.random() < 0.5:
        proposer = i
        responder = j
    else:
        proposer = j
        responder = i

    # proposer action
    if player_mechanism[proposer] == MECH_DOWN:
        observed = public_memory[responder, down_offer_role]
        offer = proposer_action_down(player_strategy[proposer], observed, strategies)
    else:
        offer = choose_offer_up(player_strategy[proposer], proposer, strategies, offer_mem, accept_mem, offer_ref_role)

    # responder action
    if player_mechanism[responder] == MECH_DOWN:
        observed = public_memory[proposer, down_demand_role]
        demand = responder_action_down(player_strategy[responder], observed, strategies)
    else:
        demand = choose_demand_up(player_strategy[responder], responder, strategies, offer_mem, accept_mem, demand_ref_role)

    pi_p, pi_r = mini_ug_payoff(offer, demand, h, l)

    payoffs[proposer] += pi_p
    payoffs[responder] += pi_r

    # Count how many interactions each player participated in
    interaction_counts[proposer] += 1
    interaction_counts[responder] += 1

    update_images_down(public_memory, proposer, responder, offer, demand)
    update_up_memory(proposer, responder, offer, demand, offer_mem, accept_mem)

    return offer, demand

# =========================================================
# One generation
# =========================================================
@njit
def run_one_generation(player_strategy, player_mechanism, public_memory, offer_mem, accept_mem, strategies, 
    T_rounds, h, l, down_offer_role, down_demand_role, offer_ref_role, demand_ref_role,):

    n = player_strategy.shape[0]
    payoffs = np.zeros(n, dtype=np.float64)
    interaction_counts = np.zeros(n, dtype=np.int64)

    hh_count = 0

    for _ in range(T_rounds):
        offer, demand = play_one_interaction(
            player_strategy,
            player_mechanism,
            public_memory,
            offer_mem,
            accept_mem,
            payoffs,
            interaction_counts,
            strategies,
            h,
            l,
            down_offer_role,
            down_demand_role,
            offer_ref_role,
            demand_ref_role,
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
# =========================================================
# Fermi update
# =========================================================
@njit
def fermi_update( player_strategy, player_mechanism, new_player_strategy, new_player_mechanism, payoffs, beta, mutation_rate, i):
    n = player_strategy.shape[0]

    # Randomly select comparison individual j, excluding i
    j = np.random.randint(0, n - 1)
    if j >= i:
        j += 1

    # Fermi imitation probability
    prob = fermi_probability(payoffs[j] - payoffs[i], beta)

    if np.random.random() < prob:

        # Imitation: copy both strategy and mechanism
        if np.random.random() > mutation_rate:
            new_player_strategy[i] = player_strategy[j]
            new_player_mechanism[i] = player_mechanism[j]

        # Mutation: independently assign strategy and mechanism
        else:
            new_player_strategy[i] = np.random.randint(0, 16)
            new_player_mechanism[i] = np.random.randint(0, 2)

@njit(cache=True)
def apply_fermi_updates(player_strategy, player_mechanism, payoffs,
                        beta, mutation_rate, n_imitation):
    n = player_strategy.shape[0]

    # focal individuals, without replacement
    selected = np.random.permutation(n)[:n_imitation]

    # proposed updates stored separately (synchronous update)
    new_strategy = player_strategy.copy()
    new_mechanism = player_mechanism.copy()

    for k in range(n_imitation):
        fermi_update(player_strategy, player_mechanism,
                     new_strategy, new_mechanism,
                     payoffs, beta, mutation_rate, selected[k])

    player_strategy[:] = new_strategy
    player_mechanism[:] = new_mechanism
# =========================================================
# Frequencies of 32 types:
# 0--15   : downstream strategies
# 16--31  : upstream strategies
# =========================================================

@njit
def type_frequencies(player_strategy, player_mechanism):

    n = player_strategy.shape[0]
    freq = np.zeros(32, dtype=np.float64)

    for i in range(n):
        mech = player_mechanism[i]
        strat = player_strategy[i]

        type_index = mech * 16 + strat
        freq[type_index] += 1.0

    freq /= n

    return freq



@njit
def seed_numba(seed):
    np.random.seed(seed)


# ========================================================
def run_one_ensemble(n, T_rounds, n_generations, h, l, beta, offer_ref_role, demand_ref_role, seed, mutation_rate):
    np.random.seed(seed)
    seed_numba(seed)
    
    init_memory = H

    strategies = build_16_strategies()

    n_down = n // 2
    n_up = n - n_down

    player_mechanism = np.empty(n, dtype=np.int64)
    player_mechanism[:n_down] = MECH_DOWN
    player_mechanism[n_down:] = MECH_UP

    player_strategy = np.zeros(n, dtype=np.int64)               # initially all zeroth of corresponding each mechanisms

    public_memory = np.empty((n, 2), dtype=np.int8)
    public_memory[:, ROLE_O] = init_memory
    public_memory[:, ROLE_A] = init_memory

    offer_mem = np.empty(n, dtype=np.int8)
    accept_mem = np.empty(n, dtype=np.int8)
    offer_mem[:] = init_memory
    accept_mem[:] = init_memory

    hh_fraction_gen = np.zeros(n_generations, dtype=np.float64)
    freq_history = np.zeros((n_generations, 32))

    for gen in range(n_generations):

        payoffs, hh_fraction = run_one_generation(player_strategy,  player_mechanism,  public_memory,  offer_mem,  
            accept_mem,  strategies,  T_rounds,  h,  l,  down_offer_role,  down_demand_role,  offer_ref_role,  demand_ref_role)

        hh_fraction_gen[gen] = hh_fraction
        freq_history[gen] = type_frequencies(player_strategy, player_mechanism)

        n_imitation = max(1, int(round(0.1 * n)))
        apply_fermi_updates(player_strategy, player_mechanism, payoffs, beta, mutation_rate, n_imitation)

            
        # Global reset of the entire population
        public_memory[:, ROLE_O] = init_memory
        public_memory[:, ROLE_A] = init_memory
        offer_mem[:] = init_memory
        accept_mem[:] = init_memory

    return freq_history, hh_fraction_gen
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

    offer_ref_role, demand_ref_role = scenario_to_sources(up_scenario)

    if rank == 0:
        print(f"n_players: {n}")
        print(f"n_generations: {n_generations}")
        print(f"T_rounds: {T_rounds}")
        print(f"n_ensembles: {n_ensembles}")
        print(f"MPI processes: {size}")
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

    # print(f"Rank {rank}: running ensembles {start_ens} to {end_ens - 1}")
    for r in range(size):
        comm.Barrier()
        if rank == r:
            print(f"Rank {rank}: running ensembles {start_ens} to {end_ens-1}")

    # -----------------------------------------------------
    # Local accumulators: SUM and SUM OF SQUARES
    # -----------------------------------------------------
    local_sum_hh = np.zeros(n_generations, dtype=np.float64)
    local_sum_freq = np.zeros((n_generations, 32), dtype=np.float64)
    local_sumsq_hh = np.zeros(n_generations, dtype=np.float64)
    local_sumsq_freq = np.zeros((n_generations, 32), dtype=np.float64)

    # -----------------------------------------------------
    # Run assigned ensembles
    # -----------------------------------------------------
    for ens in range(start_ens, end_ens): 
        freq_history, hh_fraction_gen = run_one_ensemble(
            n=n,
            T_rounds=T_rounds,
            n_generations=n_generations,
            h=h,
            l=l,
            beta=beta,
            offer_ref_role=offer_ref_role,
            demand_ref_role=demand_ref_role,
            seed=42 + ens,
            mutation_rate=mutation_rate
        )

        local_sum_hh += hh_fraction_gen
        local_sum_freq += freq_history
        local_sumsq_hh += hh_fraction_gen ** 2
        local_sumsq_freq += freq_history ** 2

        if local_count > 0 and (ens - start_ens + 1) % 10 == 0:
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
        tag = (f"gen_{n_generations}_n_{n}_T_{T_rounds}_down_{down_offer_role}{down_demand_role}_up_{up_scenario}")

        # Fairness level (HH fraction): mean, s, SEM vs generation
        np.savetxt(
            f"../Data/fairness_stats_{tag}.dat",
            np.column_stack((gens, m_hh, s_hh, e_hh)),
            header="g hh_mean hh_s hh_sem",
            fmt=["%d", "%.8f", "%.8f", "%.8f"]
        )

        # 16 strategy frequencies: mean, s, SEM vs generation (3 files)
        hdr = "g " + " ".join(f"s{k}" for k in range(32))
        fmt = ["%d"] + ["%.8f"] * 32

        np.savetxt(f"../Data/strategy_freq_mean_{tag}.dat",
                   np.column_stack((gens, m_fr)), header=hdr, fmt=fmt)
        np.savetxt(f"../Data/strategy_freq_std_{tag}.dat",
                   np.column_stack((gens, s_fr)), header=hdr, fmt=fmt)
        np.savetxt(f"../Data/strategy_freq_sem_{tag}.dat",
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
