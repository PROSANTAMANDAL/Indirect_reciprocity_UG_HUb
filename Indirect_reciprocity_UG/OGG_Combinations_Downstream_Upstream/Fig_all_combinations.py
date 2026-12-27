import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, 
    "font.size": 14,
    "axes.linewidth": 1.0,
})

# ===============================
# Parameters
# ===============================
n_generations = 200000
n_total = 100
T_rounds = 4950
n_ensembles = 5000       
tail_fraction = 0.10

USE_OFFER_MEMORY = 0
USE_ACCEPT_MEMORY = 1

SCENARIOS = {
    "OO": (USE_OFFER_MEMORY, USE_OFFER_MEMORY),
    "OA": (USE_OFFER_MEMORY, USE_ACCEPT_MEMORY),
    "AO": (USE_ACCEPT_MEMORY, USE_OFFER_MEMORY),
    "AA": (USE_ACCEPT_MEMORY, USE_ACCEPT_MEMORY),
}

# ===============================
# Command-line arguments
# ===============================
if len(sys.argv) != 4:
    raise SystemExit(
        "Usage: python3 Fig_all_combinations.py "
        "<down_offer_role> <down_demand_role> <up_scenario>\n"
        "Example: python3 Fig_all_combinations.py 0 1 OA"
    )

down_offer_role = int(sys.argv[1])
down_demand_role = int(sys.argv[2])
up_scenario = sys.argv[3].upper()

if down_offer_role not in (0, 1):
    raise ValueError("down_offer_role must be 0 or 1")
if down_demand_role not in (0, 1):
    raise ValueError("down_demand_role must be 0 or 1")
if up_scenario not in SCENARIOS:
    raise ValueError("up_scenario must be OO, OA, AO, or AA")

offer_ref_role, demand_ref_role = SCENARIOS[up_scenario]

# ===============================
# File names
# ===============================
tag = (f"gen_{n_generations}_n_{n_total}_T_{T_rounds}"
       f"_down_{down_offer_role}{down_demand_role}_up_{up_scenario}")

data_dir = 'Data'

freq_file = f"{data_dir}/strategy_freq_mean_{tag}.dat"
sem_file = f"{data_dir}/strategy_freq_sem_{tag}.dat"
fair_file = f"{data_dir}/fairness_stats_{tag}.dat"
runs_file = f"{data_dir}/strategy_freq_tail_runs_{tag}.dat" 


# ===============================
# Strategies and groups (order: F, U, S, A, Other)
# ===============================
STRATEGIES = [(a, b, c, d) for a in (0, 1) for b in (0, 1)
              for c in (0, 1) for d in (0, 1)]

FAIR = {(1,1,1,1), (1,1,1,0), (1,0,1,1), (1,0,1,0)}


def make_groups(unfair, spite, altruist):
    """F, U, S, A, plus Other = every strategy not listed."""
    other = set(STRATEGIES) - FAIR - unfair - spite - altruist
    return [FAIR, unfair, spite, altruist, other]


GROUPS_A = make_groups(                       # downstream (1,1), upstream OO
    unfair={(0,0,0,0), (1,0,0,0)},
    spite={(0,0,1,0), (0,0,1,1), (0,1,1,0), (0,1,1,1)},
    altruist={(0,1,0,0), (1,1,0,0)},
)
GROUPS_B = make_groups(                       # downstream (1,0), upstream OA
    unfair={(0,0,0,0), (0,0,1,0), (1,0,0,0)},
    spite={(0,0,0,1), (0,0,1,1), (0,1,1,1)},
    altruist={(0,1,0,0), (1,1,0,0), (1,1,0,1)},
)
GROUPS_C = make_groups(                       # downstream (0,1), upstream AO
    unfair={(0,0,0,0)},
    spite={(0,0,1,0), (0,0,1,1)},
    altruist={(1,0,0,0), (1,1,0,0)},
)
GROUPS_D = make_groups(                       # downstream (0,0), upstream AA
    unfair={(0,0,0,0), (0,0,1,0)},
    spite={(0,0,0,1), (0,0,1,1)},             # as in plot.py
    altruist={(1,0,0,0), (1,0,0,1), (1,1,0,0), (1,1,0,1)},
)

dn_groups = {(1, 1): GROUPS_A, (1, 0): GROUPS_B,
             (0, 1): GROUPS_C, (0, 0): GROUPS_D}
up_groups = {"OO": GROUPS_A, "OA": GROUPS_B, "AO": GROUPS_C, "AA": GROUPS_D}


def membership(groups):
    """5 x 16 matrix: M[g, k] = 1 if strategy k is in group g."""
    M = np.array([[float(s in g) for s in STRATEGIES] for g in groups])
    assert np.all(M.sum(axis=0) == 1), "each strategy must be in exactly one group"
    return M


M_dn = membership(dn_groups[(down_offer_role, down_demand_role)])
M_up = membership(up_groups[up_scenario])


# ===============================
# Load tail window (last 10% of generations)
# ===============================
def load_tail(path):
    data = np.genfromtxt(path, skip_header=1, ndmin=2)
    if data.shape[1] != 33:
        raise ValueError(f"Expected 33 columns in {path}, got {data.shape[1]}")
    n_tail = max(1, int(round(tail_fraction * len(data))))
    return data[-n_tail:, 1:]


mean_tail = load_tail(freq_file).mean(axis=0)


def normalized_groups(freq, M):
    return M @ freq / freq.sum()


dn = normalized_groups(mean_tail[:16], M_dn)
up = normalized_groups(mean_tail[16:], M_up)

# ===============================
# Error bars
# ===============================
dn_err = up_err = None

if os.path.exists(runs_file):
    # SEM from the scatter between runs (jackknife), scaled to n_ensembles
    runs = np.loadtxt(runs_file, ndmin=2)
    N = len(runs)
    if N < 2 or runs.shape[1] != 32:
        raise ValueError(f"Expected (n_runs >= 2, 32) in {runs_file}, got {runs.shape}")

    def group_err(part, M):
        G = part @ M.T
        T = part.sum(axis=1)
        loo = (G.sum(axis=0) - G) / (T.sum() - T)[:, None]
        sem_N = np.sqrt((N - 1) / N * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
        return sem_N * np.sqrt(N / n_ensembles)

    dn_err = group_err(runs[:, :16], M_dn)
    up_err = group_err(runs[:, 16:], M_up)
    err_kind = f"SEM (scatter of {N} runs, scaled to {n_ensembles})"
elif os.path.exists(sem_file):
    # Per-strategy SEMs only: this is an UPPER BOUND on each group's SEM
    sem_tail = load_tail(sem_file).mean(axis=0)

    def group_err(freq, sem, M, r):
        return np.abs(M - r[:, None]) @ sem / freq.sum()

    dn_err = group_err(mean_tail[:16], sem_tail[:16], M_dn, dn)
    up_err = group_err(mean_tail[16:], sem_tail[16:], M_up, up)
    err_kind = "UPPER BOUND on SEM (from per-strategy SEM file)"
else:
    err_kind = "none (no SEM or runs file found)"

group_labels = ["F", "U", "S", "A", "O"]
print(f"Downstream ({down_offer_role}, {down_demand_role}), upstream {up_scenario}")
print(f"Error bars: {err_kind}")
for i, name in enumerate(group_labels):
    ed = "" if dn_err is None else f" +/- {dn_err[i]:.4f}"
    eu = "" if up_err is None else f" +/- {up_err[i]:.4f}"
    print(f"{name:6s} down = {dn[i]:.4f}{ed}   up = {up[i]:.4f}{eu}")

# ===============================
# Plot: normalized group frequencies
# ===============================
group_colors = ['#90EE90', '#FFB6B6', '#fff9b6', '#b6fbff', 'lightgray']

x = np.arange(len(group_labels))
width = 0.25

fig, ax = plt.subplots(figsize=(3.0, 3.0))

style = dict(width=width, color=group_colors, edgecolor="black",
             capsize=2.0, error_kw=dict(lw=0.8))

ax.bar(x - width / 2, dn, yerr=dn_err, label="Downstream", **style)
ax.bar(x + width / 2, up, yerr=up_err, label="Upstream", hatch="////", **style)

ax.set_xticks(x)
ax.set_xticklabels(group_labels)
ax.set_yticks([0.0, 0.5, 1.0])
ax.set_ylim(0, 1.01)
ax.margins(x=0.05)

plt.tight_layout()
out_dir = "Clubbing/all_16_combinations"
os.makedirs(out_dir, exist_ok=True)
plt.savefig(f"{out_dir}/classified_frequency_{tag}scenario_name_{up_scenario}.png",
            dpi=300, bbox_inches="tight")

# ===============================
# Plot : fairness level vs generation (mean +/- SEM)
# ===============================
fair = np.loadtxt(fair_file, ndmin=2)          # g, hh_mean, hh_s, hh_sem
generations, fair_mean, _, fair_sem = fair.T

n_tail_f = max(1, int(round(tail_fraction * len(fair_mean))))
print(f"Fairness level (tail mean): {fair_mean[-n_tail_f:].mean():.6f}")

fig, ax = plt.subplots(figsize=(3.0, 3.0))
ax.fill_between(generations, fair_mean - fair_sem, fair_mean + fair_sem,
                color="darkgreen", alpha=0.25, linewidth=0)
ax.plot(generations, fair_mean, color="darkgreen", linewidth=1.5)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylim(0, 1)
ax.set_xticks([0, n_generations // 2, n_generations])
formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((5, 5))
ax.xaxis.set_major_formatter(formatter)
ax.margins(x=0.02)

plt.tight_layout()
plt.savefig(f"Fig/fairness_level_{tag}.png", dpi=300, bbox_inches="tight")
