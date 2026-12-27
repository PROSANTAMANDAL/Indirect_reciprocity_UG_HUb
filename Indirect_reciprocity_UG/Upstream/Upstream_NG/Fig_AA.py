import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, 
    "font.size": 12,
    "axes.linewidth": 1.0,
})

os.makedirs("Clubbing", exist_ok=True)
os.makedirs("Fig/Fairness_l", exist_ok=True)

# ===============================
# Parameters
# ===============================
n_generations = 200000
n_players     = 100      
T_rounds      = 4950      
tail_frac = 0.10            # fraction of final generations used for averaging
band_type = "sem"           # time-series band in Plot 4: "sem" or "s"
scenario_name = "AA"       # one of: "OO", "OA", "AO", "AA"

# ===============================
# Make sure output folders exist
# ===============================
os.makedirs("Clubbing", exist_ok=True)
os.makedirs("Fig/Fairness_l", exist_ok=True)

tag = (f"gen_{n_generations}_n_players:{n_players}_T_rounds:{T_rounds}"
               f"_scenario_name_{scenario_name}")

# ===============================
# Load data (files written by the new main.py)
# ===============================
# fairness_stats: g hh_mean hh_s hh_sem
fair_data = np.genfromtxt(f"Data/fairness_stats_{tag}.dat", skip_header=1)

# strategy files: g s0 ... s15
freq_mean_data = np.genfromtxt(f"Data/strategy_freq_mean_{tag}.dat", skip_header=1)
freq_std_data  = np.genfromtxt(f"Data/strategy_freq_std_{tag}.dat",  skip_header=1)
freq_sem_data  = np.genfromtxt(f"Data/strategy_freq_sem_{tag}.dat",  skip_header=1)

for name, arr, ncol in [("fairness_stats", fair_data, 4),
                        ("strategy_freq_mean", freq_mean_data, 17),
                        ("strategy_freq_std", freq_std_data, 17),
                        ("strategy_freq_sem", freq_sem_data, 17)]:
    if arr.ndim != 2 or arr.shape[1] != ncol:
        raise ValueError(f"{name}: expected {ncol} columns, got shape {arr.shape}")


# ===============================
# Helper: round "mean +/- SEM" with the rules in the notes
#   SEM -> 1 sig. fig. (2 if its leading digit is 1 or 2)
#   mean -> same decimal place as the rounded SEM
# ===============================
def round_report(mean, sem):
    if not np.isfinite(sem) or sem <= 0:
        return f"{mean:.6g} +/- {sem:.2g}"
    exp = int(np.floor(np.log10(sem)))
    lead = int(sem / 10 ** exp)
    sig = 2 if lead in (1, 2) else 1
    decimals = -exp + sig - 1
    d = max(decimals, 0)
    return f"{round(mean, decimals):.{d}f} +/- {round(sem, decimals):.{d}f}"


# ===============================
# Build 16 strategies
# ===============================
def build_16_strategies():
    strategies = []
    for p_o in (0, 1):
        for q_o in (0, 1):
            for p_a in (0, 1):
                for q_a in (0, 1):
                    strategies.append((p_o, q_o, p_a, q_a))
    return np.array(strategies, dtype=np.int64)


STRATEGIES = build_16_strategies()
labels = [''.join(map(str, s)) for s in STRATEGIES]

# ===============================
# Tail average over the last tail_frac of generations
#   value = mean over the tail of the ensemble mean
#   error = mean over the tail of the per-generation SEM
# (per-generation SEM is across ensembles; averaging it over the tail is a
#  conservative estimate because neighbouring generations are correlated)
# ===============================
n_rows = freq_mean_data.shape[0]
n_tail = max(1, int(round(tail_frac * n_rows)))

gen_start = freq_mean_data[-n_tail, 0]
gen_end = freq_mean_data[-1, 0]

fre = freq_mean_data[-n_tail:, 1:].mean(axis=0)
fre_sem = freq_sem_data[-n_tail:, 1:].mean(axis=0)

print(f"Averaging last {n_tail} of {n_rows} rows "
      f"(generations {gen_start:.0f} to {gen_end:.0f})")
print("Sum of frequencies (should be ~1):", fre.sum())
print("\nStrategy frequencies (mean +/- SEM):")
for lab, m, e in zip(labels, fre, fre_sem):
    print(f"  {lab}: {round_report(m, e)}")

# ===============================
# Classifications
# ===============================
fair_set     = {(1,1,1,1), (1,1,1,0), (1,0,1,1), (1,0,1,0)}
unfair_set   = {(0,0,0,0), (0,0,1,0)}
spite_set    = {(0,0,1,1)}
altruist_set = {(1,0,0,0), (1,0,0,1), (1,1,0,0), (1,1,0,1)}
# ===============================
# Color mapping
# ===============================
color_map = {}
for s in fair_set:
    color_map[s] = '#90EE90'        # light green
for s in unfair_set:
    color_map[s] = '#FFB6B6'        # light red
for s in spite_set:
    color_map[s] = '#FFA07A'        # light salmon/orange
for s in altruist_set:
    color_map[s] = '#ADD8E6'        # light blue

colors = [color_map.get(tuple(s), 'lightgray') for s in STRATEGIES]

# ===============================
# Summed frequencies per group
# (no error bars: strategy frequencies are correlated, so group SEMs cannot
#  be obtained by adding the individual SEMs)
# ===============================
all_named = fair_set | unfair_set | spite_set | altruist_set

fair_sum     = sum(fre[i] for i, s in enumerate(STRATEGIES) if tuple(s) in fair_set)
unfair_sum   = sum(fre[i] for i, s in enumerate(STRATEGIES) if tuple(s) in unfair_set)
spite_sum    = sum(fre[i] for i, s in enumerate(STRATEGIES) if tuple(s) in spite_set)
altruist_sum = sum(fre[i] for i, s in enumerate(STRATEGIES) if tuple(s) in altruist_set)
other_sum    = sum(fre[i] for i, s in enumerate(STRATEGIES) if tuple(s) not in all_named)

# ===============================
# Error bars for the groups
#  (a) exact: read group_freq_sem_*.dat (written by main_final.py, where the
#      group sums are formed inside every ensemble)
#  (b) fallback: upper bound = sum of the SEMs of the member strategies
#      (triangle inequality; the true SEM is smaller because the
#      frequencies are correlated)
# ===============================
group_sets = [fair_set, unfair_set, spite_set, altruist_set, None]   # None -> other
group_idx = []
for gs in group_sets:
    if gs is None:
        group_idx.append([i for i, s in enumerate(STRATEGIES) if tuple(s) not in all_named])
    else:
        group_idx.append([i for i, s in enumerate(STRATEGIES) if tuple(s) in gs])

grp_sem_file = f"Data/group_freq_sem_{tag}.dat"
if os.path.exists(grp_sem_file):
    grp_sem_data = np.genfromtxt(grp_sem_file, skip_header=1)
    group_errs = grp_sem_data[-n_tail:, 1:].mean(axis=0)        # columns F U S A other
    print("\nGroup error bars: exact SEM from", grp_sem_file)
else:
    group_errs = np.array([fre_sem[idx].sum() for idx in group_idx])
    print("\nGroup error bars: UPPER BOUND (sum of strategy SEMs); "
          "rerun main_final.py for exact values")

print("Group frequencies (mean +/- SEM):")
for lab, m, e in zip(['F', 'U', 'S', 'A', 'other'],
                     [fair_sum, unfair_sum, spite_sum, altruist_sum, other_sum],
                     group_errs):
    print(f"  {lab}: {round_report(m, e)}")

# ===============================
# Plot 1: all 16 strategies (tail-averaged, with SEM error bars)
# ===============================
x = np.arange(len(fre))
fig, ax = plt.subplots(figsize=(3.0, 3.0))

ax.bar(x, fre, yerr=fre_sem, color=colors, width=0.75, edgecolor='black',
       capsize=1.5, error_kw=dict(lw=0.8), hatch="////")

ax.margins(x=0.01)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=90)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

plt.tight_layout()
plt.savefig(f"Clubbing/frequency_distribution_tail10_{tag}.png",
            dpi=300, bbox_inches='tight')
plt.show()

# ===============================
# Plot 2: only the four fair strategies (tail-averaged, with SEM)
# ===============================
fair_order = [(1,0,1,0), (1,0,1,1), (1,1,1,0), (1,1,1,1)]

fair_idx = [i for t in fair_order
            for i, s in enumerate(STRATEGIES) if tuple(s) == t]

fair_fre    = fre[fair_idx]
fair_fre_e  = fre_sem[fair_idx]
fair_labels = [''.join(map(str, t)) for t in fair_order]

x = np.arange(len(fair_fre))
fig, ax = plt.subplots(figsize=(1.5, 1.5))

ax.bar(x, fair_fre, yerr=fair_fre_e, color='#90EE90', width=0.7,
       edgecolor='black', capsize=2, error_kw=dict(lw=0.8), hatch="////")

ax.set_xticks(x)
ax.set_xticklabels(fair_labels, rotation=90)
ax.set_yticks([0.0, 0.1])
ax.set_ylim(0, 0.1)
ax.margins(x=0.05)

plt.tight_layout()
plt.savefig(f"Clubbing/frequency_distribution_fair_only_tail10_{tag}.png",
            dpi=300, transparent=True, bbox_inches='tight')
plt.show()

# ===============================
# Plot 3: classified (grouped) bar plot (tail-averaged)
# ===============================
group_labels = ['F', 'U', 'S', 'A', 'O']
group_freqs  = [fair_sum, unfair_sum, spite_sum, altruist_sum, other_sum]
group_colors = ['#90EE90', '#FFB6B6', '#fff9b6', '#b6fbff', 'lightgray']

fig2, ax2 = plt.subplots(figsize=(2.0, 2.0))

ax2.bar(
    np.arange(5),
    group_freqs,
    yerr=group_errs,
    color=group_colors,
    width=0.5,
    edgecolor='black',
    capsize=2,
    error_kw=dict(lw=0.8),
    hatch="////"
)
ax2.set_xticks(np.arange(5))
ax2.set_xticklabels(group_labels)
ax2.set_ylim(0, 1)
ax2.margins(x=0.05)

plt.tight_layout()
plt.savefig(f"Clubbing/classified_frequency_tail10_{tag}.png",
            dpi=300, bbox_inches='tight')
plt.show()

# ===============================
# Plot 4: fairness level vs generation (full time series, with band)
# fairness_stats columns: g hh_mean hh_s hh_sem
# ===============================
generations = fair_data[:, 0]
fair_level  = fair_data[:, 1]
fair_s      = fair_data[:, 2]
fair_sem    = fair_data[:, 3]

n_tail_f = max(1, int(round(tail_frac * len(fair_level))))
fair_tail_mean = fair_level[-n_tail_f:].mean()
fair_tail_sem  = fair_sem[-n_tail_f:].mean()
print("\nFairness level, last "
      f"{tail_frac*100:.0f}% of generations: {round_report(fair_tail_mean, fair_tail_sem)}")

band = fair_sem if band_type == "sem" else fair_s

fig, ax = plt.subplots(figsize=(3.0, 3.0))
ax.plot(generations, fair_level, color='darkgreen', linewidth=1.5, linestyle='-')
ax.fill_between(generations,
                np.clip(fair_level - band, 0, 1),
                np.clip(fair_level + band, 0, 1),
                color='darkgreen', alpha=0.25, linewidth=0)

ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylim(0, 1)

# Tick positions: 0, 1x10^5, 2x10^5
ax.set_xticks([0, 100000, 200000])

formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((5, 5))
ax.xaxis.set_major_formatter(formatter)

ax.margins(x=0.02)

# ===============================
# Last generation: mean +/- SEM
# ===============================
last_gen = int(fair_data[-1, 0])
print(f"\n=== Last generation (g = {last_gen}) ===")

print("Fairness level (HH fraction): "
      f"{round_report(fair_data[-1, 1], fair_data[-1, 3])}   "
      f"(s = {fair_data[-1, 2]:.4g})")

print("\nStrategy frequencies:")
for k, lab in enumerate(labels):
    m = freq_mean_data[-1, 1 + k]
    e = freq_sem_data[-1, 1 + k]
    print(f"  {lab}: {round_report(m, e)}")

plt.tight_layout()
plt.savefig(f"Fig/Fairness_l/fairness_level_{tag}.png",
            dpi=300, bbox_inches='tight')
plt.show()