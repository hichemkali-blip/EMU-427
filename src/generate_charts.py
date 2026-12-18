import csv
import math
import os
import statistics
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("ERROR: matplotlib is not installed.")
    print("Install it in PyCharm Terminal by running:  pip install matplotlib")
    sys.exit(1)


# ==========================================
# 0. PATHS & GLOBAL PLOT STYLING
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#4A5568"


# ==========================================
# 1. CSV LOADERS
# ==========================================
def read_csv_dicts(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_front(filepath):
    pts = []
    with open(filepath, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pts.append((float(row["f1_objective1"]), float(row["f2_objective2"])))
    return sorted(pts, key=lambda p: p[0])


def read_convergence(filepath):
    gens, hvs = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gens.append(int(row["generation"]))
            hvs.append(float(row["hypervolume"]))
    return gens, hvs


# ==========================================
# 2. PARETO FRONT TRADE-OFF PLOTS
# ==========================================
def plot_pareto_fronts(summary_rows):
    summary_map = {r["instance"]: r for r in summary_rows}
    instances = [r["instance"] for r in summary_rows]

    # 2A. Individual high-res Pareto front plot for every instance
    for inst in instances:
        base_file = RESULTS_DIR / f"baseline_{inst}_front.csv"
        nsga_file = RESULTS_DIR / f"nsga2_{inst}_best_front.csv"
        if not (base_file.exists() and nsga_file.exists()):
            continue

        base_pts = read_front(base_file)
        nsga_pts = read_front(nsga_file)
        info = summary_map[inst]

        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.plot(
            [p[0] for p in nsga_pts],
            [p[1] for p in nsga_pts],
            color=NAVY,
            linewidth=1.1,
            alpha=0.55,
            zorder=2,
        )
        ax.scatter(
            [p[0] for p in nsga_pts],
            [p[1] for p in nsga_pts],
            color=NAVY,
            s=34,
            label=f"Memetic NSGA-II + 2-Opt ({len(nsga_pts)} pts)",
            zorder=3,
        )
        ax.scatter(
            [p[0] for p in base_pts],
            [p[1] for p in base_pts],
            color=CORAL,
            marker="D",
            s=36,
            label=f"Weighted NN Baseline ({len(base_pts)} pts)",
            zorder=4,
        )

        ax.set_title(
            f"Pareto Front Comparison: {inst} (n = {info['n_cities']}, +{info['best_hv_gain_pct']}% Best HV)"
        )
        ax.set_xlabel("Objective 1 — Total Tour Distance (f1)")
        ax.set_ylabel("Objective 2 — Total Tour Cost (f2)")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        out_path = CHARTS_DIR / f"pareto_{inst}.png"
        fig.savefig(out_path)
        plt.close(fig)

    # 2B. 2x2 Summary Grid of Representative Instances (for main report body)
    rep_instances = [i for i in ["kroAD100", "kroCD100", "kroAB150", "kroAB200"] if i in summary_map]
    if len(rep_instances) >= 2:
        rows_n = math.ceil(len(rep_instances) / 2)
        fig, axes = plt.subplots(rows_n, 2, figsize=(12, 4.5 * rows_n))
        axes = axes.flatten()

        for idx, inst in enumerate(rep_instances):
            ax = axes[idx]
            base_pts = read_front(RESULTS_DIR / f"baseline_{inst}_front.csv")
            nsga_pts = read_front(RESULTS_DIR / f"nsga2_{inst}_best_front.csv")
            info = summary_map[inst]

            ax.plot([p[0] for p in nsga_pts], [p[1] for p in nsga_pts], color=NAVY, lw=1.0, alpha=0.5)
            ax.scatter(
                [p[0] for p in nsga_pts],
                [p[1] for p in nsga_pts],
                color=NAVY,
                s=26,
                label=f"Memetic NSGA-II ({len(nsga_pts)})",
            )
            ax.scatter(
                [p[0] for p in base_pts],
                [p[1] for p in base_pts],
                color=CORAL,
                marker="D",
                s=28,
                label=f"Weighted NN ({len(base_pts)})",
            )
            ax.set_title(f"{inst} (n={info['n_cities']}) | +{info['best_hv_gain_pct']}% HV")
            ax.set_xlabel("Objective 1 (f1)")
            ax.set_ylabel("Objective 2 (f2)")
            ax.legend(loc="upper right", frameon=True, facecolor="white")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for j in range(len(rep_instances), len(axes)):
            axes[j].axis("off")

        fig.suptitle("Representative Pareto Front Trade-Offs Across Problem Sizes", fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "pareto_grid_representative.png")
        plt.close(fig)


# ==========================================
# 3. CONVERGENCE CURVES (HV VS. GENERATION)
# ==========================================
def plot_convergence(summary_rows):
    summary_map = {r["instance"]: r for r in summary_rows}
    conv_targets = [
        ("kroCD100", "n = 100 (Small)", NAVY),
        ("kroAB150", "n = 150 (Medium)", TEAL),
        ("kroAB200", "n = 200 (Large)", CORAL),
    ]
    available = [(inst, lbl, col) for inst, lbl, col in conv_targets if (RESULTS_DIR / f"convergence_{inst}.csv").exists()]
    if not available:
        return

    # 3A. Side-by-side raw Hypervolume convergence panels
    fig, axes = plt.subplots(1, len(available), figsize=(5.2 * len(available), 4.2))
    if len(available) == 1:
        axes = [axes]

    for ax, (inst, lbl, col) in zip(axes, available):
        gens, hvs = read_convergence(RESULTS_DIR / f"convergence_{inst}.csv")
        ax.plot(gens, hvs, color=col, linewidth=2.2, label="Memetic NSGA-II + 2-Opt")

        if inst in summary_map:
            base_hv = float(summary_map[inst]["wnn_hv"])
            ax.axhline(
                base_hv,
                color=SLATE,
                linestyle="--",
                linewidth=1.4,
                label=f"WNN Baseline ({base_hv:.2e})",
            )

        ax.set_title(f"Convergence: {inst} ({lbl})")
        ax.set_xlabel("Generation (g)")
        ax.set_ylabel("2D Hypervolume (HV)")
        ax.legend(loc="lower right", frameon=True, facecolor="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "convergence_curves.png")
    plt.close(fig)

    # 3B. Normalized convergence (% relative to WNN Baseline HV)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for inst, lbl, col in available:
        if inst not in summary_map:
            continue
        gens, hvs = read_convergence(RESULTS_DIR / f"convergence_{inst}.csv")
        base_hv = float(summary_map[inst]["wnn_hv"])
        rel_hv = [(hv / base_hv) * 100.0 for hv in hvs]
        ax.plot(gens, rel_hv, color=col, linewidth=2.2, label=f"{inst} ({lbl})")

    ax.axhline(100.0, color=SLATE, linestyle="--", linewidth=1.4, label="Weighted NN Baseline (100%)")
    ax.set_title("Normalized Hypervolume Convergence Across Problem Scales")
    ax.set_xlabel("Generation (g)")
    ax.set_ylabel("Hypervolume Relative to WNN Baseline (%)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(CHARTS_DIR / "convergence_normalized.png")
    plt.close(fig)


# ==========================================
# 4. RUNTIME SCALING & HV GAIN CHARTS
# ==========================================
def plot_scaling_and_gains(summary_rows):
    instances = [r["instance"] for r in summary_rows]
    n_vals = [int(r["n_cities"]) for r in summary_rows]
    mean_times = [float(r["nsga2_mean_time_s"]) for r in summary_rows]
    mean_gains = [float(r["mean_hv_gain_pct"]) for r in summary_rows]
    best_gains = [float(r["best_hv_gain_pct"]) for r in summary_rows]

    size_colors = {100: NAVY, 150: TEAL, 200: CORAL}
    bar_colors = [size_colors.get(n, SLATE) for n in n_vals]

    # 4A. Runtime across instances + Quadratic 2-Opt neighborhood scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    bars = ax1.bar(instances, mean_times, color=bar_colors, edgecolor="white", linewidth=0.7)
    ax1.set_title("Mean Runtime per Run Across All 10 Instances")
    ax1.set_xlabel("Benchmark Instance")
    ax1.set_ylabel("Mean Runtime (seconds)")
    ax1.tick_params(axis="x", rotation=35)
    for bar, t in zip(bars, mean_times):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{t:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Group by problem size n vs 2-Opt neighborhood size n(n-3)/2
    unique_n = sorted(set(n_vals))
    avg_time_by_n = [
        statistics.mean(t for n, t in zip(n_vals, mean_times) if n == sz)
        for sz in unique_n
    ]
    nbr_sizes = [sz * (sz - 3) / 2.0 for sz in unique_n]

    ax2.plot(unique_n, avg_time_by_n, marker="o", markersize=8, linewidth=2.3, color=CORAL, label="Observed Mean Runtime (s)")
    for sz, t in zip(unique_n, avg_time_by_n):
        ax2.annotate(f"{t:.2f}s", (sz, t), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color=CORAL)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(unique_n, nbr_sizes, marker="s", markersize=7, linestyle="--", linewidth=1.8, color=NAVY, label="2-Opt Neighborhood Size n(n-3)/2")
    ax2_twin.set_ylabel("2-Opt Candidate Moves per Pass", color=NAVY)
    ax2_twin.grid(False)

    ax2.set_title("Quadratic Runtime Scaling vs. Problem Dimension (n)")
    ax2.set_xlabel("Number of Cities (n)")
    ax2.set_ylabel("Mean Runtime (seconds)", color=CORAL)
    ax2.set_xticks(unique_n)
    ax2.set_ylim(0, max(avg_time_by_n) * 1.22)
    ax2_twin.set_ylim(0, max(nbr_sizes) * 1.25)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "runtime_scaling.png")
    plt.close(fig)

    # 4B. Hypervolume Improvement (%) over Weighted NN Baseline
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = list(range(len(instances)))
    width = 0.38

    b1 = ax.bar([i - width / 2 for i in x], mean_gains, width=width, color=NAVY, label="Mean HV Gain (10 Seeds)")
    b2 = ax.bar([i + width / 2 for i in x], best_gains, width=width, color=TEAL, label="Best HV Gain (10 Seeds)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    ax.set_title("Hypervolume Improvement Over Weighted Nearest Neighbor Baseline (%)")
    ax.set_xlabel("Benchmark Instance")
    ax.set_ylabel("Hypervolume Improvement (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(instances, rotation=30)
    ax.set_ylim(0, max(best_gains) * 1.18)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(CHARTS_DIR / "hv_gain_comparison.png")
    plt.close(fig)


# ==========================================
# 5. PARAMETER TUNING COMPARISON CHART
# ==========================================
def plot_parameter_tuning():
    tuning_file = RESULTS_DIR / "parameter_tuning.csv"
    if not tuning_file.exists():
        return

    rows = read_csv_dicts(tuning_file)
    if not rows:
        return

    configs = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])

    instances = sorted({r["instance"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = list(range(len(configs)))
    width = 0.36
    palette = [NAVY, TEAL, CORAL]

    for idx, inst in enumerate(instances):
        inst_map = {r["config"]: r for r in rows if r["instance"] == inst}
        gains = [float(inst_map[c]["hv_gain_over_baseline_pct"]) for c in configs]
        times = [float(inst_map[c]["mean_runtime_s"]) for c in configs]
        offset = (idx - (len(instances) - 1) / 2.0) * width
        col = palette[idx % len(palette)]

        ax1.bar([i + offset for i in x], gains, width=width, color=col, label=inst)
        ax2.bar([i + offset for i in x], times, width=width, color=col, label=inst)

    ax1.set_title("Parameter Tuning: Mean HV Gain Over Baseline (%)")
    ax1.set_ylabel("HV Improvement (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, rotation=20)
    ax1.legend(frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_title("Parameter Tuning: Mean Runtime per Run (s)")
    ax2.set_ylabel("Mean Runtime (seconds)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, rotation=20)
    ax2.legend(frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "parameter_tuning.png")
    plt.close(fig)


# ==========================================
# 6. MAIN ENTRY POINT
# ==========================================
if __name__ == "__main__":
    summary_file = RESULTS_DIR / "summary_10_instances.csv"
    if not summary_file.exists():
        print(f"ERROR: Could not find {summary_file}. Run src/app.py first.")
        sys.exit(1)

    summary_rows = read_csv_dicts(summary_file)
    plot_pareto_fronts(summary_rows)
    plot_convergence(summary_rows)
    plot_scaling_and_gains(summary_rows)
    plot_parameter_tuning()

    generated = sorted(p.name for p in CHARTS_DIR.glob("*.png"))
    print(f"Successfully generated {len(generated)} charts in {CHARTS_DIR}:")
    for name in generated:
        print(f"  - {name}")