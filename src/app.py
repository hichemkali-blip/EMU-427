import csv
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path


# ==========================================
# 0. PATHS & EXPERIMENT CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 10 Paired TSPLIB Benchmark Instances (n = 100, 150, 200)
INSTANCES = [
    ("kroAB100", "kroA100.tsp", "kroB100.tsp"),
    ("kroAC100", "kroA100.tsp", "kroC100.tsp"),
    ("kroAD100", "kroA100.tsp", "kroD100.tsp"),
    ("kroAE100", "kroA100.tsp", "kroE100.tsp"),
    ("kroBC100", "kroB100.tsp", "kroC100.tsp"),
    ("kroBD100", "kroB100.tsp", "kroD100.tsp"),
    ("kroCD100", "kroC100.tsp", "kroD100.tsp"),
    ("kroDE100", "kroD100.tsp", "kroE100.tsp"),
    ("kroAB150", "kroA150.tsp", "kroB150.tsp"),
    ("kroAB200", "kroA200.tsp", "kroB200.tsp"),
]

# 10 independent seeds required by the Final Report rubric
BENCHMARK_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
TUNING_SEEDS = [101, 102, 103, 104, 105]
CONVERGENCE_INSTANCES = {"kroCD100", "kroAB150", "kroAB200"}


# ==========================================
# 1. TSPLIB LOADER & OBJECTIVE EVALUATION
# ==========================================
def load_tsplib_euc2d(filepath):
    coords, reading = [], False
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("NODE_COORD_SECTION"):
                reading = True
            elif s.startswith("EOF"):
                break
            elif reading and s:
                parts = s.split()
                coords.append((float(parts[1]), float(parts[2])))

    n = len(coords)
    dist = [[0] * n for _ in range(n)]
    for i, (x1, y1) in enumerate(coords):
        for j in range(i + 1, n):
            x2, y2 = coords[j]
            d = int(math.hypot(x1 - x2, y1 - y2) + 0.5)
            dist[i][j] = dist[j][i] = d
    return dist


def evaluate_tour(tour, d1, d2):
    edges = list(zip(tour, tour[1:] + tour[:1]))
    return (sum(d1[u][v] for u, v in edges), sum(d2[u][v] for u, v in edges))


# ==========================================
# 2. PARETO DOMINANCE & HYPERVOLUME METRIC
# ==========================================
def dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def get_nondominated(sols):
    nd, seen = [], set()
    for tour, obj in sols:
        if obj not in seen and not any(dominates(o, obj) for _, o in sols):
            nd.append((tour, obj))
            seen.add(obj)
    return sorted(nd, key=lambda item: item[1][0])


def hypervolume_2d(front_objs, ref):
    r1, r2 = ref
    pts = sorted({p for p in front_objs if p[0] < r1 and p[1] < r2})
    return sum(
        ((pts[i + 1][0] if i + 1 < len(pts) else r1) - x) * (r2 - y)
        for i, (x, y) in enumerate(pts)
    )


# ==========================================
# 3. CONSTRUCTIVE BASELINE (WEIGHTED NN)
# ==========================================
def weighted_nn_baseline(d1, d2, num_weights=21):
    n = len(d1)
    candidates = []
    for k in range(num_weights):
        lam = k / max(1, num_weights - 1)
        unvisited = set(range(1, n))
        tour, curr = [0], 0
        while unvisited:
            nxt = min(unvisited, key=lambda j: lam * d1[curr][j] + (1.0 - lam) * d2[curr][j])
            tour.append(nxt)
            unvisited.remove(nxt)
            curr = nxt
        candidates.append((tour, evaluate_tour(tour, d1, d2)))
    return get_nondominated(candidates)


# ==========================================
# 4. MEMETIC NSGA-II OPERATORS (ALGORITHM 1)
# ==========================================
def fast_nondominated_sort(objs):
    n = len(objs)
    dom_cnt = [0] * n
    dom_set = [[] for _ in range(n)]
    ranks = [0] * n
    fronts = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            if dominates(objs[p], objs[q]):
                dom_set[p].append(q)
                dom_cnt[q] += 1
            elif dominates(objs[q], objs[p]):
                dom_set[q].append(p)
                dom_cnt[p] += 1
        if dom_cnt[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dom_set[p]:
                dom_cnt[q] -= 1
                if dom_cnt[q] == 0:
                    ranks[q] = i + 1
                    nxt.append(q)
        if not nxt:
            break
        fronts.append(nxt)
        i += 1
    return fronts, ranks


def crowding_distance(front, objs):
    k = len(front)
    if k <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    for m in (0, 1):
        sf = sorted(front, key=lambda idx: objs[idx][m])
        dist[sf[0]] = dist[sf[-1]] = float("inf")
        span = objs[sf[-1]][m] - objs[sf[0]][m]
        if span > 0:
            for i in range(1, k - 1):
                dist[sf[i]] += (objs[sf[i + 1]][m] - objs[sf[i - 1]][m]) / span
    return dist


def binary_tournament(pop_size, ranks, crowd, rng):
    a, b = rng.sample(range(pop_size), 2)
    if ranks[a] != ranks[b]:
        return a if ranks[a] < ranks[b] else b
    return a if crowd[a] >= crowd[b] else b


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    seg = p1[a : b + 1]
    used = set(seg)
    rem = [g for g in p2[b + 1 :] + p2[: b + 1] if g not in used]
    tail_len = n - (b + 1)
    return rem[tail_len:] + seg + rem[:tail_len]


def inversion_mutation(tour, rng):
    a, b = sorted(rng.sample(range(len(tour)), 2))
    return tour[:a] + tour[a : b + 1][::-1] + tour[b + 1 :]


def two_opt(tour, d1, d2, lam, max_passes=5):
    n = len(tour)
    w = [[lam * d1[i][j] + (1.0 - lam) * d2[i][j] for j in range(n)] for i in range(n)]
    best = tour[:]
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            u1, v1 = best[i - 1], best[i]
            for j in range(i + 1, n):
                if i == 0 and j == n - 1:
                    continue
                u2, v2 = best[j], best[(j + 1) % n]
                if w[u1][u2] + w[v1][v2] < w[u1][v1] + w[u2][v2] - 1e-9:
                    best[i : j + 1] = best[i : j + 1][::-1]
                    v1 = best[i]
                    improved = True
        if not improved:
            break
    return best


def run_memetic_nsga2(
    d1,
    d2,
    pop_size=60,
    generations=100,
    p_c=0.90,
    p_m=0.20,
    p_ls=0.25,
    seed=42,
    ref=None,
    track_convergence=False,
):
    rng = random.Random(seed)
    base = list(range(len(d1)))
    pop = [rng.sample(base, len(base)) for _ in range(pop_size)]
    objs = [evaluate_tour(ind, d1, d2) for ind in pop]

    history = []
    if track_convergence and ref is not None:
        init_nd = [o for _, o in get_nondominated(list(zip(pop, objs)))]
        history.append((0, hypervolume_2d(init_nd, ref)))

    for gen in range(1, generations + 1):
        fronts, ranks = fast_nondominated_sort(objs)
        crowd = {idx: d for f in fronts for idx, d in crowding_distance(f, objs).items()}

        offspring, off_objs = [], []
        while len(offspring) < pop_size:
            p1 = pop[binary_tournament(pop_size, ranks, crowd, rng)]
            p2 = pop[binary_tournament(pop_size, ranks, crowd, rng)]
            children = (
                (order_crossover(p1, p2, rng), order_crossover(p2, p1, rng))
                if rng.random() < p_c
                else (p1[:], p2[:])
            )
            for c in children:
                if len(offspring) >= pop_size:
                    break
                if rng.random() < p_m:
                    c = inversion_mutation(c, rng)
                if rng.random() < p_ls:
                    c = two_opt(c, d1, d2, rng.random())
                offspring.append(c)
                off_objs.append(evaluate_tour(c, d1, d2))

        comb_pop, comb_objs = pop + offspring, objs + off_objs
        fronts, _ = fast_nondominated_sort(comb_objs)
        pop, objs = [], []
        for f in fronts:
            if len(pop) + len(f) <= pop_size:
                pop.extend(comb_pop[i] for i in f)
                objs.extend(comb_objs[i] for i in f)
            else:
                cd = crowding_distance(f, comb_objs)
                chosen = sorted(f, key=lambda i: cd[i], reverse=True)[: pop_size - len(pop)]
                pop.extend(comb_pop[i] for i in chosen)
                objs.extend(comb_objs[i] for i in chosen)
                break

        if track_convergence and ref is not None:
            nd_objs = [o for _, o in get_nondominated(list(zip(pop, objs)))]
            history.append((gen, hypervolume_2d(nd_objs, ref)))

    final_front = get_nondominated(list(zip(pop, objs)))
    if track_convergence:
        return final_front, history
    return final_front


# ==========================================
# 5. CSV HELPERS & EXPERIMENT PIPELINES
# ==========================================
def save_front_csv(filepath, front):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["f1_objective1", "f2_objective2"])
        w.writerows(obj for _, obj in front)


def save_environment_info():
    info = [
        f"OS: {platform.system()} {platform.release()} ({platform.version()})",
        f"Machine / Architecture: {platform.machine()}",
        f"Processor: {platform.processor()}",
        f"Logical CPU Cores: {os.cpu_count()}",
        f"Python Version: {sys.version.split()[0]} ({platform.python_implementation()})",
    ]
    text = "\n".join(info)
    (RESULTS_DIR / "environment_info.txt").write_text(text + "\n", encoding="utf-8")
    print("=== Experimental Environment ===")
    print(text)
    print("=" * 32 + "\n")


def run_parameter_tuning():
    tuning_csv = RESULTS_DIR / "parameter_tuning.csv"
    if tuning_csv.exists():
        with open(tuning_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) >= 10:
            gains_by_cfg = {}
            cfg_params = {}
            for r in rows:
                name = r["config"]
                gains_by_cfg.setdefault(name, []).append(float(r["hv_gain_over_baseline_pct"]))
                cfg_params[name] = (
                    int(r["pop_size"]),
                    int(r["generations"]),
                    float(r["p_c"]),
                    float(r["p_m"]),
                    float(r["p_ls"]),
                )
            best_name = max(gains_by_cfg, key=lambda k: statistics.mean(gains_by_cfg[k]))
            p = cfg_params[best_name]
            print(f"=== PHASE 1: LOADED EXISTING TUNING ({best_name}: N={p[0]}, G={p[1]}, p_c={p[2]}, p_m={p[3]}, p_ls={p[4]}) ===\n")
            return p

    print("=== PHASE 1: PARAMETER TUNING (kroCD100 & kroAB150, 5 seeds) ===")
    tuning_instances = [
        ("kroCD100", "kroC100.tsp", "kroD100.tsp"),
        ("kroAB150", "kroA150.tsp", "kroB150.tsp"),
    ]
    configs = [
        ("C1_LowLS", 60, 100, 0.90, 0.20, 0.10),
        ("C2_Default", 60, 100, 0.90, 0.20, 0.25),
        ("C3_HighLS", 60, 100, 0.90, 0.20, 0.40),
        ("C4_HighMut", 60, 100, 0.80, 0.30, 0.25),
        ("C5_Pop100", 100, 100, 0.90, 0.20, 0.25),
    ]

    tuning_rows = []
    config_avg_gains = {cfg[0]: [] for cfg in configs}

    for inst_name, f1_name, f2_name in tuning_instances:
        d1 = load_tsplib_euc2d(DATA_DIR / f1_name)
        d2 = load_tsplib_euc2d(DATA_DIR / f2_name)
        base_front = weighted_nn_baseline(d1, d2)
        ref = (max(o[0] for _, o in base_front) * 1.1, max(o[1] for _, o in base_front) * 1.1)
        base_hv = hypervolume_2d([o for _, o in base_front], ref)

        for cfg_name, pop_sz, gens, pc, pm, pls in configs:
            hvs, times, sizes = [], [], []
            for s in TUNING_SEEDS:
                t0 = time.perf_counter()
                front = run_memetic_nsga2(
                    d1, d2, pop_size=pop_sz, generations=gens, p_c=pc, p_m=pm, p_ls=pls, seed=s
                )
                dt = time.perf_counter() - t0
                hvs.append(hypervolume_2d([o for _, o in front], ref))
                times.append(dt)
                sizes.append(len(front))

            mean_hv = statistics.mean(hvs)
            std_hv = statistics.stdev(hvs)
            mean_time = statistics.mean(times)
            gain_pct = ((mean_hv - base_hv) / base_hv) * 100.0
            config_avg_gains[cfg_name].append(gain_pct)

            row = {
                "instance": inst_name,
                "config": cfg_name,
                "pop_size": pop_sz,
                "generations": gens,
                "p_c": pc,
                "p_m": pm,
                "p_ls": pls,
                "mean_front_size": round(statistics.mean(sizes), 1),
                "mean_hv": f"{mean_hv:.4e}",
                "std_hv": f"{std_hv:.4e}",
                "mean_runtime_s": round(mean_time, 3),
                "hv_gain_over_baseline_pct": round(gain_pct, 2),
            }
            tuning_rows.append(row)
            print(
                f"{inst_name} | {cfg_name:10s} (N={pop_sz}, p_c={pc}, p_m={pm}, p_ls={pls}) "
                f"| Mean HV: {mean_hv:.4e} (+{gain_pct:.2f}%) | Time: {mean_time:.2f}s"
            )

    with open(tuning_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tuning_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tuning_rows)

    best_cfg = max(configs, key=lambda c: statistics.mean(config_avg_gains[c[0]]))
    print(f"\nSelected Tuned Configuration: {best_cfg[0]} -> N={best_cfg[1]}, G={best_cfg[2]}, p_c={best_cfg[3]}, p_m={best_cfg[4]}, p_ls={best_cfg[5]}\n")
    return best_cfg[1], best_cfg[2], best_cfg[3], best_cfg[4], best_cfg[5]


def run_full_benchmark(pop_size, generations, p_c, p_m, p_ls):
    print("=== PHASE 2: FULL BENCHMARK (10 INSTANCES x 10 SEEDS) ===")
    summary_csv = RESULTS_DIR / "summary_10_instances.csv"
    raw_csv = RESULTS_DIR / "raw_runs_all_100.csv"

    summary_rows = []
    raw_rows = []
    completed = set()

    if summary_csv.exists() and raw_csv.exists():
        with open(summary_csv, "r", encoding="utf-8") as f:
            summary_rows = list(csv.DictReader(f))
        completed = {r["instance"] for r in summary_rows}
        with open(raw_csv, "r", encoding="utf-8") as f:
            raw_rows = [r for r in csv.DictReader(f) if r["instance"] in completed]
        if completed:
            print(f"Resuming benchmark — skipping {len(completed)} completed instances: {', '.join(r['instance'] for r in summary_rows)}\n")

    for inst_name, f1_name, f2_name in INSTANCES:
        if inst_name in completed:
            continue

        d1 = load_tsplib_euc2d(DATA_DIR / f1_name)
        d2 = load_tsplib_euc2d(DATA_DIR / f2_name)
        n_cities = len(d1)

        t0 = time.perf_counter()
        base_front = weighted_nn_baseline(d1, d2)
        base_time = time.perf_counter() - t0
        save_front_csv(RESULTS_DIR / f"baseline_{inst_name}_front.csv", base_front)

        ref = (max(o[0] for _, o in base_front) * 1.1, max(o[1] for _, o in base_front) * 1.1)
        base_hv = hypervolume_2d([o for _, o in base_front], ref)

        hvs, times, front_sizes = [], [], []
        best_front, best_hv = None, -1.0
        track_conv = inst_name in CONVERGENCE_INSTANCES

        for idx, s in enumerate(BENCHMARK_SEEDS):
            do_conv = track_conv and (idx == 0)
            t0 = time.perf_counter()
            if do_conv:
                front, conv_hist = run_memetic_nsga2(
                    d1, d2, pop_size=pop_size, generations=generations,
                    p_c=p_c, p_m=p_m, p_ls=p_ls, seed=s, ref=ref, track_convergence=True
                )
                with open(RESULTS_DIR / f"convergence_{inst_name}.csv", "w", newline="", encoding="utf-8") as cf:
                    cw = csv.writer(cf)
                    cw.writerow(["generation", "hypervolume"])
                    cw.writerows(conv_hist)
            else:
                front = run_memetic_nsga2(
                    d1, d2, pop_size=pop_size, generations=generations,
                    p_c=p_c, p_m=p_m, p_ls=p_ls, seed=s
                )
            dt = time.perf_counter() - t0
            hv = hypervolume_2d([o for _, o in front], ref)
            gain_pct = ((hv - base_hv) / base_hv) * 100.0

            if hv > best_hv:
                best_hv = hv
                best_front = front

            hvs.append(hv)
            times.append(dt)
            front_sizes.append(len(front))

            raw_rows.append({
                "instance": inst_name,
                "n_cities": n_cities,
                "seed": s,
                "nd_front_size": len(front),
                "hypervolume": f"{hv:.6e}",
                "baseline_hv": f"{base_hv:.6e}",
                "hv_gain_pct": round(gain_pct, 2),
                "runtime_sec": round(dt, 4),
            })

        save_front_csv(RESULTS_DIR / f"nsga2_{inst_name}_best_front.csv", best_front)

        mean_hv = statistics.mean(hvs)
        std_hv = statistics.stdev(hvs)
        mean_time = statistics.mean(times)
        best_gain = ((best_hv - base_hv) / base_hv) * 100.0
        mean_gain = ((mean_hv - base_hv) / base_hv) * 100.0

        summary_rows.append({
            "instance": inst_name,
            "n_cities": n_cities,
            "wnn_front_size": len(base_front),
            "wnn_hv": f"{base_hv:.4e}",
            "wnn_time_s": round(base_time, 4),
            "nsga2_mean_front_size": f"{min(front_sizes)}-{max(front_sizes)}",
            "nsga2_best_hv": f"{best_hv:.4e}",
            "nsga2_mean_hv": f"{mean_hv:.4e}",
            "nsga2_std_hv": f"{std_hv:.4e}",
            "nsga2_mean_time_s": round(mean_time, 3),
            "best_hv_gain_pct": round(best_gain, 2),
            "mean_hv_gain_pct": round(mean_gain, 2),
        })

        with open(raw_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        print(
            f"{inst_name:8s} (n={n_cities:3d}) | WNN HV: {base_hv:.4e} | "
            f"NSGA-II Mean HV: {mean_hv:.4e} (+{mean_gain:.2f}%) | Mean Time: {mean_time:.2f}s"
        )


if __name__ == "__main__":
    missing = [
        fname
        for _, f1, f2 in INSTANCES
        for fname in (f1, f2)
        if not (DATA_DIR / fname).exists()
    ]
    if missing:
        print("ERROR: Missing dataset files in data/ folder:", sorted(set(missing)))
        sys.exit(1)

    save_environment_info()
    tuned_pop, tuned_gen, tuned_pc, tuned_pm, tuned_pls = run_parameter_tuning()
    run_full_benchmark(tuned_pop, tuned_gen, tuned_pc, tuned_pm, tuned_pls)
    print("\nAll experiments finished! Check the results/ folder for all CSV files.")