# EMU427 Term Project: Memetic NSGA-II + 2-Opt for the Bi-Objective TSP

Hacettepe University — Department of Industrial Engineering (Fall 2026)  
**Group Members:** Hichem Kali, Elif Su Keşliktepe, Nazlıcan Özçelik

## Repository Structure
- `data/` — Standard TSPLIB Euclidean (`EUC_2D`) files (`kroA100`–`kroE100`, `kroA150`, `kroB150`, `kroA200`, `kroB200`) forming 10 paired bi-objective benchmark instances.
- `src/app.py` — Weighted Nearest Neighbor baseline, Memetic NSGA-II (OX1 crossover, inversion mutation, scalarized 2-Opt local search), automated parameter tuning, and 10-instance × 10-seed benchmark runner.
- `src/generate_charts.py` — Generates all 300-DPI PNG figures from `results/` CSVs into `results/charts/`.
- `results/` — `environment_info.txt`, `parameter_tuning.csv`, `summary_10_instances.csv`, `raw_runs_all_100.csv`, `convergence_*.csv`, `*_front.csv`, and `charts/*.png`.

## Setup & Reproduction
Tested on Python 3.12 (core solver uses only the Python standard library; `matplotlib` is needed only for plotting):

```bash
pip install matplotlib
python src/app.py
python src/generate_charts.py
```

Note: `src/app.py` automatically skips completed runs if CSV files already exist in `results/`. Move or delete existing CSVs in `results/` to re-run from scratch.

## Final Tuned Configuration (`C5_Pop100`)
- Population size $N = 100$, Generations $G_{\max} = 100$
- Crossover $p_c = 0.90$, Mutation $p_m = 0.20$, 2-Opt local search $p_{\text{ls}} = 0.25$
- Seeds: `101`–`110` (10 independent runs per instance)
