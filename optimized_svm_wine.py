#!/usr/bin/env python3
"""
Optimized SVM on Wine Quality (multi-class) — with progress + resume + reset

Outputs in ./outputs:
- results_table.csv              (grows per-sample; checkpoint)
- convergence_S{n}.csv           (per-sample best-so-far accuracy)
- convergence_best_sample.png    (final figure)

Tips:
- Set N_ITER=20 for a quick test, then 100 for final.
- Set RESET=True to start fresh from S1 (clears old outputs).
"""

import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --------- Config ---------
DATA_PATH = Path("data/wine_quality.csv")
OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)
RESULTS_CSV = OUT_DIR / "results_table.csv"

N_SAMPLES = 10         # S1..S10
TEST_SIZE = 0.30       # 70/30 split
N_ITER = 100           # <-- change to 20 for quick test

RESET = False          # <-- set True to START FROM S1 and wipe old outputs

# --------- Utils ---------
def loguniform(rng, low, high) -> float:
    return float(10 ** rng.uniform(np.log10(low), np.log10(high)))

def sample_params_svc(rng) -> Dict[str, Any]:
    return {
        "kernel": rng.choice(["rbf", "poly", "sigmoid", "linear"]),
        "C": loguniform(rng, 1e-2, 1e3),
        "gamma": loguniform(rng, 1e-4, 1e1),
        "degree": int(rng.integers(2, 6)),
        "coef0": float(rng.uniform(0.0, 1.0)),
    }

def build_model(p: Dict[str, Any]) -> Pipeline:
    clf = SVC(kernel=p["kernel"], C=p["C"], gamma=p["gamma"],
              degree=p["degree"], coef0=p["coef0"],
              tol=1e-3, cache_size=1000, shrinking=True)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

def run_one_sample(sample_id: int, seed: int, X: pd.DataFrame, y: pd.Series,
                   n_iter: int = N_ITER, test_size: float = TEST_SIZE):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(sss.split(X, y))
    X_tr, X_te = X.iloc[train_idx].values, X.iloc[test_idx].values
    y_tr, y_te = y.iloc[train_idx].values, y.iloc[test_idx].values

    rng = np.random.default_rng(seed + 12345)
    best_acc, best_params = -1.0, None
    convergence: List[float] = []

    start = time.time()
    for it in range(1, n_iter + 1):
        if it == 1 or it % 10 == 0:
            print(f"   S{sample_id}: iteration {it}/{n_iter}")
        p = sample_params_svc(rng)
        model = build_model(p)
        model.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        if acc > best_acc:
            best_acc, best_params = acc, p
        convergence.append(best_acc)
    secs = time.time() - start
    return best_acc, best_params, convergence, secs

def load_existing_results() -> pd.DataFrame:
    if RESULTS_CSV.exists():
        return pd.read_csv(RESULTS_CSV)
    cols = ["Sample", "Best Accuracy (%)", "kernel", "C", "gamma", "degree", "coef0"]
    return pd.DataFrame(columns=cols)

def append_result(sample_id: int, acc_pct: float, params: Dict[str, Any]):
    row = {"Sample": f"S{sample_id}", "Best Accuracy (%)": round(acc_pct, 4), **params}
    df = load_existing_results()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)

def plot_best_convergence(convergence_map: Dict[int, List[float]]):
    tbl = load_existing_results()
    if tbl.empty:
        print("No results to plot yet.")
        return
    idx = tbl["Best Accuracy (%)"].astype(float).idxmax()
    best_sample = int(str(tbl.iloc[idx]["Sample"]).replace("S", ""))

    if best_sample in convergence_map:
        conv = convergence_map[best_sample]
    else:
        path = OUT_DIR / f"convergence_S{best_sample}.csv"
        conv = pd.read_csv(path)["best_accuracy"].tolist()

    xs = range(1, len(conv) + 1)
    plt.figure()
    plt.plot(list(xs), [c * 100.0 for c in conv])
    plt.xlabel("Iteration"); plt.ylabel("Accuracy (%) — best so far)")
    plt.title(f"Fitness (bestAccuracy) — Sample S{best_sample}")
    plt.grid(True, linestyle="--", alpha=0.5); plt.tight_layout()
    fig_path = OUT_DIR / "convergence_best_sample.png"
    plt.savefig(fig_path, dpi=200)
    print("Saved:", fig_path)

# --------- Main ---------
def main():
    # reset if requested
    if RESET:
        for p in OUT_DIR.glob("convergence_S*.csv"):
            p.unlink(missing_ok=True)
        RESULTS_CSV.unlink(missing_ok=True)
        print("RESET enabled: cleared previous outputs. Starting from S1.")

    # load data
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if "Quality" not in df.columns:
        raise ValueError("Expected 'Quality' column in the dataset.")
    X = df.drop(columns=["Quality"]).astype("float32")
    y = df["Quality"].astype("category")

    # resume logic
    done = set()
    existing = load_existing_results()
    if not existing.empty:
        done = {int(str(s).replace("S", "")) for s in existing["Sample"]}
        if done:
            print(f"Resuming. Completed samples: {sorted(done)}")

    all_convergences: Dict[int, List[float]] = {}

    # main loop
    for i, seed in enumerate(range(N_SAMPLES), start=1):
        if i in done:
            print(f"Skipping S{i} (already saved).")
            continue

        print(f"\nRunning sample S{i} ...")
        acc, params, conv, secs = run_one_sample(i, seed, X, y, n_iter=N_ITER)
        acc_pct = acc * 100.0
        print(f"Finished S{i}: {acc_pct:.2f}% | {params} | {secs:.1f}s")

        # checkpoint now
        append_result(i, acc_pct, params)
        pd.DataFrame({"iteration": range(1, len(conv) + 1),
                      "best_accuracy": conv}).to_csv(OUT_DIR / f"convergence_S{i}.csv", index=False)
        all_convergences[i] = conv

    # final table
    tbl = load_existing_results()
    print("\n=== Current Results Table ===")
    print(tbl.to_string(index=False))

    # final figure
    plot_best_convergence(all_convergences)

if __name__ == "__main__":
    main()

