"""Nonlinear Dependence Screening Benchmark (hroch2 psi_W & xicor vs Pearson, Spearman, Mutual Info)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import save_records


def generate_pattern(name: str, n: int, noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(-1.0, 1.0, size=n)
    eps = rng.normal(0.0, noise, size=n) if noise > 0.0 else np.zeros(n)

    if name == "linear":
        y = x + eps
    elif name == "quadratic":
        y = 4.0 * x**2 - 1.0 + eps
    elif name == "cubic":
        y = 4.0 * x**3 - 3.0 * x + eps
    elif name == "sine_highfreq":
        y = np.sin(4.0 * np.pi * x) + eps
    elif name == "circle":
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        x = np.cos(theta) + (rng.normal(0.0, noise * 0.5, size=n) if noise > 0.0 else 0.0)
        y = np.sin(theta) + eps
    elif name == "cross":
        sign = rng.choice([-1.0, 1.0], size=n)
        y = sign * x + eps
    elif name == "checkerboard":
        gx = rng.integers(0, 4, size=n)
        gy = rng.integers(0, 2, size=n) * 2 + (gx % 2)
        x = gx + rng.uniform(0.0, 0.85, size=n) + eps * 0.3
        y = gy + rng.uniform(0.0, 0.85, size=n) + eps * 0.3
    elif name == "pure_noise":
        y = rng.normal(0.0, 1.0, size=n)
    else:
        raise ValueError(f"Unknown pattern {name}")
    return x, y


def run_pattern_benchmark(n: int, noises: list[float], seeds: list[int]) -> list[dict]:
    from hroch2 import nonlinear_dependence, xicor

    patterns = ["linear", "quadratic", "cubic", "sine_highfreq", "circle", "cross", "checkerboard", "pure_noise"]
    records: list[dict] = []
    for pat in patterns:
        for noise in noises:
            for seed in seeds:
                rng = np.random.default_rng(1000 + seed * 31 + int(noise * 100))
                x, y = generate_pattern(pat, n, noise, rng)

                scores = {
                    "hroch2_psi": float(nonlinear_dependence(x, y)),
                    "hroch2_xicor": float(xicor(x, y)),
                    "abs_pearson": float(abs(pearsonr(x, y).statistic)),
                    "abs_spearman": float(abs(spearmanr(x, y).statistic)),
                    "mutual_info": float(mutual_info_regression(x.reshape(-1, 1), y, random_state=seed)[0]),
                }
                for method, val in scores.items():
                    records.append(
                        {
                            "suite": "dependence",
                            "part": "patterns",
                            "pattern": pat,
                            "noise": noise,
                            "seed": seed,
                            "n_samples": n,
                            "method": method,
                            "score": val,
                        }
                    )
    return records


def run_highdim_screening_benchmark(n: int, p: int, seeds: list[int]) -> list[dict]:
    from hroch2 import dependence_screen

    records: list[dict] = []
    for seed in seeds:
        rng = np.random.default_rng(5000 + seed)
        X = rng.uniform(-1.0, 1.0, size=(n, p))
        # 10 planted signals: 2 linear + 8 strongly nonlinear/non-monotonic.
        y = (
            1.2 * X[:, 0]
            - 1.0 * X[:, 1]
            + 2.5 * (X[:, 2] ** 2 - 0.33)
            + 2.0 * np.sin(3.0 * np.pi * X[:, 3])
            + 2.0 * np.cos(2.5 * np.pi * X[:, 4])
            + 2.2 * np.abs(X[:, 5])
            + 2.0 * (X[:, 6] ** 4 - 0.2)
            + 1.8 * np.sin(2.0 * np.pi * X[:, 7] ** 2)
            + 2.0 * (X[:, 8] * X[:, 9])
            + rng.normal(0.0, 0.25, size=n)
        )
        truth = np.zeros(p, dtype=int)
        truth[:10] = 1

        # 1) hroch2.dependence_screen (single C++ pass returning psi, histogram, correlation)
        t0 = time.perf_counter()
        screen_dict = dependence_screen(X, y)
        dt_psi = (time.perf_counter() - t0) * 1000.0
        psi_scores = np.asarray(screen_dict["psi"], dtype=float)
        hist_scores = np.asarray(screen_dict["histogram"], dtype=float)

        # 2) Spearman
        t0 = time.perf_counter()
        sp_scores = np.array([abs(spearmanr(X[:, j], y).statistic) for j in range(p)], dtype=float)
        dt_sp = (time.perf_counter() - t0) * 1000.0

        # 3) sklearn mutual_info_regression
        t0 = time.perf_counter()
        mi_scores = mutual_info_regression(X, y, random_state=seed)
        dt_mi = (time.perf_counter() - t0) * 1000.0

        for method, sc, ms in (
            ("hroch2_screen_hist", hist_scores, dt_psi),
            ("hroch2_screen_psi", psi_scores, dt_psi),
            ("abs_spearman", sp_scores, dt_sp),
            ("mutual_info_regression", mi_scores, dt_mi),
        ):
            sc_clean = np.nan_to_num(sc, nan=0.0)
            auroc = float(roc_auc_score(truth, sc_clean))
            top10 = np.argsort(sc_clean)[::-1][:10]
            recall10 = float(np.sum(truth[top10]) / 10.0)
            records.append(
                {
                    "suite": "dependence",
                    "part": "screening",
                    "pattern": f"screen_n{n}_p{p}",
                    "noise": 0.25,
                    "seed": seed,
                    "n_samples": n,
                    "n_features": p,
                    "method": method,
                    "auroc": auroc,
                    "recall_at_10": recall10,
                    "runtime_ms": ms,
                }
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    n_pat = 300 if args.smoke else 800
    noises = [0.0, 0.25] if args.smoke else [0.0, 0.1, 0.25, 0.5, 1.0]
    seeds = [0] if args.smoke else [0, 1, 2, 3, 4]
    p_screen = 100 if args.smoke else 500

    records = run_pattern_benchmark(n_pat, noises, seeds)
    records.extend(run_highdim_screening_benchmark(1000, p_screen, seeds))
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
