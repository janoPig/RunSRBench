"""SRBench 2.0 (2025) Benchmark (Aldeia et al., GECCO 2025; arXiv:2505.03977).

Official protocol from cavalab/srbench@srbench_2025:
  - 24 curated PMLB datasets split evenly across two tracks:
      * 12 Black-Box tabular regression datasets (clustered for diversity in size/dim/difficulty)
      * 12 First-Principles empirical physics & astronomy datasets
  - Official 30 independent runs per dataset using SRBench's fixed `SEEDS[:30]`
    from `experiment/seeds.py` (720 tasks total).
  - Standard SRBench 75/25 train/test split (max 10,000 training rows).
  - Metrics: test R^2, R^2_zero, RMSE, NMSE, MAE, AST complexity, wall-clock training time,
    plus in-run Ridge, RandomForest, and HistGradientBoosting baselines on identical splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    load_extra_params,
    parse_time_limit,
    regression_metrics,
    save_records,
    shard_items,
)

# Exact official dataset roster from cavalab/srbench@srbench_2025/datasets/download_data.py
SRBENCH2025_BLACKBOX: list[str] = [
    "1028_SWD",
    "1089_USCrime",
    "1193_BNG_lowbwt",
    "1199_BNG_echoMonths",
    "192_vineyard",
    "210_cloud",
    "522_pm10",
    "557_analcatdata_apnea1",
    "579_fri_c0_250_5",
    "606_fri_c2_1000_10",
    "650_fri_c0_500_50",
    "678_visualizing_environmental",
]

SRBENCH2025_FIRST_PRINCIPLES: list[str] = [
    "first_principles_absorption",
    "first_principles_bode",
    "first_principles_hubble",
    "first_principles_ideal_gas",
    "first_principles_kepler",
    "first_principles_leavitt",
    "first_principles_newton",
    "first_principles_planck",
    "first_principles_rydberg",
    "first_principles_schechter",
    "first_principles_supernovae_zr",
    "first_principles_tully_fisher",
]

# Exact first 30 seeds from cavalab/srbench@srbench_2025/experiment/seeds.py
SRBENCH_SEEDS_30: list[int] = [
    23654, 15795, 860, 5390, 16850, 29910, 4426, 21962, 14423, 28020,
    29802, 21575, 11964, 11284, 22118, 6265, 11363, 27495, 16023, 8322,
    1685, 32052, 769, 26967, 30187, 32157, 23333, 2433, 5311, 5051,
]


def load_pmlb_regression(
    dataset: str,
    pmlb_dir: Path | None,
    fp_cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    for base in (fp_cache_dir, pmlb_dir):
        if base is None:
            continue
        for local in (base / "datasets" / dataset / f"{dataset}.tsv.gz", base / dataset / f"{dataset}.tsv.gz"):
            if local.exists() and local.stat().st_size > 512:
                df = pd.read_csv(local, sep="\t")
                X = df.drop(columns=["target"]).to_numpy(dtype=np.float64)
                y = df["target"].to_numpy(dtype=np.float64)
                return X, y

    try:
        from pmlb import fetch_data

        cache = str(fp_cache_dir or (pmlb_dir / "datasets" if pmlb_dir is not None else "")) or None
        df = fetch_data(dataset, return_X_y=False, local_cache_dir=cache)
    except Exception:
        url = f"https://github.com/EpistasisLab/pmlb/raw/master/datasets/{dataset}/{dataset}.tsv.gz"
        df = pd.read_csv(url, sep="\t", compression="gzip")
    X = df.drop(columns=["target"]).to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64)
    return X, y


def eval_srbench2025_task(
    track: str,
    dataset: str,
    seed: int,
    pmlb_dir: Path | None,
    fp_cache_dir: Path | None,
    time_sec: float,
    time_label: str,
    max_train: int,
    extra_params: dict,
    run_baselines: bool,
) -> list[dict]:
    from hroch2 import SymbolicRegressor

    X, y = load_pmlb_regression(dataset, pmlb_dir, fp_cache_dir=fp_cache_dir)
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=seed)
    if max_train > 0 and len(X_tr) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=max_train, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    var_y = float(np.var(y_te))

    t0 = time.perf_counter()
    err = ""
    sexpr = ""
    ast_len = 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = SymbolicRegressor(
                time_limit=time_sec,
                num_threads=1,
                random_state=seed,
                **extra_params,
            )
            reg.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            yp_te = np.asarray(reg.predict(X_te), dtype=np.float64).ravel()
            sexpr = str(reg.equation_)
            ast_len = int(reg.best_model_.ast_length)
    except Exception as exc:
        fit_s = time.perf_counter() - t0
        yp_te = np.full_like(y_te, float(np.mean(y_tr)))
        err = f"{type(exc).__name__}: {exc}"

    m = regression_metrics(y_te, yp_te)
    nmse = float(np.mean((y_te - np.where(np.isfinite(yp_te), yp_te, float(np.mean(y_tr)))) ** 2) / max(var_y, 1e-18))

    rows = [
        {
            "suite": "srbench2025",
            "track": track,
            "dataset": dataset,
            "algorithm": f"HROCH2_{time_label}",
            "seed": seed,
            "n_train": len(X_tr),
            "n_features": X.shape[1],
            "fit_time_s": fit_s,
            "nmse": nmse,
            "ast_length": ast_len,
            "equation": sexpr[:200],
            "error": err,
            **m,
        }
    ]

    if run_baselines:
        models = [
            ("Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 4, 17)))),
            ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)),
            ("HistGB", HistGradientBoostingRegressor(random_state=seed)),
        ]
        for bname, mdl in models:
            tb = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mdl.fit(X_tr, y_tr)
                    yp = mdl.predict(X_te)
                bm = regression_metrics(y_te, yp)
                bnmse = float(np.mean((y_te - yp) ** 2) / max(var_y, 1e-18))
                berr = ""
            except Exception as exc:
                bm = regression_metrics(y_te, np.full_like(y_te, float(np.mean(y_tr))))
                bnmse = 1.0
                berr = f"{type(exc).__name__}: {exc}"
            rows.append(
                {
                    "suite": "srbench2025",
                    "track": track,
                    "dataset": dataset,
                    "algorithm": bname,
                    "seed": seed,
                    "n_train": len(X_tr),
                    "n_features": X.shape[1],
                    "fit_time_s": time.perf_counter() - tb,
                    "nmse": bnmse,
                    "ast_length": 0,
                    "equation": "",
                    "error": berr,
                    **bm,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmlb-dir", type=Path, default=None)
    parser.add_argument("--fp-cache-dir", type=Path, default=None, help="Cache dir for First-Principles PMLB datasets")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--n-seeds", type=int, default=30, help="Number of official SRBench seeds (default: 30)")
    parser.add_argument("--max-train", type=int, default=10000)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prefetch-only", action="store_true", help="Prefetch all 24 SRBench 2025 datasets into cache and exit")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    datasets = (
        [("blackbox", d) for d in SRBENCH2025_BLACKBOX]
        + [("first_principles", d) for d in SRBENCH2025_FIRST_PRINCIPLES]
    )

    if args.prefetch_only:
        if args.fp_cache_dir is not None:
            args.fp_cache_dir.mkdir(parents=True, exist_ok=True)
        for _trk, ds in datasets:
            X, y = load_pmlb_regression(ds, args.pmlb_dir, fp_cache_dir=args.fp_cache_dir)
            print(f"[srbench2025] Prefetched {ds}: X={X.shape}, y={y.shape}")
        return 0

    if args.out is None:
        parser.error("--out is required unless --prefetch-only is specified")

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    seeds = SRBENCH_SEEDS_30[: max(1, min(args.n_seeds, len(SRBENCH_SEEDS_30)))]
    if args.smoke:
        datasets = [("blackbox", SRBENCH2025_BLACKBOX[0]), ("blackbox", SRBENCH2025_BLACKBOX[4]),
                    ("first_principles", SRBENCH2025_FIRST_PRINCIPLES[0]), ("first_principles", SRBENCH2025_FIRST_PRINCIPLES[6])]
        seeds = seeds[:1]

    work = shard_items([(trk, ds, s) for trk, ds in datasets for s in seeds], args.shard, args.num_shards)
    print(
        f"[srbench2025] Running {len(work)} tasks "
        f"(shard {args.shard}/{args.num_shards}, n_seeds={len(seeds)}, time={time_label}, n_jobs={args.n_jobs})"
    )

    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_srbench2025_task)(
            trk, ds, s, args.pmlb_dir, args.fp_cache_dir, time_sec, time_label, args.max_train, extra,
            run_baselines=(not args.no_baselines and s == seeds[0]),
        )
        for trk, ds, s in work
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
