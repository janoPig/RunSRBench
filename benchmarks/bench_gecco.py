"""GECCO 2022/2023 SRBench Competition Benchmark (Synthetic Track + 5-Property Stress Diagnostics).

Downloads the official SRBench Competition 2023 Zenodo archive (zenodo.org/records/8283005)
when available and evaluates HROCH2 vs Ridge/RF/HistGB, plus a dedicated 5-axis GECCO synthetic
diagnostic suite (Rediscovery, Feature Selection, Extrapolation, Local Optima, Noise Robustness).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings
import zipfile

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
    safe_download,
    save_records,
    shard_items,
)

GECCO_ZENODO_URL = "https://zenodo.org/records/8283005/files/srbench-competition-2023.zip?download=1"


def discover_gecco_zenodo_cases(gecco_cache: Path) -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extract official Zenodo SRBench Competition 2023 train/test CSV pairs if downloadable."""
    extract_dir = gecco_cache / "extracted"
    if not extract_dir.exists() or not any(extract_dir.rglob("*.csv")):
        try:
            zip_path = safe_download(GECCO_ZENODO_URL, gecco_cache / "srbench-competition-2023.zip", timeout=180)
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
        except Exception as exc:
            print(f"[gecco] WARNING: Could not fetch Zenodo competition archive: {exc}")
            return []

    # Discover train/test CSV pairs (e.g. dataset_1.csv + dataset_1_test.csv or *_train.csv + *_test.csv)
    all_csvs = sorted(p for p in extract_dir.rglob("*.csv") if "__MACOSX" not in str(p))
    by_key = {p.stem.lower(): p for p in all_csvs}
    cases: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    seen: set[str] = set()

    for p in all_csvs:
        stem = p.stem
        low = stem.lower()
        if "test" in low or "result" in low or "score" in low or "summary" in low:
            continue
        test_p = None
        for cand in (f"{low}_test", low.replace("_train", "_test"), low.replace("train", "test")):
            if cand != low and cand in by_key:
                test_p = by_key[cand]
                break
        if test_p is None:
            continue
        if stem in seen:
            continue
        try:
            df_tr = pd.read_csv(p)
            df_te = pd.read_csv(test_p)
            if df_tr.shape[1] < 2 or df_tr.shape[1] != df_te.shape[1]:
                continue
            if not all(pd.api.types.is_numeric_dtype(df_tr[c]) for c in df_tr.columns):
                continue
            target_col = "target" if "target" in df_tr.columns else ("y" if "y" in df_tr.columns else df_tr.columns[-1])
            feats = [c for c in df_tr.columns if c != target_col]
            X_tr = df_tr[feats].to_numpy(dtype=np.float64)
            y_tr = df_tr[target_col].to_numpy(dtype=np.float64)
            X_te = df_te[feats].to_numpy(dtype=np.float64)
            y_te = df_te[target_col].to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(X_tr)) and np.all(np.isfinite(y_tr)) and np.all(np.isfinite(X_te)) and np.all(np.isfinite(y_te))):
                continue
            seen.add(stem)
            cases.append(("zenodo_2023", stem, X_tr, y_tr, X_te, y_te))
        except Exception:
            continue
    return cases


def make_gecco_diagnostic_cases() -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """5-property GECCO competition diagnostic benchmarks (Rediscovery, FeatureSel, Extrap, LocalOpt, Noise)."""
    rng = np.random.default_rng(2022)
    cases: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Exact Rediscovery (nonlinear rational + trig physics law)
    X = rng.uniform(0.5, 4.0, size=(600, 3))
    y = (X[:, 0] * np.sin(X[:, 1])) / (1.0 + 0.5 * X[:, 2] ** 2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    cases.append(("gecco_5prop", "gecco_rediscovery", Xtr, ytr, Xte, yte))

    # 2. Feature Selection (2 true variables + 23 irrelevant distractors)
    X = rng.normal(0.0, 1.0, size=(600, 25))
    y = 2.5 * X[:, 3] ** 2 - 1.7 * X[:, 3] * X[:, 11] + np.cos(X[:, 11])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    cases.append(("gecco_5prop", "gecco_feature_selection_25d", Xtr, ytr, Xte, yte))

    # 3. Extrapolation (train on x in [0.5, 2.5], test OOD on x in [2.5, 5.0])
    Xtr = rng.uniform(0.5, 2.5, size=(450, 2))
    Xte = rng.uniform(2.5, 5.0, size=(250, 2))
    f_ext = lambda A: 1.5 * A[:, 0] ** 2 * np.sqrt(A[:, 1]) / (A[:, 0] + A[:, 1])
    cases.append(("gecco_5prop", "gecco_extrapolation_ood", Xtr, f_ext(Xtr), Xte, f_ext(Xte)))

    # 4. Resistance to Local Optima (high-frequency + envelope)
    X = rng.uniform(-2.5, 2.5, size=(600, 2))
    y = np.exp(-0.25 * X[:, 0] ** 2) * np.cos(3.0 * X[:, 0]) + 0.5 * X[:, 1] ** 2
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    cases.append(("gecco_5prop", "gecco_local_optima", Xtr, ytr, Xte, yte))

    # 5. Noise Sensitivity (SNR ~ 10%, true clean test targets)
    X = rng.uniform(-2.0, 2.0, size=(600, 4))
    y_clean = 1.8 * X[:, 0] * X[:, 1] + np.sin(2.0 * X[:, 2]) - 0.6 * X[:, 3] ** 2
    Xtr, Xte, ytr_c, yte = train_test_split(X, y_clean, test_size=0.25, random_state=42)
    ytr = ytr_c + rng.normal(0.0, 0.1 * np.std(ytr_c), size=len(ytr_c))
    cases.append(("gecco_5prop", "gecco_noise_10pct", Xtr, ytr, Xte, yte))

    return cases


def eval_gecco_case(
    track: str,
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    time_sec: float,
    time_label: str,
    seed: int,
    extra_params: dict,
    include_baselines: bool,
) -> list[dict]:
    from hroch2 import SymbolicRegressor

    if len(X_tr) > 3000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=3000, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    models: list[tuple[str, object]] = [
        (
            f"HROCH2_{time_label}",
            SymbolicRegressor(
                time_limit=time_sec,
                num_threads=1,
                cross_validate=True,
                validation_folds=5,
                random_state=seed,
                **extra_params,
            ),
        )
    ]
    if include_baselines:
        models.extend(
            [
                ("RidgeCV", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))),
                ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)),
                ("HistGB", HistGradientBoostingRegressor(random_state=seed)),
            ]
        )

    rows: list[dict] = []
    for alg, est in models:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            yp = est.predict(X_te)
        m = regression_metrics(y_te, yp)
        rows.append(
            {
                "suite": "gecco",
                "track": track,
                "dataset": name,
                "algorithm": alg,
                "seed": seed,
                "n_train": int(len(X_tr)),
                "n_test": int(len(X_te)),
                "n_features": int(X_tr.shape[1]),
                "fit_time_s": fit_s,
                "ast_length": int(est.best_model_.ast_length) if hasattr(est, "best_model_") else float("nan"),
                "equation": str(est.equation_)[:200] if hasattr(est, "equation_") else "",
                **m,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--time-limit", type=str, default="2s")
    parser.add_argument("--seeds", type=str, default="23654,15795,860,5390,16850", help="First 5 official SRBench seeds")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]

    cases: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if args.cache_dir is not None:
        z_cases = discover_gecco_zenodo_cases(args.cache_dir)
        print(f"[gecco] Discovered {len(z_cases)} official Zenodo competition datasets")
        cases.extend(z_cases[:2] if args.smoke else z_cases)

    diag = make_gecco_diagnostic_cases()
    cases.extend(diag[:3] if args.smoke else diag)
    tasks = shard_items([(c, s) for c in cases for s in seeds], args.shard, args.num_shards)

    print(f"[gecco] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")
    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_gecco_case)(
            track, name, Xtr, ytr, Xte, yte, time_sec, time_label, s, extra,
            not args.no_baselines and s == seeds[0],
        )
        for (track, name, Xtr, ytr, Xte, yte), s in tasks
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
