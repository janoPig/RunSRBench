"""Survival Analysis Benchmark (Clinical Rdatasets + Nonlinear Cox synthetic, Harrell's C-index)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    harrell_c_index,
    load_extra_params,
    parse_time_limit,
    safe_download,
    save_records,
    shard_items,
)

SURVIVAL_SPECS = [
    {
        "id": "veteran_lung",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/veteran.csv",
        "time_col": "time",
        "event_col": "status",
        "event_positive": 1,
    },
    {
        "id": "gbsg_breast",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/gbsg.csv",
        "time_col": "rfstime",
        "event_col": "status",
        "event_positive": 1,
    },
    {
        "id": "pbc_liver",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbc.csv",
        "time_col": "time",
        "event_col": "status",
        "event_positive": 2,  # 0=censored, 1=transplant, 2=dead
    },
    {
        "id": "flchain_serum",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/flchain.csv",
        "time_col": "futime",
        "event_col": "death",
        "event_positive": 1,
    },
    {
        "id": "lung_ncctg",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/cancer.csv",
        "time_col": "time",
        "event_col": "status",
        "event_positive": 2,  # 1=censored, 2=dead in R survival::lung/cancer
    },
    {
        "id": "rotterdam_breast",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/rotterdam.csv",
        "time_col": "dtime",
        "event_col": "death",
        "event_positive": 1,
    },
]


def load_clinical_survival(spec: dict, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    raw = safe_download(spec["url"], cache_dir / f"{spec['id']}.csv")
    df = pd.read_csv(raw)
    drop_cols = {c for c in df.columns if c.lower() in ("rownames", "unnamed: 0", "id", "pid", "rtime", "recur")}
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    t_col = spec["time_col"]
    e_col = spec["event_col"]
    df = df.dropna(subset=[t_col, e_col]).copy()
    time_arr = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
    ev_raw = pd.to_numeric(df[e_col], errors="coerce").to_numpy(dtype=np.float64)
    event_arr = (ev_raw == float(spec["event_positive"])).astype(np.float64)

    feat_df = df.drop(columns=[t_col, e_col]).copy()
    # One-hot encode low-cardinality categorical columns; keep NaNs for leakage-free in-fold median imputation.
    for col in list(feat_df.columns):
        if not pd.api.types.is_numeric_dtype(feat_df[col]):
            if feat_df[col].nunique(dropna=True) <= 8:
                dummies = pd.get_dummies(feat_df[col], prefix=col, drop_first=True, dtype=float)
                feat_df = pd.concat([feat_df.drop(columns=[col]), dummies], axis=1)
            else:
                feat_df = feat_df.drop(columns=[col])
        else:
            feat_df[col] = pd.to_numeric(feat_df[col], errors="coerce").astype(float)

    X = feat_df.to_numpy(dtype=np.float64)
    valid = np.isfinite(time_arr) & (time_arr > 0.0) & np.isfinite(event_arr) & ~np.any(np.isinf(X), axis=1)
    return X[valid], time_arr[valid], event_arr[valid], list(feat_df.columns)


def make_synthetic_survival() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    """Synthetic nonlinear proportional-hazards benchmarks where linear Cox fails."""
    rng = np.random.default_rng(77)
    n = 600
    X = rng.normal(0.0, 1.0, size=(n, 6))
    names = [f"x{i}" for i in range(6)]
    cases = [
        ("synth_cox_quadratic", 1.2 * X[:, 0] ** 2 + 0.8 * X[:, 1] ** 2 - 1.5),
        ("synth_cox_interaction", 1.5 * X[:, 0] * X[:, 1] + 0.9 * np.sin(1.5 * X[:, 2])),
    ]
    out = []
    for cid, log_hazard in cases:
        rate = np.exp(np.clip(log_hazard, -4.0, 4.0))
        t_event = rng.exponential(scale=1.0 / rate)
        t_cens = rng.exponential(scale=1.5, size=n)
        t_obs = np.minimum(t_event, t_cens)
        ev = (t_event <= t_cens).astype(np.float64)
        out.append((cid, X, t_obs, ev, names))
    return out


def eval_survival_task(
    cid: str,
    X: np.ndarray,
    t_arr: np.ndarray,
    e_arr: np.ndarray,
    feat_names: list[str],
    seed: int,
    time_limit: float,
    time_label: str,
    extra_params: dict,
) -> list[dict]:
    from hroch2 import SymbolicSurvival

    # Cap training rows for fast benchmark parity (like SRBench).
    rows: list[dict] = []
    X_tr, X_te, t_tr, t_te, e_tr, e_te = train_test_split(
        X, t_arr, e_arr, test_size=0.25, random_state=seed, stratify=e_arr
    )
    # Leakage-free median imputation fitted strictly on training split.
    if np.isnan(X_tr).any() or np.isnan(X_te).any():
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_tr)
        X_te = imp.transform(X_te)
    if len(X_tr) > 3000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=3000, replace=False)
        X_tr, t_tr, e_tr = X_tr[idx], t_tr[idx], e_tr[idx]

    # 1) SymbolicSurvival (C++ Harrell's C-index optimizer)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surv = SymbolicSurvival(
            time_limit=time_limit,
            num_threads=1,
            cross_validate=True,
            validation_folds=5,
            random_state=seed,
            **extra_params,
        )
        surv.fit(X_tr, t_tr, event=e_tr)
        fit_s = time.perf_counter() - t0
        risk_te = surv.predict(X_te)
    c_hroch = harrell_c_index(t_te, e_te, risk_te)
    rows.append(
        {
            "suite": "survival",
            "dataset": cid,
            "algorithm": f"HROCH2_SURV_{time_label}",
            "seed": seed,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "event_rate": float(np.mean(e_arr)),
            "c_index": c_hroch,
            "ast_length": int(surv.best_model_.ast_length),
            "fit_time_s": fit_s,
            "equation": surv.best_model_.format_equation(feat_names),
        }
    )

    # 2) Simple log-time baselines (Ridge & RandomForest trained on uncensored/weighted -log(time))
    y_surr = -np.log(np.maximum(t_tr, 1e-6))
    sw_surr = np.where(e_tr > 0.5, 1.0, 0.25)
    for alg_name, est in (
        ("LinearRisk_Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 15)))),
        ("RF_Risk", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)),
    ):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if alg_name == "RF_Risk":
                est.fit(X_tr, y_surr, sample_weight=sw_surr)
            else:
                est.fit(X_tr, y_surr)
            fit_s = time.perf_counter() - t0
            r_te = est.predict(X_te)
        rows.append(
            {
                "suite": "survival",
                "dataset": cid,
                "algorithm": alg_name,
                "seed": seed,
                "n_samples": int(len(X)),
                "n_features": int(X.shape[1]),
                "event_rate": float(np.mean(e_arr)),
                "c_index": harrell_c_index(t_te, e_te, r_te),
                "ast_length": float("nan"),
                "fit_time_s": fit_s,
                "equation": "",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--time-limit", type=str, default="2s")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]

    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[str]]] = []
    if args.cache_dir is not None:
        specs = SURVIVAL_SPECS[:2] if args.smoke else SURVIVAL_SPECS
        for spec in specs:
            try:
                X, t_arr, e_arr, names = load_clinical_survival(spec, args.cache_dir)
                cases.append((spec["id"], X, t_arr, e_arr, names))
            except Exception as exc:
                print(f"[survival] WARNING: skipping {spec['id']}: {exc}")

    cases.extend(make_synthetic_survival())

    tasks = shard_items(
        [(cid, X, t_arr, e_arr, names, seed) for cid, X, t_arr, e_arr, names in cases for seed in seeds],
        args.shard,
        args.num_shards,
    )
    print(f"[survival] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")
    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_survival_task)(cid, X, t_arr, e_arr, names, seed, time_sec, time_label, extra)
        for cid, X, t_arr, e_arr, names, seed in tasks
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
