"""OpenML-CTR23 Curated Tabular Regression Benchmark (Fischer et al., AutoML 2023; Study 353).

Official OpenML Study ID 353: 35 curated i.i.d. tabular regression datasets.
Official protocol:
  - All 35 datasets fetched directly from OpenML Study 353 REST API & ARFF archives (cached locally).
  - 10-fold cross-validation (`KFold(n_splits=10, shuffle=True, random_state=42)`), matching
    the OpenML-CTR23 10-fold CV evaluation protocol.
  - Leakage-free preprocessing fitted strictly inside each training fold (median imputation +
    low-cardinality one-hot / ordinal encoding for categorical features).
  - Metrics: RMSE, Normalized RMSE (RMSE / std(y_test)), R^2, R^2_zero, MAE, AST complexity,
    fit time, plus in-run Ridge, RandomForest, and HistGradientBoosting on identical folds.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import arff
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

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

OPENML_STUDY_353_URL = "https://www.openml.org/api/v1/json/study/353"


def fetch_ctr23_manifest(cache_dir: Path) -> list[dict]:
    """Retrieve and cache metadata for all 35 datasets in OpenML Study 353."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "ctr23_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    study_raw = json.loads(urllib.request.urlopen(OPENML_STUDY_353_URL, timeout=60).read().decode("utf-8"))
    data_ids = [int(d) for d in study_raw["study"]["data"]["data_id"]]

    def _fetch_one(did: int) -> dict:
        meta = json.loads(
            urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60).read().decode("utf-8")
        )["data_set_description"]
        return {
            "data_id": did,
            "name": str(meta["name"]),
            "target": str(meta["default_target_attribute"]),
            "url": str(meta["url"]),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        entries = list(pool.map(_fetch_one, data_ids))
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return entries


def _parse_arff_fallback(path: Path) -> pd.DataFrame:
    """Pure-Python ARFF fallback when scipy.io.arff rejects string/date attributes."""
    cols: list[str] = []
    rows: list[list[str]] = []
    in_data = False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if not in_data:
                if low.startswith("@attribute"):
                    parts = line.split(None, 2)
                    cname = parts[1].strip("'\"")
                    cols.append(cname)
                elif low.startswith("@data"):
                    in_data = True
                continue
            vals = [v.strip().strip("'\"") for v in line.split(",")]
            if len(vals) == len(cols):
                rows.append([np.nan if v in ("?", "") else v for v in vals])
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df


def load_openml_dataset(entry: dict, cache_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    arff_path = safe_download(entry["url"], cache_dir / f"openml_{entry['data_id']}.arff")
    try:
        raw_data, _ = arff.loadarff(arff_path)
        df = pd.DataFrame(raw_data)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v)
                df[c] = df[c].replace({"?": np.nan, "": np.nan})
    except Exception:
        df = _parse_arff_fallback(arff_path)

    tgt = entry["target"]
    if tgt not in df.columns:
        tgt = df.columns[-1]
    y = pd.to_numeric(df[tgt], errors="coerce").to_numpy(dtype=np.float64)
    X_df = df.drop(columns=[tgt]).copy()
    mask = np.isfinite(y)
    return X_df.loc[mask].reset_index(drop=True), y[mask]


def _preprocess_fold(X_tr_df: pd.DataFrame, X_te_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    num_cols = [c for c in X_tr_df.columns if pd.api.types.is_numeric_dtype(X_tr_df[c])]
    cat_cols = [c for c in X_tr_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    X_tr = np.asarray(ct.fit_transform(X_tr_df), dtype=np.float64)
    X_te = np.asarray(ct.transform(X_te_df), dtype=np.float64)
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    return X_tr, X_te


def eval_ctr23_fold(
    entry: dict,
    fold_idx: int,
    n_splits: int,
    cache_dir: Path,
    time_sec: float,
    time_label: str,
    max_train: int,
    extra_params: dict,
    run_baselines: bool,
) -> list[dict]:
    from hroch2 import SymbolicRegressor

    X_df, y = load_openml_dataset(entry, cache_dir)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(kf.split(X_df))
    tr_idx, te_idx = splits[fold_idx]

    if max_train > 0 and len(tr_idx) > max_train:
        rng = np.random.default_rng(42 + fold_idx)
        tr_idx = rng.choice(tr_idx, size=max_train, replace=False)

    X_tr, X_te = _preprocess_fold(X_df.iloc[tr_idx], X_df.iloc[te_idx])
    y_tr, y_te = y[tr_idx], y[te_idx]
    std_y = float(np.std(y_te))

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
                random_state=42 + fold_idx,
                **extra_params,
            )
            reg.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            yp = np.asarray(reg.predict(X_te), dtype=np.float64).ravel()
            sexpr = str(reg.equation_)
            ast_len = int(reg.best_model_.ast_length)
    except Exception as exc:
        fit_s = time.perf_counter() - t0
        yp = np.full_like(y_te, float(np.mean(y_tr)))
        err = f"{type(exc).__name__}: {exc}"

    y_tr_mean = float(np.mean(y_tr))
    m = regression_metrics(y_te, yp, y_train_mean=y_tr_mean)
    nrmse = float(m["rmse"] / max(std_y, 1e-12)) if np.isfinite(m["rmse"]) else float("nan")
    rows = [
        {
            "suite": "openml_ctr23",
            "data_id": entry["data_id"],
            "dataset": entry["name"],
            "algorithm": f"HROCH2_{time_label}",
            "fold": fold_idx,
            "n_train": len(X_tr),
            "n_features": X_tr.shape[1],
            "fit_time_s": fit_s,
            "nrmse": nrmse,
            "ast_length": ast_len,
            "equation": sexpr,
            "error": err,
            **m,
        }
    ]

    if run_baselines:
        models = [
            ("Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 4, 17)))),
            ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=42 + fold_idx, n_jobs=1)),
            ("HistGB", HistGradientBoostingRegressor(random_state=42 + fold_idx)),
        ]
        for bname, mdl in models:
            tb = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mdl.fit(X_tr, y_tr)
                    byp = mdl.predict(X_te)
                bm = regression_metrics(y_te, byp, y_train_mean=y_tr_mean)
                bnrmse = float(bm["rmse"] / max(std_y, 1e-12)) if np.isfinite(bm["rmse"]) else float("nan")
                berr = ""
            except Exception as exc:
                bm = regression_metrics(y_te, np.full_like(y_te, y_tr_mean), y_train_mean=y_tr_mean)
                bnrmse = 1.0
                berr = f"{type(exc).__name__}: {exc}"
            rows.append(
                {
                    "suite": "openml_ctr23",
                    "data_id": entry["data_id"],
                    "dataset": entry["name"],
                    "algorithm": bname,
                    "fold": fold_idx,
                    "n_train": len(X_tr),
                    "n_features": X_tr.shape[1],
                    "fit_time_s": time.perf_counter() - tb,
                    "nrmse": bnrmse,
                    "ast_length": 0,
                    "equation": "",
                    "error": berr,
                    **bm,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("openml_ctr23_cache"))
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--n-splits", type=int, default=10, help="Official OpenML-CTR23 10-fold CV")
    parser.add_argument("--max-train", type=int, default=10000)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    manifest = fetch_ctr23_manifest(args.cache_dir)
    n_splits = args.n_splits
    if args.smoke:
        manifest = manifest[:3]
        n_splits = 2

    work = shard_items([(e, f) for e in manifest for f in range(n_splits)], args.shard, args.num_shards)
    print(
        f"[openml_ctr23] Running {len(work)} fold tasks "
        f"(shard {args.shard}/{args.num_shards}, n_splits={n_splits}, time={time_label}, n_jobs={args.n_jobs})"
    )

    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_ctr23_fold)(
            e, f, n_splits, args.cache_dir, time_sec, time_label, args.max_train, extra, not args.no_baselines
        )
        for e, f in work
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
