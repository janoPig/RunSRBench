"""PMLB Classification Benchmark (Binary, Multiclass, and Imbalanced tabular datasets)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import classification_metrics, load_extra_params, parse_time_limit, save_records, shard_items


def _parse_int(val: object) -> int:
    if val is None:
        return 0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(f):
        return 0
    return int(round(f))


def _read_pmlb_dataset_summary(ds_dir: Path, data_path: Path) -> tuple[str, int, int, int] | None:
    """Return (task, n_observations, n_features, n_classes) for a PMLB dataset directory.

    Real PMLB v1.0 directories store numeric counts in ``summary_stats.tsv``
    (``n_instances``, ``n_features``, ``n_classes``, ``task``), whereas
    ``metadata.yaml`` only carries ``task`` and the ``features`` schema list.
    """
    stats_path = ds_dir / "summary_stats.tsv"
    if stats_path.is_file():
        try:
            sdf = pd.read_csv(stats_path, sep="\t")
            if len(sdf) >= 1:
                row = sdf.iloc[0]
                task = str(row.get("task", "")).strip().lower()
                n_obs = _parse_int(row.get("n_instances"))
                n_feat = _parse_int(row.get("n_features"))
                n_cls = _parse_int(row.get("n_classes"))
                return task, n_obs, n_feat, n_cls
        except Exception:
            pass

    meta_path = ds_dir / "metadata.yaml"
    if not meta_path.is_file():
        return None
    try:
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None

    task = str(meta.get("task", "")).strip().lower()
    if task != "classification":
        return task, 0, 0, 0

    n_obs = _parse_int(meta.get("n_observations")) or _parse_int(meta.get("n_instances"))
    n_feat = _parse_int(meta.get("n_features"))
    if n_feat <= 0 and isinstance(meta.get("features"), list):
        n_feat = len(meta["features"])
    n_cls = _parse_int(meta.get("n_classes"))

    if n_obs <= 0 or n_feat <= 0 or n_cls <= 0:
        try:
            df = pd.read_csv(data_path, sep="\t", compression="gzip")
            target_col = "target" if "target" in df.columns else df.columns[-1]
            n_obs = len(df)
            n_feat = max(0, len(df.columns) - 1)
            n_cls = int(df[target_col].nunique(dropna=True))
        except Exception:
            return None
    return task, n_obs, n_feat, n_cls


def discover_pmlb_classification(
    pmlb_datasets_dir: Path,
    *,
    max_features: int = 100,
    max_classes: int = 10,
    min_samples: int = 40,
) -> list[tuple[str, Path, int]]:
    if (pmlb_datasets_dir / "datasets").is_dir():
        pmlb_datasets_dir = pmlb_datasets_dir / "datasets"
    out: list[tuple[str, Path, int]] = []
    for ds_dir in sorted(pmlb_datasets_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        if ds_dir.name.startswith(".") or ds_dir.name.startswith("_deprecated_"):
            continue
        data_path = ds_dir / f"{ds_dir.name}.tsv.gz"
        if not data_path.is_file():
            continue
        summary = _read_pmlb_dataset_summary(ds_dir, data_path)
        if summary is None:
            continue
        task, n_obs, n_feat, n_cls = summary
        if task != "classification":
            continue
        if n_obs < min_samples or n_feat < 1 or n_feat > max_features or n_cls < 2 or n_cls > max_classes:
            continue
        out.append((ds_dir.name, data_path, n_cls))
    return out


def eval_pmlb_dataset(
    name: str,
    data_path: Path,
    seed: int,
    time_limit: float,
    time_label: str,
    max_samples: int,
    extra_params: dict,
    include_baselines: bool,
) -> list[dict]:
    from hroch2 import SymbolicClassifier

    df = pd.read_csv(data_path, sep="\t", compression="gzip")
    target_col = "target" if "target" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy()

    # Keep only finite rows.
    valid_mask = np.all(np.isfinite(X), axis=1) & pd.notna(y)
    X = X[valid_mask]
    y = y[valid_mask]

    # Drop ultra-rare classes with < 4 instances so stratified train/test split is valid.
    vals, counts = np.unique(y, return_counts=True)
    keep_cls = vals[counts >= 4]
    if len(keep_cls) < 2:
        return []
    cls_mask = np.isin(y, keep_cls)
    X = X[cls_mask]
    y = y[cls_mask]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    if len(X_tr) > max_samples:
        try:
            X_tr, _, y_tr, _ = train_test_split(
                X_tr, y_tr, train_size=max_samples, random_state=seed, stratify=y_tr
            )
        except ValueError:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_tr), size=max_samples, replace=False)
            X_tr = X_tr[idx]
            y_tr = y_tr[idx]

    classes = np.unique(y_tr)
    n_classes = len(classes)
    if n_classes < 2:
        return []
    task_group = "binary" if n_classes == 2 else "multiclass"
    class_counts = np.array([np.sum(y_tr == c) for c in classes], dtype=float)
    imbalance_ratio = float(class_counts.max() / max(class_counts.min(), 1.0))

    models: list[tuple[str, object]] = [
        (
            f"HROCH2_CLF_{time_label}",
            SymbolicClassifier(
                time_limit=time_limit,
                num_threads=1,
                loss="log_loss",
                class_weight="balanced" if imbalance_ratio >= 2.0 else None,
                random_state=seed,
                **extra_params,
            ),
        ),
    ]
    if include_baselines:
        models.extend(
            [
                (
                    "LogReg",
                    make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced" if imbalance_ratio >= 2.0 else None,
                            random_state=seed,
                        ),
                    ),
                ),
                (
                    "RandomForest",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced" if imbalance_ratio >= 2.0 else None,
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
                ("HistGB", HistGradientBoostingClassifier(random_state=seed)),
            ]
        )

    rows: list[dict] = []
    for alg_name, est in models:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                est.fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t0
                y_pred = est.predict(X_te)
                proba = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
                m = classification_metrics(y_te, y_pred, proba, classes)
                ast_len = (
                    float(np.mean([mod.ast_length for mod in est.class_models_.values()]))
                    if hasattr(est, "class_models_")
                    else float("nan")
                )
                eq = str(est.equation_) if hasattr(est, "equation_") else ""
                err = ""
            except Exception as exc:
                fit_s = time.perf_counter() - t0
                m = {k: float("nan") for k in ("accuracy", "balanced_accuracy", "f1_macro", "auroc", "auprc", "log_loss", "brier")}
                ast_len = float("nan")
                eq = ""
                err = str(exc)

        rows.append(
            {
                "suite": "pmlb_clf",
                "task_group": task_group,
                "dataset": name,
                "algorithm": alg_name,
                "seed": seed,
                "n_samples": int(len(X)),
                "n_features": int(X.shape[1]),
                "n_classes": int(n_classes),
                "imbalance_ratio": round(imbalance_ratio, 2),
                "fit_time_s": fit_s,
                "ast_length": ast_len,
                "equation": eq,
                "error": err,
                **m,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmlb-dir", type=Path, required=True, help="Path to pmlb/datasets directory")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--max-samples", type=int, default=10000)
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
    datasets = discover_pmlb_classification(args.pmlb_dir)
    if not datasets:
        raise RuntimeError(
            f"No PMLB classification datasets found in '{args.pmlb_dir}' "
            f"(checked for <dataset>/summary_stats.tsv or <dataset>/metadata.yaml + <dataset>.tsv.gz)."
        )
    if args.smoke:
        # Pick 2 binary + 2 multiclass datasets for smoke testing.
        bins = [d for d in datasets if d[2] == 2][:2]
        mcs = [d for d in datasets if d[2] > 2][:2]
        datasets = bins + mcs
        seeds = seeds[:1]

    tasks = shard_items([(name, path, seed) for name, path, _ in datasets for seed in seeds], args.shard, args.num_shards)
    print(f"[pmlb_clf] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, n_jobs={args.n_jobs})")

    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_pmlb_dataset)(
            name, path, seed, time_sec, time_label, args.max_samples, extra, not args.no_baselines
        )
        for name, path, seed in tasks
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
