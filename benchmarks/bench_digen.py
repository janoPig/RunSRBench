"""DIGEN Binary Classification Benchmark (40 synthetic nonlinear datasets, Orzechowski & Moore 2022)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import classification_metrics, load_extra_params, parse_time_limit, save_records, shard_items


def _is_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 512:
            return False
        head = path.read_bytes()[:64]
        return head.startswith(b"version https://git-lfs.github.com/")
    except OSError:
        return True


def discover_digen_files(digen_dir: Path) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    for pattern in ("digen*.tsv.gz", "digen*.csv.gz", "digen*.tsv", "digen*.csv", "digen*.pkl", "digen*.pkl.gz", "digen*.feather"):
        for p in sorted(digen_dir.rglob(pattern)):
            if _is_lfs_pointer(p):
                continue
            name = p.name.split(".")[0]
            if name.startswith("digen") and any(ch.isdigit() for ch in name):
                candidates.append((name, p))
    # Deduplicate by dataset name preserving deterministic order.
    seen: set[str] = set()
    unique: list[tuple[str, Path]] = []
    for name, p in sorted(candidates, key=lambda x: x[0]):
        if name not in seen:
            seen.add(name)
            unique.append((name, p))
    return unique


def load_digen_from_package(digen_dir: Path | None, smoke: bool, shard: int, num_shards: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Fallback loader using the official digen Python package if installed."""
    try:
        import digen  # type: ignore
    except ImportError:
        return []
    bench = digen.Benchmark()
    names = sorted(getattr(bench, "list_datasets", lambda: [])())
    if not names:
        return []
    if smoke:
        names = names[:3]
    names = shard_items(names, shard, num_shards)
    cache_arg = str(digen_dir) if digen_dir is not None else None
    loaded: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name in names:
        try:
            df = bench.load_dataset(name, local_cache_dir=cache_arg) if cache_arg else bench.load_dataset(name)
            target_col = "target" if "target" in df.columns else df.columns[-1]
            feature_cols = [c for c in df.columns if c != target_col]
            loaded.append((name, df[feature_cols].to_numpy(dtype=np.float64), df[target_col].to_numpy()))
        except Exception as exc:
            print(f"[digen] Warning: failed to load {name} via digen package: {exc}")
    return loaded


def load_digen_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as fh:
        is_gzip = fh.read(2) == b"\x1f\x8b"
    compression = "gzip" if is_gzip else "infer"
    if path.name.endswith((".pkl", ".pkl.gz")):
        obj = pd.read_pickle(path, compression=compression)
        if isinstance(obj, dict) and "X" in obj and "y" in obj:
            return np.asarray(obj["X"], dtype=np.float64), np.asarray(obj["y"])
        df = pd.DataFrame(obj)
    elif path.suffix == ".feather":
        df = pd.read_feather(path)
    else:
        sep = "\t" if ".tsv" in path.name else ","
        df = pd.read_csv(path, sep=sep, compression=compression)
        if df.shape[1] == 1:
            alt_sep = "," if sep == "\t" else "\t"
            df_alt = pd.read_csv(path, sep=alt_sep, compression=compression)
            if df_alt.shape[1] > 1:
                df = df_alt
    target_col = "target" if "target" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy()
    return X, y


def make_synthetic_fallback_datasets() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Fallback synthetic DIGEN-style nonlinear binary datasets for offline local testing."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(1000, 10))
    specs = [
        ("digen_synth_xor", (X[:, 0] * X[:, 1] + 0.3 * X[:, 2] ** 2 > 0.1).astype(int)),
        ("digen_synth_ring", (X[:, 0] ** 2 + X[:, 1] ** 2 + np.sin(X[:, 2]) > 2.0).astype(int)),
        ("digen_synth_trig", (np.sin(2.0 * X[:, 0]) + X[:, 1] * X[:, 3] > 0.0).astype(int)),
    ]
    return [(name, X, y) for name, y in specs]


def eval_one(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    fold_idx: int,
    n_splits: int,
    time_limit: float,
    time_label: str,
    extra_params: dict,
    include_baselines: bool,
) -> list[dict]:
    from hroch2 import SymbolicClassifier

    seed = 42 + fold_idx
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tr_idx, te_idx = list(skf.split(X, y))[fold_idx]
    X_tr, X_te, y_tr, y_te = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
    classes = np.unique(y_tr)

    models: list[tuple[str, object]] = [
        (
            f"HROCH2_CLF_{time_label}",
            SymbolicClassifier(
                time_limit=time_limit,
                num_threads=1,
                loss="log_loss",
                random_state=seed,
                **extra_params,
            ),
        ),
    ]
    if include_baselines:
        models.extend(
            [
                ("LogReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))),
                ("RandomForest", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)),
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
                ast_len = int(est.best_model_.ast_length) if hasattr(est, "best_model_") else float("nan")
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
                "suite": "digen",
                "dataset": name,
                "algorithm": alg_name,
                "fold": fold_idx,
                "seed": seed,
                "n_samples": int(len(X)),
                "n_features": int(X.shape[1]),
                "n_classes": int(len(classes)),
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
    parser.add_argument("--digen-dir", type=Path, default=None, help="Path to cloned EpistasisLab/digen repository")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--n-splits", type=int, default=10, help="Official DIGEN 10-fold Stratified CV (Orzechowski & Moore 2022)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Explicitly allow synthetic DIGEN-style fallback for local offline testing",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    n_splits = 2 if args.smoke else args.n_splits
    folds = list(range(n_splits))

    tasks: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    has_real_data = False
    if args.digen_dir is not None and args.digen_dir.exists():
        files = discover_digen_files(args.digen_dir)
        print(f"[digen] Discovered {len(files)} dataset files in {args.digen_dir}")
        if files:
            has_real_data = True
            if args.smoke:
                files = files[:3]
            file_tasks = shard_items([(name, p, f) for name, p in files for f in folds], args.shard, args.num_shards)
            cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for name, p, _ in file_tasks:
                if name not in cache:
                    cache[name] = load_digen_table(p)
            tasks = [(name, cache[name][0], cache[name][1], f) for name, _, f in file_tasks]
        else:
            loaded = load_digen_from_package(args.digen_dir, args.smoke, 0, 1)
            if loaded:
                has_real_data = True
                tasks = shard_items([(name, X, y, f) for name, X, y in loaded for f in folds], args.shard, args.num_shards)
    if not has_real_data:
        if args.allow_synthetic_fallback:
            print("WARNING: DIGEN datasets not found locally; using explicit synthetic DIGEN-style fallback datasets.")
            loaded = make_synthetic_fallback_datasets()
            tasks = shard_items([(name, X, y, f) for name, X, y in loaded for f in folds], args.shard, args.num_shards)
        else:
            print(
                f"[digen] ERROR: No DIGEN dataset files found in '{args.digen_dir}'. "
                f"Clone https://github.com/EpistasisLab/digen or pass --allow-synthetic-fallback for local smoke tests.",
                file=sys.stderr,
            )
            return 1

    print(f"[digen] Running {len(tasks)} CV-fold tasks (shard {args.shard}/{args.num_shards}, n_splits={n_splits}, n_jobs={args.n_jobs})")

    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_one)(name, X, y, f, n_splits, time_sec, time_label, extra, not args.no_baselines)
        for name, X, y, f in tasks
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
