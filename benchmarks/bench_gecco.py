"""GECCO 2022 SRBench Competition Benchmark (Zenodo 6842176 — Stage 0, Stage 1, Stage 2).

Transparently downloads the official SRBench Competition 2022 Zenodo archive
(https://zenodo.org/records/6842176, DOI: 10.5281/zenodo.6842176), fits the target
symbolic regression estimator on the exact official Stage 0 (20 PMLB qualification
datasets x 5 seeds), Stage 1 (170 synthetic datasets across 5 properties), and Stage 2
(3 NY COVID-19 14-day forecasting tasks x 10 seeds), scores models with the official
Zenodo `postprocessing/evaluation.py`, and emits both:
  1. Official Zenodo-compatible JSON result trees (`results_stage0/`, `results_stage1/`,
     `results_stage2/`) ready to merge with the 2022 competitors and evaluate with the
     official Zenodo notebooks (`stage0.ipynb`, `stage1.ipynb`, `stage2_final_ratings.ipynb`).
  2. Flat summary CSV rows (with untruncated equations) for `benchmarks/generate_report.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import ModuleType
from typing import Any
import warnings
import zipfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import sympy as sp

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
    sympy_locals_for_hroch,
)

GECCO2022_ZENODO_URL = (
    "https://zenodo.org/records/6842176/files/srbench_competition_results.zip?download=1"
)
GECCO2022_ZENODO_ZIP = "srbench_competition_results.zip"

# Official GECCO 2022 seeds from competition-2022/experiment/seeds.py
STAGE0_SEEDS: tuple[int, ...] = (24305, 8356, 16130, 24399, 2804)
STAGE1_SEED: int = 24305
STAGE2_SEEDS: tuple[int, ...] = (
    24305,
    8356,
    16130,
    24399,
    2804,
    32373,
    25941,
    8068,
    32163,
    19397,
)
STAGE2_DATASETS: tuple[str, ...] = (
    "135_NY_value_cases_14_14_train",
    "135_NY_value_deaths_14_14_train",
    "135_NY_value_hosp_14_14_train",
)

# Exact ground-truth formulas from official Zenodo postprocessing/evaluation.py
STAGE1_EXACT_FORMULAS: dict[str, str] = {
    "easier": "0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1",
    "easy": "0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1 + log(30 * x3**2)",
    "medium": "(0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1) / (1 + 0.2 * (x1**2 + x2**2))",
    "hard": "(5.5 * sin(x1 + x2) + 0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1) / (1 + 0.2 * (x1**2 + x2**2))",
}

_EVAL_MODULE_CACHE: dict[str, ModuleType] = {}


def ensure_zenodo_extracted(cache_dir: Path) -> Path:
    """Download (if needed) and extract Zenodo 6842176, returning the `zenodo/` root directory."""
    cache_dir = Path(cache_dir)
    if (cache_dir / "data" / "stage1").exists() and (cache_dir / "postprocessing").exists():
        return cache_dir
    if (cache_dir / "zenodo" / "data" / "stage1").exists():
        return cache_dir / "zenodo"

    extract_dir = cache_dir / "extracted"
    zenodo_root = extract_dir / "zenodo"
    if (zenodo_root / "data" / "stage1").exists() and (zenodo_root / "postprocessing").exists():
        return zenodo_root

    zip_path = cache_dir / GECCO2022_ZENODO_ZIP
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        safe_download(GECCO2022_ZENODO_URL, zip_path, timeout=300)

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    if not (zenodo_root / "data" / "stage1").exists():
        raise FileNotFoundError(f"Expected zenodo/data/stage1 under {extract_dir}")
    return zenodo_root


def load_official_evaluation_module(zenodo_root: Path) -> ModuleType:
    """Load official `zenodo/postprocessing/evaluation.py` with a Windows SIGALRM guard."""
    eval_path = (zenodo_root / "postprocessing" / "evaluation.py").resolve()
    key = str(eval_path)
    if key in _EVAL_MODULE_CACHE:
        return _EVAL_MODULE_CACHE[key]

    source = eval_path.read_text(encoding="utf-8")
    if not hasattr(signal, "SIGALRM"):
        # Minimal OS-compatibility shim on Windows where POSIX SIGALRM does not exist.
        source = source.replace("signal.signal(signal.SIGALRM, sym_alarm_handler)", "pass")
        source = source.replace("signal.alarm(MAXTIME)", "pass")
        source = source.replace("signal.alarm(0)", "pass")

    mod = ModuleType("gecco2022_official_evaluation")
    mod.__file__ = str(eval_path)
    exec(compile(source, str(eval_path), "exec"), mod.__dict__)
    _EVAL_MODULE_CACHE[key] = mod
    return mod


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply exact column-name cleanup from official competition-2022/experiment/read_file.py."""
    return df.rename(columns={k: k.strip().replace(".", "_") for k in df.columns})


def load_stage0_dataset(
    path: Path, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load a Stage 0 PMLB `.tsv.gz` dataset with exact official 75/25 split."""
    df = _clean_columns(pd.read_csv(path, sep="\t", compression="gzip"))
    feature_names = [c for c in df.columns if c != "target"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=0.75, test_size=0.25, random_state=random_state
    )
    return X_tr, X_te, y_tr, y_te, feature_names


def load_stage1_dataset(
    train_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load an official Stage 1 synthetic train/test CSV pair."""
    test_path = Path(str(train_path).replace("_train.csv", "_test.csv"))
    df_tr = _clean_columns(pd.read_csv(train_path))
    df_te = _clean_columns(pd.read_csv(test_path))
    label = "y"
    feature_names = [c for c in df_tr.columns if c != label]
    X_tr = df_tr[feature_names].to_numpy(dtype=np.float64)
    y_tr = df_tr[label].to_numpy(dtype=np.float64)
    X_te = df_te[feature_names].to_numpy(dtype=np.float64)
    y_te = df_te[label].to_numpy(dtype=np.float64)
    return X_tr, X_te, y_tr, y_te, feature_names


def load_stage2_dataset(
    train_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[Any], list[Any]]:
    """Load an official Stage 2 NY COVID-19 train/test CSV pair with `date` index."""
    test_path = Path(str(train_path).replace("train", "test"))
    name = train_path.name
    if "cases" in name:
        label = "value_cases"
    elif "hosp" in name:
        label = "value_hosp"
    elif "deaths" in name:
        label = "value_deaths"
    else:
        raise ValueError(f"Unknown Stage 2 target column for {name}")

    df_tr = _clean_columns(pd.read_csv(train_path, index_col="date"))
    df_te = _clean_columns(pd.read_csv(test_path, index_col="date"))
    feature_names = [c for c in df_tr.columns if c != label]
    X_tr = df_tr[feature_names].to_numpy(dtype=np.float64)
    y_tr = df_tr[label].to_numpy(dtype=np.float64)
    X_te = df_te[feature_names].to_numpy(dtype=np.float64)
    y_te = df_te[label].to_numpy(dtype=np.float64)
    return X_tr, X_te, y_tr, y_te, feature_names, df_tr.index.tolist(), df_te.index.tolist()


def discover_stage0_tasks(zenodo_root: Path, smoke: bool = False) -> list[dict[str, Any]]:
    files = sorted((zenodo_root / "data" / "stage0").glob("*.tsv.gz"))
    if smoke:
        files = files[:2]
    seeds = STAGE0_SEEDS[:1] if smoke else STAGE0_SEEDS
    return [
        {
            "stage": 0,
            "dataset": p.name.replace(".tsv.gz", ""),
            "path": p,
            "seed": s,
        }
        for p in files
        for s in seeds
    ]


def discover_stage1_tasks(zenodo_root: Path, smoke: bool = False) -> list[dict[str, Any]]:
    """Discover the 170 official Stage 1 non-SEIR tasks (matching official `stage1.ipynb`)."""
    train_files = sorted(
        p
        for p in (zenodo_root / "data" / "stage1" / "data").glob("*_train.csv")
        if "seir" not in p.name
    )
    if smoke:
        # 1 representative task per GECCO 2022 property (5 tasks total)
        picked: list[Path] = []
        for pat in (
            "exact_formula_easier",
            "extrapolation_easy",
            "featureselection_easy",
            "localopt_easy",
            "noise_easy",
        ):
            match = next((p for p in train_files if pat in p.name), None)
            if match is not None:
                picked.append(match)
        train_files = picked

    return [
        {
            "stage": 1,
            "dataset": p.name.replace("_train.csv", ""),
            "path": p,
            "seed": STAGE1_SEED,
        }
        for p in train_files
    ]


def discover_stage2_tasks(zenodo_root: Path, smoke: bool = False) -> list[dict[str, Any]]:
    data_dir = zenodo_root / "data" / "stage2" / "data"
    seeds = STAGE2_SEEDS[:1] if smoke else STAGE2_SEEDS
    tasks: list[dict[str, Any]] = []
    for ds in STAGE2_DATASETS:
        p = data_dir / f"{ds}.csv"
        if not p.exists():
            continue
        for s in seeds:
            tasks.append({"stage": 2, "dataset": ds, "path": p, "seed": s})
    return tasks


def build_target_estimator(
    time_sec: float,
    time_label: str,
    seed: int,
    extra_params: dict[str, Any],
    algorithm_name: str | None = None,
) -> tuple[str, Any]:
    """Instantiate the installed target SR estimator (`hroch2`, `HROCH`, or `rils-rols`)."""
    try:
        from hroch2 import SymbolicRegressor

        name = algorithm_name or f"HROCH2_{time_label}"
        est = SymbolicRegressor(
            time_limit=time_sec,
            num_threads=1,
            cross_validate=True,
            validation_folds=5,
            random_state=seed,
            **extra_params,
        )
        return name, est
    except ImportError:
        pass

    try:
        from HROCH import NonlinearRegressor

        name = algorithm_name or f"HROCH_{time_label}"
        est = NonlinearRegressor(
            num_threads=1,
            time_limit=time_sec,
            random_state=seed,
            **extra_params,
        )
        return name, est
    except ImportError:
        pass

    try:
        from rils_rols.rils_rols import RILSROLSRegressor

        name = algorithm_name or f"RILS-ROLS_{time_label}"
        est = RILSROLSRegressor(
            max_time=int(max(1, round(time_sec))),
            random_state=seed,
            **extra_params,
        )
        return name, est
    except ImportError as exc:
        raise ImportError(
            "No supported target SR package installed (tried hroch2, HROCH, rils_rols)."
        ) from exc


def extract_sympy_model_str(est: Any, feature_names: list[str]) -> str:
    """Convert fitted estimator model to a SymPy-compatible string using exact dataset feature names."""
    loc = sympy_locals_for_hroch(0)
    for fname in feature_names:
        loc[fname] = sp.Symbol(fname)

    raw_eq: str | None = None
    if hasattr(est, "best_model_") and hasattr(est.best_model_, "format_equation"):
        raw_eq = str(est.best_model_.format_equation(feature_names))
    elif hasattr(est, "sexpr_"):
        raw_eq = str(est.sexpr_)
        # Map 0-indexed x0..x{p-1} to feature_names
        raw_eq = re.sub(
            r"\bx(\d+)\b",
            lambda m: feature_names[int(m.group(1))]
            if int(m.group(1)) < len(feature_names)
            else m.group(0),
            raw_eq,
        )
    elif hasattr(est, "model_string"):
        raw_eq = str(est.model_string())
        raw_eq = re.sub(
            r"\bx(\d+)\b",
            lambda m: feature_names[int(m.group(1))]
            if int(m.group(1)) < len(feature_names)
            else m.group(0),
            raw_eq,
        )
    elif hasattr(est, "equation_"):
        raw_eq = str(est.equation_)
    else:
        raw_eq = "0"

    try:
        expr = sp.parse_expr(raw_eq, local_dict=loc)
        return str(expr)
    except Exception:
        return raw_eq


def _stage1_gt_equation(dataset_name: str) -> str:
    if "exact_formula" not in dataset_name:
        return ""
    for diff in ("easier", "easy", "medium", "hard"):
        if f"_{diff}_" in dataset_name or dataset_name.endswith(f"_{diff}"):
            return STAGE1_EXACT_FORMULAS[diff]
    return ""


def _stage1_task_and_difficulty(dataset_name: str) -> tuple[str, str]:
    tail = "_".join(dataset_name.split("_")[1:])
    if "exact" in tail:
        parts = tail.split("_")
        return "_".join(parts[:2]), parts[2]
    parts = tail.split("_")
    return parts[0], parts[1]


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _safe_predict(est: Any, X: np.ndarray, y_fallback: np.ndarray) -> np.ndarray:
    yp = np.asarray(est.predict(X), dtype=np.float64).ravel()
    fill = float(np.nanmean(y_fallback)) if len(y_fallback) else 0.0
    return np.where(np.isfinite(yp), yp, fill)


def eval_gecco2022_task(
    task: dict[str, Any],
    zenodo_root: Path,
    results_dir: Path,
    time_sec: float,
    time_label: str,
    extra_params: dict[str, Any],
    algorithm_name: str | None = None,
) -> dict[str, Any]:
    """Fit target estimator on one official GECCO 2022 task, write Zenodo JSON, return flat CSV row."""
    stage = int(task["stage"])
    dataset_name = str(task["dataset"])
    seed = int(task["seed"])
    path = Path(task["path"])

    alg_name, est = build_target_estimator(time_sec, time_label, seed, extra_params, algorithm_name)
    eval_mod = load_official_evaluation_module(zenodo_root)

    idx_tr: list[Any] = []
    idx_te: list[Any] = []
    if stage == 0:
        X_tr, X_te, y_tr, y_te, feature_names = load_stage0_dataset(path, seed)
    elif stage == 1:
        X_tr, X_te, y_tr, y_te, feature_names = load_stage1_dataset(path)
    elif stage == 2:
        X_tr, X_te, y_tr, y_te, feature_names, idx_tr, idx_te = load_stage2_dataset(path)
    else:
        raise ValueError(f"Unsupported stage: {stage}")

    error_msg = ""
    t0 = time.perf_counter()
    t0_cpu = time.process_time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        cpu_s = time.process_time() - t0_cpu
        yp_tr = _safe_predict(est, X_tr, y_tr)
        yp_te = _safe_predict(est, X_te, y_tr)
        sym_model = extract_sympy_model_str(est, feature_names)
    except Exception as exc:
        fit_s = time.perf_counter() - t0
        cpu_s = time.process_time() - t0_cpu
        error_msg = f"{type(exc).__name__}: {exc}"
        mean_y = float(np.nanmean(y_tr))
        yp_tr = np.full_like(y_tr, mean_y, dtype=np.float64)
        yp_te = np.full_like(y_te, mean_y, dtype=np.float64)
        sym_model = str(mean_y)

    mse_tr = float(mean_squared_error(y_tr, yp_tr))
    mae_tr = float(mean_absolute_error(y_tr, yp_tr))
    r2_tr = float(r2_score(y_tr, yp_tr))
    mse_te = float(mean_squared_error(y_te, yp_te))
    mae_te = float(mean_absolute_error(y_te, yp_te))
    r2_te = float(r2_score(y_te, yp_te))

    try:
        params_dict = _jsonify(est.get_params()) if hasattr(est, "get_params") else {}
    except Exception:
        params_dict = {}

    json_payload: dict[str, Any] = {
        "dataset": dataset_name,
        "algorithm": alg_name,
        "params": params_dict,
        "random_state": seed,
        "time_time": fit_s,
        "symbolic_model": sym_model,
        "mse_train": mse_tr,
        "mae_train": mae_tr,
        "r2_train": r2_tr,
        "mse_test": mse_te,
        "mae_test": mae_te,
        "r2_test": r2_te,
    }

    simplicity_val = float("nan")
    symbolic_exact = float("nan")
    feat_absence = float("nan")
    prop_accuracy = float("nan")

    if stage == 0:
        json_payload["process_time"] = cpu_s
        json_payload["target_noise"] = 0.0
        json_payload["feature_noise"] = 0.0
    elif stage == 1:
        try:
            simplicity_val = float(eval_mod.simplicity(sym_model, feature_names))
        except Exception:
            simplicity_val = -3.0
        json_payload["simplicity"] = simplicity_val

        # Use official Zenodo problem_specific_score directly
        class _EstWrapper:
            def predict(self, X_in: np.ndarray) -> np.ndarray:
                return _safe_predict(est, X_in, y_tr) if not error_msg else yp_te

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                metric_name, metric_val = eval_mod.problem_specific_score(
                    dataset_name, _EstWrapper(), X_te, y_test=y_te, pred_model=sym_model
                )
        except Exception:
            metric_name, metric_val = None, None

        if metric_name is not None:
            json_payload[metric_name] = metric_val
            if metric_name == "symbolic_equivalence" and isinstance(metric_val, dict):
                symbolic_exact = 1.0 if metric_val.get("equivalent") else 0.0
            elif metric_name == "feature_absence_score":
                feat_absence = float(metric_val)
            elif metric_name == "accuracy":
                prop_accuracy = float(metric_val)
    elif stage == 2:
        json_payload["y_true_train"] = y_tr.tolist()
        json_payload["y_pred_train"] = yp_tr.tolist()
        json_payload["idx_train"] = idx_tr
        json_payload["y_true_test"] = y_te.tolist()
        json_payload["y_pred_test"] = yp_te.tolist()
        json_payload["idx_test"] = idx_te
        try:
            simplicity_val = float(eval_mod.simplicity(sym_model, feature_names, simplify=False))
        except Exception:
            simplicity_val = -3.0
        json_payload["simplicity"] = simplicity_val
        try:
            local_dict = {f: sp.Symbol(f) for f in feature_names}
            json_payload["simplified_model"] = str(
                eval_mod.get_symbolic_model(sym_model, local_dict=local_dict, simplify=False)
            )
        except Exception:
            json_payload["simplified_model"] = sym_model

    # Write exact official Zenodo JSON layout:
    # results_stage{stage}/{dataset}/{alg}/{dataset}_{alg}_{seed}.json
    json_out = (
        results_dir
        / f"results_stage{stage}"
        / dataset_name
        / alg_name
        / f"{dataset_name}_{alg_name}_{seed}.json"
    )
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(_jsonify(json_payload), indent=2) + "\n", encoding="utf-8")

    # Build flat summary row for RunSRBench generate_report.py & audit_samples.md
    reg_m = regression_metrics(y_te, yp_te, y_train_mean=float(np.mean(y_tr)))
    task_group = ""
    difficulty = ""
    gt_eq = ""
    if stage == 1:
        task_group, difficulty = _stage1_task_and_difficulty(dataset_name)
        gt_eq = _stage1_gt_equation(dataset_name)
    elif stage == 2:
        task_group = dataset_name.split("value_")[-1].split("_")[0]
        difficulty = "14d"

    ast_len = float("nan")
    if hasattr(est, "best_model_") and hasattr(est.best_model_, "ast_length"):
        ast_len = float(est.best_model_.ast_length)

    return {
        "suite": "gecco",
        "track": f"stage{stage}",
        "stage": stage,
        "task_group": task_group,
        "difficulty": difficulty,
        "dataset": dataset_name,
        "algorithm": alg_name,
        "seed": seed,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_features": int(X_tr.shape[1]),
        "fit_time_s": fit_s,
        "ast_length": ast_len,
        "simplicity": simplicity_val,
        "symbolic_exact": symbolic_exact,
        "feature_absence_score": feat_absence,
        "property_accuracy": prop_accuracy,
        "r2_train": r2_tr,
        "equation": sym_model,
        "gt_equation": gt_eq,
        "error": error_msg,
        **reg_m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "results_new" / "gecco2022_cache",
        help="Directory holding (or downloading) Zenodo 6842176 srbench_competition_results.zip",
    )
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument(
        "--stages",
        type=str,
        default="0,1",
        help="Comma-separated GECCO 2022 stages to run (default: 0,1; optional: 0,1,2)",
    )
    parser.add_argument(
        "--algorithm-name",
        type=str,
        default=None,
        help="Optional explicit algorithm label (default: <Target>_<time_limit>, e.g. HROCH2_1s)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Output directory for official Zenodo JSON result trees (default: <out.parent>/gecco2022_json)",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    zenodo_root = ensure_zenodo_extracted(args.cache_dir)
    results_dir = args.results_dir or (args.out.parent / "gecco2022_json")
    stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}

    all_tasks: list[dict[str, Any]] = []
    if 0 in stages:
        s0 = discover_stage0_tasks(zenodo_root, smoke=args.smoke)
        print(f"[gecco2022] Stage 0 tasks: {len(s0)}")
        all_tasks.extend(s0)
    if 1 in stages:
        s1 = discover_stage1_tasks(zenodo_root, smoke=args.smoke)
        print(f"[gecco2022] Stage 1 tasks: {len(s1)}")
        all_tasks.extend(s1)
    if 2 in stages:
        s2 = discover_stage2_tasks(zenodo_root, smoke=args.smoke)
        print(f"[gecco2022] Stage 2 tasks: {len(s2)}")
        all_tasks.extend(s2)

    tasks = shard_items(all_tasks, args.shard, args.num_shards)
    print(
        f"[gecco2022] Running {len(tasks)}/{len(all_tasks)} tasks "
        f"(shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})"
    )

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_gecco2022_task)(
            t, zenodo_root, results_dir, time_sec, time_label, extra, args.algorithm_name
        )
        for t in tasks
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
