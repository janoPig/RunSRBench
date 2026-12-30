"""SRBench 2.0 (2025) Benchmark (Aldeia et al., GECCO 2025; arXiv:2505.03977).

Executes the official `upstream/srbench2025/experiment/evaluate_model.py` directly from the
pinned `cavalab/srbench@srbench_2025` submodule under the exact published protocol
(`docs/user_guide.md`):
  - 24 curated PMLB datasets split evenly across two tracks:
      * 12 Black-Box tabular regression datasets (`blackbox`)
      * 12 First-Principles empirical physics & astronomy datasets (`first_principles`)
  - Official 30 independent runs per dataset using SRBench's fixed `SEEDS[:30]`
    from `upstream/srbench2025/experiment/seeds.py` (720 tasks total).
  - Official 75/25 train/test split, `max_train_samples=40000`, `--scale_x --scale_y`
    (`StandardScaler` fitted strictly on training fold; predictions inverse-transformed
    before computing test `r2_test`, `mse_test`, `mae_test`).
  - Official SymPy `model_size` (`symbolic_utils.complexity`) and `simplicity`
    (`metrics/evaluation.py`).
  - Emits both:
      1. Official SRBench 2.0 JSON result trees (`<results-dir>/blackbox/<dataset>/*.json`
         and `<results-dir>/first_principles/<dataset>/*.json`) ready for official collation
         (`postprocessing/scripts/collate_experiments_results.py`), merging with the 25
         published competitor results (`results/{black-box,first-principles}-tuning/results.feather`),
         and executing the official SRBench 2.0 postprocessing notebooks.
      2. Flat summary CSV (`--out`) with untruncated equations for audit & reporting.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from types import ModuleType
from typing import Any
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    load_extra_params,
    parse_time_limit,
    safe_download,
    save_records,
    shard_items,
    sympy_locals_for_hroch,
)

DEFAULT_UPSTREAM_DIR = ROOT / "upstream" / "srbench2025"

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

_EVAL_MOD_CACHE: dict[str, ModuleType] = {}


def load_upstream_seeds(upstream_dir: Path = DEFAULT_UPSTREAM_DIR) -> list[int]:
    """Load official `SEEDS[:30]` from `upstream/srbench2025/experiment/seeds.py` if present."""
    seeds_py = Path(upstream_dir) / "experiment" / "seeds.py"
    if not seeds_py.exists():
        return list(SRBENCH_SEEDS_30)
    ns: dict[str, Any] = {}
    exec(compile(seeds_py.read_text(encoding="utf-8"), str(seeds_py), "exec"), ns)
    seeds = [int(s) for s in ns["SEEDS"][:30]]
    if seeds != SRBENCH_SEEDS_30:
        raise RuntimeError("Upstream experiment/seeds.py diverged from pinned SRBENCH_SEEDS_30")
    return seeds


def _is_valid_gzip_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 32:
        return False
    return path.read_bytes()[:2] == b"\x1f\x8b"


def ensure_dataset_tsv(
    dataset: str,
    pmlb_dir: Path | None,
    fp_cache_dir: Path | None = None,
) -> Path:
    """Locate or download `<dataset>/<dataset>.tsv.gz` on disk for official `read_file.py`."""
    for base in (fp_cache_dir, pmlb_dir):
        if base is None:
            continue
        for local in (
            base / "datasets" / dataset / f"{dataset}.tsv.gz",
            base / dataset / f"{dataset}.tsv.gz",
        ):
            if _is_valid_gzip_file(local):
                return local.resolve()

    cache_root = fp_cache_dir or (pmlb_dir / "datasets" if pmlb_dir is not None else ROOT / ".cache" / "srbench2025_data")
    dst = Path(cache_root) / dataset / f"{dataset}.tsv.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Prefer direct GitHub LFS media URL (serves real gzip bytes, avoids LFS pointer & extra deps)
    urls = [
        f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{dataset}/{dataset}.tsv.gz",
        f"https://github.com/EpistasisLab/pmlb/raw/master/datasets/{dataset}/{dataset}.tsv.gz",
    ]
    for url in urls:
        try:
            safe_download(url, dst, force=True, timeout=90)
            if _is_valid_gzip_file(dst):
                return dst.resolve()
        except Exception:
            continue

    # Fallback via pmlb package if installed
    from pmlb import fetch_data

    df = fetch_data(dataset, return_X_y=False, local_cache_dir=str(cache_root))
    if not _is_valid_gzip_file(dst):
        df.to_csv(dst, sep="\t", index=False, compression="gzip")
    return dst.resolve()


def _install_eco2ai_stub_if_missing() -> None:
    """Provide a no-op stub for optional `eco2ai` when `ecotracker=False`."""
    if "eco2ai" in sys.modules:
        return
    try:
        __import__("eco2ai")
        return
    except ImportError:
        stub = ModuleType("eco2ai")

        class _NoOpTracker:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

        stub.Tracker = _NoOpTracker  # type: ignore[attr-defined]
        sys.modules["eco2ai"] = stub


def load_official_evaluate_model(upstream_dir: Path = DEFAULT_UPSTREAM_DIR) -> ModuleType:
    """Load official `upstream/srbench2025/experiment/evaluate_model.py` with minimal OS/bugfix shims.

    Documented non-mathematical compatibility shims (see BENCHMARK_AUDIT.md):
      1. Optional `eco2ai` no-op stub when `ecotracker=False` and `eco2ai` is not installed.
      2. `metrics/evaluation.py`: add missing `finally: signal.alarm(0)` after `sp.simplify`
         (prevents leaked POSIX alarms from killing subsequent runs) and guard `SIGALRM`
         on Windows or non-main threads.
      3. `evaluate_model.py`: cast `signal.alarm(int(math.ceil(MAXTIME)) + 600)` so fractional
         time limits (e.g. `0.5s`) work cleanly, and guard `SIGALRM` on Windows / non-main threads.
    """
    exp_dir = (Path(upstream_dir) / "experiment").resolve()
    key = str(exp_dir)
    if key in _EVAL_MOD_CACHE:
        return _EVAL_MOD_CACHE[key]

    eval_py = exp_dir / "evaluate_model.py"
    metrics_eval_py = exp_dir / "metrics" / "evaluation.py"
    if not eval_py.exists():
        raise FileNotFoundError(
            f"Official upstream SRBench 2.0 evaluator not found at {eval_py}. "
            "Run: GIT_LFS_SKIP_SMUDGE=1 git submodule update --init upstream/srbench2025"
        )

    _install_eco2ai_stub_if_missing()

    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))

    # Load patched metrics.evaluation first so evaluate_model imports the alarm-safe version
    metrics_pkg = sys.modules.get("metrics")
    if metrics_pkg is None:
        metrics_pkg = ModuleType("metrics")
        metrics_pkg.__path__ = [str(exp_dir / "metrics")]  # type: ignore[attr-defined]
        sys.modules["metrics"] = metrics_pkg

    m_src = metrics_eval_py.read_text(encoding="utf-8")
    # Guard SIGALRM on Windows / non-main threads and always cancel alarm in finally
    alarm_helper = (
        "\nimport threading as _threading\n"
        "def _set_alarm(sec):\n"
        "    if hasattr(signal, 'SIGALRM') and _threading.current_thread() is _threading.main_thread():\n"
        "        signal.signal(signal.SIGALRM, alarm_handler)\n"
        "        signal.alarm(int(sec))\n"
        "def _clear_alarm():\n"
        "    if hasattr(signal, 'SIGALRM') and _threading.current_thread() is _threading.main_thread():\n"
        "        signal.alarm(0)\n"
    )
    m_src = m_src.replace("def alarm_handler(signum, frame):", alarm_helper + "\ndef alarm_handler(signum, frame):", 1)
    m_src = m_src.replace(
        "    signal.signal(signal.SIGALRM, alarm_handler)\n"
        "    signal.alarm(MAXTIME) # maximum time, defined above\n"
        "    try:\n"
        "        sp_model = sp.simplify(sp_model)\n"
        "    except Exception as e:\n"
        "        print('Warning: simplify failed. Msg:',e)\n"
        "        pass",
        "    _set_alarm(MAXTIME)\n"
        "    try:\n"
        "        sp_model = sp.simplify(sp_model)\n"
        "    except Exception as e:\n"
        "        print('Warning: simplify failed. Msg:',e)\n"
        "    finally:\n"
        "        _clear_alarm()",
    )
    m_src = m_src.replace(
        "            signal.signal(signal.SIGALRM, alarm_handler)\n"
        "            signal.alarm(MAXTIME) # maximum time, defined above",
        "            _set_alarm(MAXTIME)",
    )
    m_mod = ModuleType("metrics.evaluation")
    m_mod.__file__ = str(metrics_eval_py)
    exec(compile(m_src, str(metrics_eval_py), "exec"), m_mod.__dict__)
    sys.modules["metrics.evaluation"] = m_mod
    setattr(metrics_pkg, "evaluation", m_mod)

    # Load evaluate_model.py with float-safe / Windows-safe SIGALRM guard
    e_src = eval_py.read_text(encoding="utf-8")
    e_alarm_helper = (
        "\nimport math as _math, threading as _threading\n"
        "def _set_fit_alarm(sec):\n"
        "    if hasattr(signal, 'SIGALRM') and _threading.current_thread() is _threading.main_thread():\n"
        "        signal.signal(signal.SIGALRM, alarm_handler)\n"
        "        signal.alarm(int(_math.ceil(float(sec))))\n"
        "def _clear_fit_alarm():\n"
        "    if hasattr(signal, 'SIGALRM') and _threading.current_thread() is _threading.main_thread():\n"
        "        signal.alarm(0)\n"
    )
    e_src = e_src.replace("def alarm_handler(signum, frame):", e_alarm_helper + "\ndef alarm_handler(signum, frame):", 1)
    e_src = e_src.replace(
        "    signal.signal(signal.SIGALRM, alarm_handler)\n"
        "    signal.alarm(MAXTIME + 600) # maximum time with some extra juice for finishing up",
        "    _set_fit_alarm(MAXTIME + 600)",
    )
    e_src = e_src.replace("        signal.alarm(0)  # Cancel the alarm", "        _clear_fit_alarm()")

    e_mod = ModuleType("srbench2025_official_evaluate_model")
    e_mod.__file__ = str(eval_py)
    exec(compile(e_src, str(eval_py), "exec"), e_mod.__dict__)
    _EVAL_MOD_CACHE[key] = e_mod
    return e_mod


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
    """Convert fitted target estimator to a SymPy-compatible expression with exact feature names."""
    loc = sympy_locals_for_hroch(0)
    for fname in feature_names:
        loc[fname] = sp.Symbol(fname)

    raw_eq: str | None = None
    if hasattr(est, "best_model_") and hasattr(est.best_model_, "format_equation"):
        raw_eq = str(est.best_model_.format_equation(feature_names))
    elif hasattr(est, "sexpr_"):
        raw_eq = str(est.sexpr_)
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
        raw_eq = re.sub(
            r"\bx(\d+)\b",
            lambda m: feature_names[int(m.group(1))]
            if int(m.group(1)) < len(feature_names)
            else m.group(0),
            raw_eq,
        )
    else:
        raw_eq = "0"

    try:
        expr = sp.parse_expr(raw_eq, local_dict=loc)
        return str(expr)
    except Exception:
        return raw_eq


class _SRBench2025TargetAdapter(BaseEstimator, RegressorMixin):
    """Thin scikit-learn adapter passing finite float64 arrays to the target SR estimator."""

    def __init__(self, inner: Any, time_limit: float = 1.0, random_state: int = 42) -> None:
        self.inner = inner
        self.time_limit = float(time_limit)
        self.random_state = int(random_state)
        self.y_fill_: float = 0.0
        self.last_feature_names_: list[str] = []

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        if hasattr(self.inner, "get_params"):
            try:
                return dict(self.inner.get_params(deep=deep))
            except Exception:
                pass
        return {"time_limit": self.time_limit, "random_state": self.random_state}

    def set_params(self, **params: Any) -> _SRBench2025TargetAdapter:
        if "time_limit" in params:
            self.time_limit = float(params["time_limit"])
        if "random_state" in params:
            self.random_state = int(params["random_state"])
        if hasattr(self.inner, "set_params"):
            self.inner.set_params(**params)
        return self

    def fit(self, X: Any, y: Any) -> _SRBench2025TargetAdapter:
        if hasattr(self.inner, "time_limit"):
            self.inner.time_limit = self.time_limit
        elif hasattr(self.inner, "max_time"):
            self.inner.max_time = int(max(1, round(self.time_limit)))
        if hasattr(self.inner, "random_state"):
            self.inner.random_state = self.random_state
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self.y_fill_ = float(np.nanmean(y_arr)) if len(y_arr) and np.any(np.isfinite(y_arr)) else 0.0
        self.inner.fit(X_arr, y_arr)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        yp = np.asarray(self.inner.predict(X_arr), dtype=np.float64).ravel()
        return np.where(np.isfinite(yp), yp, self.y_fill_)


def _make_algorithm_adapter_module(upstream_dir: Path) -> ModuleType:
    """Build the SRBench 2.0 `algorithm` interface module (`model`, `complexity`) for `evaluate_model`."""
    exp_dir = (Path(upstream_dir) / "experiment").resolve()
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    import symbolic_utils

    mod = ModuleType("srbench2025_target_algorithm")

    def model(est: Any, X: pd.DataFrame | None = None) -> str:
        inner = est.inner if isinstance(est, _SRBench2025TargetAdapter) else est
        if X is not None and hasattr(X, "columns"):
            fnames = [str(c) for c in X.columns]
            if isinstance(est, _SRBench2025TargetAdapter):
                est.last_feature_names_ = fnames
        elif isinstance(est, _SRBench2025TargetAdapter) and est.last_feature_names_:
            fnames = est.last_feature_names_
        else:
            fnames = []
        return extract_sympy_model_str(inner, fnames)

    def complexity(est: Any) -> int:
        # Fallback used by evaluate_model.py ONLY when get_sympy_model returns -1
        # (e.g., if read_file cleaned '.' -> '_' in column names while raw TSV kept '.').
        fnames = est.last_feature_names_ if isinstance(est, _SRBench2025TargetAdapter) else []
        s = model(est, None)
        loc = sympy_locals_for_hroch(len(fnames))
        for fn in fnames:
            loc[fn] = sp.Symbol(fn)
        try:
            expr = symbolic_utils.round_floats(sp.parse_expr(s.replace("pi", "3.1415926535"), local_dict=loc))
            return int(symbolic_utils.complexity(expr))
        except Exception:
            return -1

    mod.model = model  # type: ignore[attr-defined]
    mod.complexity = complexity  # type: ignore[attr-defined]
    return mod


def eval_srbench2025_task(
    track: str,
    dataset: str,
    seed: int,
    upstream_dir: Path,
    pmlb_dir: Path | None,
    fp_cache_dir: Path | None,
    results_dir: Path,
    time_sec: float,
    time_label: str,
    max_train: int,
    extra_params: dict[str, Any],
    algorithm_name: str | None = None,
) -> dict[str, Any]:
    """Run a single (track, dataset, seed) task via official `evaluate_model.py`."""
    tsv_path = ensure_dataset_tsv(dataset, pmlb_dir, fp_cache_dir=fp_cache_dir)
    eval_mod = load_official_evaluate_model(upstream_dir)
    alg_mod = _make_algorithm_adapter_module(upstream_dir)
    alg_name, inner_est = build_target_estimator(
        time_sec=time_sec,
        time_label=time_label,
        seed=seed,
        extra_params=extra_params,
        algorithm_name=algorithm_name,
    )
    adapter = _SRBench2025TargetAdapter(inner_est, time_limit=time_sec, random_state=seed)

    track_dir_name = "blackbox" if track == "blackbox" else "first_principles"
    ds_results_dir = Path(results_dir) / track_dir_name / dataset
    ds_results_dir.mkdir(parents=True, exist_ok=True)

    # Pass POSIX-formatted path so upstream `dataset.split('/')[-1].split('.')[0]` works on Windows too.
    dataset_arg = tsv_path.resolve().as_posix()

    err = ""
    json_path: Path | None = None
    payload: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()):
                saved = eval_mod.evaluate_model(
                    dataset=dataset_arg,
                    results_path=ds_results_dir.resolve().as_posix(),
                    random_state=int(seed),
                    est_name=alg_name,
                    est=adapter,
                    model=alg_mod.model,
                    algorithm=alg_mod,
                    ecotracker=False,
                    test=False,
                    target_noise=0.0,
                    feature_noise=0.0,
                    use_tuned=False,
                    fit_time_limit=float(time_sec),
                    sym_data=False,
                    save_pop=False,
                    max_train_samples=int(max_train),
                    scale_x=True,
                    scale_y=True,
                    use_dataframe=False,
                )
        json_path = Path(saved)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    elapsed = float(payload.get("time_time", time.perf_counter() - t0))
    r2_test = float(payload.get("r2_test", float("nan")))
    mse_test = float(payload.get("mse_test", float("nan")))
    mae_test = float(payload.get("mae_test", float("nan")))
    r2_zero = max(0.0, r2_test) if math.isfinite(r2_test) else 0.0
    rmse = math.sqrt(max(mse_test, 0.0)) if math.isfinite(mse_test) else float("nan")
    nmse = float(1.0 - r2_test) if math.isfinite(r2_test) else float("nan")
    model_size = int(payload.get("model_size", -1)) if payload.get("model_size") is not None else -1
    simplicity_val = float(payload.get("simplicity", float("nan"))) if payload.get("simplicity") is not None else float("nan")
    ast_len = int(inner_est.best_model_.ast_length) if hasattr(inner_est, "best_model_") and hasattr(inner_est.best_model_, "ast_length") else max(model_size, 0)
    equation = str(payload.get("symbolic_model", ""))

    return {
        "suite": "srbench2025",
        "track": track,
        "dataset": dataset,
        "algorithm": alg_name,
        "seed": int(seed),
        "fit_time_s": elapsed,
        "r2": r2_test,
        "r2_test": r2_test,
        "r2_zero": r2_zero,
        "r2_zero_test": r2_zero,
        "mse_test": mse_test,
        "rmse": rmse,
        "mae": mae_test,
        "mae_test": mae_test,
        "nmse": nmse,
        "model_size": model_size,
        "ast_length": ast_len,
        "simplicity": simplicity_val,
        "complexity_function": str(payload.get("complexity_function", "")),
        "equation": equation,
        "json_file": str(json_path.relative_to(results_dir)) if json_path and json_path.exists() else "",
        "error": err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--pmlb-dir", type=Path, default=None)
    parser.add_argument("--fp-cache-dir", type=Path, default=None, help="Cache dir for SRBench 2025 PMLB datasets")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--n-seeds", type=int, default=30, help="Number of official SRBench seeds (default: 30)")
    parser.add_argument(
        "--max-train",
        type=int,
        default=40000,
        help="Official SRBench 2.0 max training samples (docs/user_guide.md: -max_samples 40000)",
    )
    parser.add_argument("--algorithm-name", type=str, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prefetch-only", action="store_true", help="Prefetch all 24 SRBench 2025 TSV files and exit")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Output root for official evaluate_model.py JSON trees (default: <out.parent>/srbench2025_json)",
    )
    args = parser.parse_args()

    datasets = (
        [("blackbox", d) for d in SRBENCH2025_BLACKBOX]
        + [("first_principles", d) for d in SRBENCH2025_FIRST_PRINCIPLES]
    )

    if args.prefetch_only:
        if args.fp_cache_dir is not None:
            args.fp_cache_dir.mkdir(parents=True, exist_ok=True)
        for _trk, ds in datasets:
            p = ensure_dataset_tsv(ds, args.pmlb_dir, fp_cache_dir=args.fp_cache_dir)
            df = pd.read_csv(p, sep="\t", compression="gzip")
            print(f"[srbench2025] Prefetched {ds}: shape={df.shape} -> {p}")
        return 0

    if args.out is None:
        parser.error("--out is required unless --prefetch-only is specified")

    results_dir = args.results_dir or (args.out.parent / "srbench2025_json")
    results_dir.mkdir(parents=True, exist_ok=True)

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    all_seeds = load_upstream_seeds(args.upstream_dir)
    seeds = all_seeds[: max(1, min(args.n_seeds, len(all_seeds)))]
    if args.smoke:
        datasets = [
            ("blackbox", SRBENCH2025_BLACKBOX[0]),
            ("blackbox", SRBENCH2025_BLACKBOX[4]),
            ("first_principles", SRBENCH2025_FIRST_PRINCIPLES[0]),
            ("first_principles", SRBENCH2025_FIRST_PRINCIPLES[6]),
        ]
        seeds = seeds[:1]

    work = shard_items([(trk, ds, s) for trk, ds in datasets for s in seeds], args.shard, args.num_shards)
    print(
        f"[srbench2025] Running {len(work)} official evaluate_model.py tasks "
        f"(shard {args.shard}/{args.num_shards}, n_seeds={len(seeds)}, time={time_label}, "
        f"max_train={args.max_train}, scale_x=True, scale_y=True, n_jobs={args.n_jobs})"
    )

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_srbench2025_task)(
            trk,
            ds,
            s,
            args.upstream_dir,
            args.pmlb_dir,
            args.fp_cache_dir,
            results_dir,
            time_sec,
            time_label,
            args.max_train,
            extra,
            args.algorithm_name,
        )
        for trk, ds, s in work
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
