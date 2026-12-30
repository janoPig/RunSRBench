"""Hardware-Friendly Function Approximation Benchmark (L_inf max_error + op_weights)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import load_extra_params, parse_time_limit, regression_metrics, save_records, shard_items


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _erf(x: np.ndarray) -> np.ndarray:
    # Lazily import scipy.special.erf inside a plain function instead of binding
    # the C ufunc in __main__: numpy/scipy ufuncs reduce by bare name, causing
    # cloudpickle/loky workers to fail with AttributeError on popen_loky_posix.
    from scipy.special import erf

    return np.asarray(erf(x), dtype=np.float64)


FUNCTIONS = [
    ("sin_0_pi2", 0.0, math.pi / 2.0, np.sin),
    ("cos_0_pi2", 0.0, math.pi / 2.0, np.cos),
    ("exp_m1_1", -1.0, 1.0, np.exp),
    ("log_1_e", 1.0, math.e, np.log),
    ("sqrt_05_2", 0.5, 2.0, np.sqrt),
    ("cbrt_05_2", 0.5, 2.0, np.cbrt),
    ("tanh_m2_2", -2.0, 2.0, np.tanh),
    ("atan_m1_1", -1.0, 1.0, np.arctan),
    ("sigmoid_m4_4", -4.0, 4.0, _sigmoid),
    ("erf_m2_2", -2.0, 2.0, _erf),
]
FUNC_MAP = {name: fn for name, _, _, fn in FUNCTIONS}

PROFILES = [
    (
        "poly_fast",
        "add,sub,mul,square,cube",
        {"add": 1.0, "sub": 1.0, "mul": 1.0, "square": 1.0, "cube": 2.0},
    ),
    (
        "rational_hw",
        "add,sub,mul,div,square,cube",
        {"add": 1.0, "sub": 1.0, "mul": 1.0, "square": 1.0, "cube": 2.0, "div": 4.0},
    ),
]


def eval_approx_task(
    fname: str,
    lo: float,
    hi: float,
    prof_name: str,
    ops_str: str,
    op_w: dict[str, float],
    time_sec: float,
    time_label: str,
    seed: int,
    extra_params: dict,
) -> dict:
    from hroch2 import SymbolicRegressor

    fn = FUNC_MAP[fname]
    x_tr = np.linspace(lo, hi, 128).reshape(-1, 1)
    y_tr = np.asarray(fn(x_tr[:, 0]), dtype=np.float64)
    x_te = np.linspace(lo, hi, 1024).reshape(-1, 1)
    y_te = np.asarray(fn(x_te[:, 0]), dtype=np.float64)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = SymbolicRegressor(
            time_limit=time_sec,
            num_threads=1,
            operations=ops_str,
            op_weights=op_w,
            complexity_mode="ast",
            loss="max_error",
            random_state=seed,
            **extra_params,
        )
        reg.fit(x_tr, y_tr)
        fit_s = time.perf_counter() - t0
        yp_te = reg.predict(x_te)

    m = regression_metrics(y_te, yp_te, y_train_mean=float(np.mean(y_tr)))
    return {
        "suite": "approx",
        "algorithm": f"HROCH2_{time_label}",
        "function": fname,
        "domain": f"[{lo:.3g}, {hi:.3g}]",
        "profile": prof_name,
        "fit_time_s": fit_s,
        "weighted_cost": float(reg.best_model_.complexity),
        "ast_length": int(reg.best_model_.ast_length),
        "pareto_count": len(reg.pareto_front_),
        "equation": str(reg.equation_),
        **m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit", type=str, default="2s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    funcs = FUNCTIONS[:3] if args.smoke else FUNCTIONS
    tasks = shard_items(
        [
            (fname, lo, hi, prof_name, ops_str, op_w)
            for fname, lo, hi, _ in funcs
            for prof_name, ops_str, op_w in PROFILES
        ],
        args.shard,
        args.num_shards,
    )
    print(f"[approx] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")
    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_approx_task)(
            fname, lo, hi, prof_name, ops_str, op_w, time_sec, time_label, args.seed, extra
        )
        for fname, lo, hi, prof_name, ops_str, op_w in tasks
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
