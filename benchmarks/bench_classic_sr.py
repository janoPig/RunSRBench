"""Classic Symbolic Regression Suite (Nguyen, Nguyen-c, Livermore, Constant, Keijzer, Vladislavleva, Korns, Pagie, Jin).

Self-contained benchmark suite widely used across DSR, uDSR, PySR, Operon, and PiSR papers,
measuring strict symbolic exact recovery, NMSE < 1e-10 numerical recovery, test R2, and AST complexity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    load_extra_params,
    parse_time_limit,
    regression_metrics,
    save_records,
    shard_items,
    sympy_locals_for_hroch,
    sympy_timeout,
)


@dataclass(frozen=True)
class SRProblem:
    family: str
    name: str
    expr_str: str
    n_vars: int
    domain: tuple[tuple[float, float], ...]
    n_train: int = 200
    n_test: int = 200


CLASSIC_PROBLEMS: list[SRProblem] = [
    # --- Nguyen 1..12 ---
    SRProblem("Nguyen", "Nguyen-1", "x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-2", "x0**4 + x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-3", "x0**5 + x0**4 + x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-4", "x0**6 + x0**5 + x0**4 + x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-5", "sin(x0**2)*cos(x0) - 1", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-6", "sin(x0) + sin(x0 + x0**2)", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen", "Nguyen-7", "log(x0 + 1) + log(x0**2 + 1)", 1, ((0.0, 2.0),)),
    SRProblem("Nguyen", "Nguyen-8", "sqrt(x0)", 1, ((0.0, 4.0),)),
    SRProblem("Nguyen", "Nguyen-9", "sin(x0) + sin(x1**2)", 2, ((0.0, 1.0), (0.0, 1.0))),
    SRProblem("Nguyen", "Nguyen-10", "2*sin(x0)*cos(x1)", 2, ((0.0, 1.0), (0.0, 1.0))),
    SRProblem("Nguyen", "Nguyen-11", "x0**x1", 2, ((0.2, 2.0), (0.2, 2.0))),
    SRProblem("Nguyen", "Nguyen-12", "x0**4 - x0**3 + 0.5*x1**2 - x1", 2, ((0.0, 1.0), (0.0, 1.0))),
    # --- Nguyen-c (with non-trivial constants) ---
    SRProblem("Nguyen-c", "Nguyen-1c", "3.39*x0**3 + 2.12*x0**2 + 1.78*x0", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen-c", "Nguyen-5c", "sin(x0**2)*cos(x0) - 0.75", 1, ((-1.0, 1.0),)),
    SRProblem("Nguyen-c", "Nguyen-7c", "log(x0 + 1.4) + log(x0**2 + 1.3)", 1, ((0.0, 2.0),)),
    SRProblem("Nguyen-c", "Nguyen-8c", "sqrt(1.23*x0)", 1, ((0.0, 4.0),)),
    SRProblem("Nguyen-c", "Nguyen-10c", "sin(1.5*x0)*cos(0.5*x1)", 2, ((0.0, 1.0), (0.0, 1.0))),
    # --- Livermore 1..22 ---
    SRProblem("Livermore", "Livermore-1", "1/3 + x0 + sin(x0**2)", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-2", "sin(x0**2)*cos(x0) - 2", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-3", "sin(x0**3)*cos(x0**2) - 1", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-4", "log(x0 + 1) + log(x0**2 + 1) + log(x0)", 1, ((0.1, 2.0),)),
    SRProblem("Livermore", "Livermore-5", "x0**4 - x0**3 + x0**2 - x1", 2, ((0.0, 1.0), (0.0, 1.0))),
    SRProblem("Livermore", "Livermore-6", "4*x0**4 + 3*x0**3 + 2*x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-7", "sinh(x0)", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-8", "cosh(x0)", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-9", "x0**9 + x0**8 + x0**7 + x0**6 + x0**5 + x0**4 + x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-10", "6*sin(x0)*cos(x1)", 2, ((0.0, 1.0), (0.0, 1.0))),
    SRProblem("Livermore", "Livermore-11", "(x0**2 * x1**2) / (x0 + x1)", 2, ((0.5, 2.0), (0.5, 2.0))),
    SRProblem("Livermore", "Livermore-12", "x0**5 / x1**3", 2, ((0.5, 2.0), (0.5, 2.0))),
    SRProblem("Livermore", "Livermore-13", "x0**(1/3)", 1, ((0.1, 4.0),)),
    SRProblem("Livermore", "Livermore-14", "x0**3 + x0**2 + x0 + sin(x0) + sin(x0**2)", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-15", "x0**(1/5)", 1, ((0.1, 4.0),)),
    SRProblem("Livermore", "Livermore-16", "x0**(2/5)", 1, ((0.1, 4.0),)),
    SRProblem("Livermore", "Livermore-17", "4*sin(x0)*cos(x1)", 2, ((0.0, 1.0), (0.0, 1.0))),
    SRProblem("Livermore", "Livermore-18", "sin(x0**2)*cos(x0) - 5", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-19", "x0**5 + x0**4 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-20", "exp(-x0**2)", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-21", "x0**8 + x0**7 + x0**6 + x0**5 + x0**4 + x0**3 + x0**2 + x0", 1, ((-1.0, 1.0),)),
    SRProblem("Livermore", "Livermore-22", "exp(-0.5*x0**2)", 1, ((-1.0, 1.0),)),
    # --- Constant 1..8 (DSO/uDSR constant-fitting stress tests) ---
    SRProblem("Constant", "Constant-1", "3.39*x0**3 + 2.12*x0**2 + 1.78*x0", 1, ((-4.0, 4.0),)),
    SRProblem("Constant", "Constant-2", "sin(x0**2)*cos(x0) - 0.75", 1, ((-4.0, 4.0),)),
    SRProblem("Constant", "Constant-3", "sin(1.5*x0)*cos(0.5*x1)", 2, ((0.1, 4.0), (0.1, 4.0))),
    SRProblem("Constant", "Constant-4", "2.7*x0**x1", 2, ((0.3, 2.0), (0.3, 2.0))),
    SRProblem("Constant", "Constant-5", "sqrt(1.23*x0)", 1, ((0.1, 4.0),)),
    SRProblem("Constant", "Constant-6", "x0**0.426", 1, ((0.1, 4.0),)),
    SRProblem("Constant", "Constant-7", "2*sin(1.3*x0)*cos(x1)", 2, ((-4.0, 4.0), (-4.0, 4.0))),
    SRProblem("Constant", "Constant-8", "log(x0 + 1.4) + log(x0**2 + 1.3)", 1, ((0.1, 4.0),)),
    # --- Classic GP (Keijzer, Vladislavleva, Korns, Pagie, Jin) ---
    SRProblem("ClassicGP", "Keijzer-4", "x0**3*exp(-x0)*cos(x0)*sin(x0)*(sin(x0)**2*cos(x0) - 1)", 1, ((0.0, 10.0),)),
    SRProblem("ClassicGP", "Keijzer-6", "x0*(x0 + 1)/2", 1, ((1.0, 50.0),)),
    SRProblem("ClassicGP", "Keijzer-9", "log(x0 + sqrt(x0**2 + 1))", 1, ((0.0, 10.0),)),
    SRProblem("ClassicGP", "Keijzer-11", "x0*x1 + sin((x0 - 1)*(x1 - 1))", 2, ((-3.0, 3.0), (-3.0, 3.0))),
    SRProblem("ClassicGP", "Keijzer-14", "8.0 / (2.0 + x0**2 + x1**2)", 2, ((-3.0, 3.0), (-3.0, 3.0))),
    SRProblem("ClassicGP", "Pagie-1", "1/(1 + x0**(-4)) + 1/(1 + x1**(-4))", 2, ((0.4, 5.0), (0.4, 5.0))),
    SRProblem("ClassicGP", "Vladislavleva-4", "10.0 / (5.0 + (x0 - 3)**2 + (x1 - 3)**2 + (x2 - 3)**2 + (x3 - 3)**2 + (x4 - 3)**2)", 5, ((0.05, 6.05),) * 5, 500, 500),
    SRProblem("ClassicGP", "Korns-12", "2.0 - 2.1*cos(9.8*x0)*sin(1.3*x4)", 5, ((-5.0, 5.0),) * 5, 500, 500),
    SRProblem("ClassicGP", "Jin-1", "2.5*x0**4 - 1.3*x0**3 + 0.5*x1**2 - 1.7*x1", 2, ((-3.0, 3.0), (-3.0, 3.0))),
    SRProblem("ClassicGP", "Jin-6", "1.35*x0*x1 + 5.5*sin((x0 - 1.0)*(x1 - 1.0))", 2, ((-3.0, 3.0), (-3.0, 3.0))),
]


def sample_problem(prob: SRProblem, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    syms = [sp.Symbol(f"x{i}") for i in range(prob.n_vars)]
    expr = sp.sympify(prob.expr_str, locals={f"x{i}": syms[i] for i in range(prob.n_vars)})
    fn = sp.lambdify(syms, expr, modules=["numpy"])

    def _draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        X = np.column_stack([rng.uniform(lo, hi, size=n) for lo, hi in prob.domain])
        cols = [X[:, i] for i in range(prob.n_vars)]
        y = np.asarray(fn(*cols), dtype=np.float64).ravel()
        return X, y

    X_tr, y_tr = _draw(prob.n_train)
    X_te, y_te = _draw(prob.n_test)
    return X_tr, y_tr, X_te, y_te


def _snap_rational_or_int(val: float, sig_digits: int = 4) -> sp.Basic:
    """Snap floats strictly to non-zero small integers/rationals; never zero terms above 1e-12."""
    if abs(val) < 1e-12:
        return sp.Integer(0)
    nearest = int(round(val))
    if nearest != 0 and abs(nearest) <= 10 and abs(val - nearest) <= 1e-4 * abs(nearest):
        return sp.Integer(nearest)
    for q in (2, 3, 4, 5, 6, 8, 10):
        p = int(round(val * q))
        if p != 0 and abs(p) <= 20 and abs(val - p / q) <= 1e-4 * max(1.0, abs(val)):
            return sp.Rational(p, q)
    return sp.Float(f"{val:.{sig_digits}g}", sig_digits)


def _round_classic_floats(expr: sp.Basic, sig_digits: int = 4) -> sp.Basic:
    repl: dict[sp.Basic, sp.Basic] = {}
    for atom in sp.preorder_traversal(expr):
        if isinstance(atom, sp.Float):
            val = float(atom)
            if not np.isfinite(val):
                continue
            repl[atom] = _snap_rational_or_int(val, sig_digits=sig_digits)
    return expr.xreplace(repl) if repl else expr


def check_symbolic_exact(
    pred_expr_str: str,
    gt_expr_str: str,
    n_vars: int,
    nmse: float,
    positive_vars: set[int] | None = None,
) -> bool:
    """Check strict SymPy symbolic equivalence with hard timeout & anti-bloat guard (NO numeric fallback).

    Never zeros non-trivial small coefficients (e.g. `x + 1e-5*sin(x)` is strictly rejected).
    Accepts exact mathematical identities on verified positive domains (e.g. `exp(y*log(x)) == x**y`
    when `x > 0`, and `pow(x, 0.2) == x**(1/5)`).
    """
    if not np.isfinite(nmse) or nmse > 1e-6:
        return False
    if not pred_expr_str or len(pred_expr_str) > 500:
        return False
    try:
        locals_map = sympy_locals_for_hroch(n_vars)
        if positive_vars:
            for idx in positive_vars:
                if 0 <= idx < n_vars:
                    locals_map[f"x{idx}"] = sp.Symbol(f"x{idx}", real=True, positive=True)
        with sympy_timeout(5):
            gt = sp.sympify(gt_expr_str, locals=locals_map)
            pr = sp.sympify(pred_expr_str, locals=locals_map)
            if sp.count_ops(pr) > 60:
                return False
            gt_r = _round_classic_floats(gt.subs({sp.pi: sp.Float(float(sp.pi.evalf()), 15)}))
            pr_r = _round_classic_floats(pr.subs({sp.pi: sp.Float(float(sp.pi.evalf()), 15)}))
            pr_r = sp.expand_log(pr_r)
            gt_r = sp.expand_log(gt_r)
            diff = sp.simplify(pr_r - gt_r, ratio=1)
            if diff == 0:
                return True
            if diff.is_number and abs(complex(diff)) < 1e-4:
                return True
            # Fallback for expressions containing standalone symbolic E vs numeric 2.7183
            if sp.E in diff.atoms():
                diff_e = sp.simplify(_round_classic_floats(diff.subs({sp.E: sp.Float(float(sp.E.evalf()), 15)})), ratio=1)
                if diff_e == 0 or (diff_e.is_number and abs(complex(diff_e)) < 1e-4):
                    return True
    except Exception:
        return False
    return False


def eval_problem(
    prob: SRProblem,
    seed: int,
    time_sec: float,
    time_label: str,
    extra_params: dict,
) -> dict:
    from hroch2 import SymbolicRegressor

    X_tr, y_tr, X_te, y_te = sample_problem(prob, seed=1000 + seed * 37)
    feat_names = [f"x{i}" for i in range(prob.n_vars)]
    y_tr_mean = float(np.mean(y_tr))
    positive_vars = {i for i, (lo, _hi) in enumerate(prob.domain) if lo > 0.0}

    t0 = time.perf_counter()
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

    m = regression_metrics(y_te, yp_te, y_train_mean=y_tr_mean)
    var_y = float(np.var(y_te))
    yp_clean = np.where(np.isfinite(yp_te), yp_te, y_tr_mean)
    nmse = float(np.mean((y_te - yp_clean) ** 2) / max(var_y, 1e-18))
    sexpr = reg.best_model_.format_equation(feat_names) if hasattr(reg, "best_model_") else str(reg.sexpr_)
    exact = check_symbolic_exact(sexpr, prob.expr_str, prob.n_vars, nmse, positive_vars=positive_vars)

    return {
        "suite": "classic_sr",
        "family": prob.family,
        "dataset": prob.name,
        "algorithm": f"HROCH2_{time_label}",
        "seed": seed,
        "n_vars": prob.n_vars,
        "fit_time_s": fit_s,
        "nmse": nmse,
        "nmse_1e10": int(nmse < 1e-10),
        "exact_recovery": int(exact),
        "ast_length": int(reg.best_model_.ast_length),
        "gt_equation": prob.expr_str,
        "equation": sexpr,
        **m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9", help="10 independent seeds (DSR/uDSR protocol)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probs = CLASSIC_PROBLEMS
    if args.smoke:
        probs = [probs[0], probs[5], probs[17], probs[39], probs[48]]
        seeds = seeds[:1]

    tasks = shard_items([(p, s) for p in probs for s in seeds], args.shard, args.num_shards)
    print(f"[classic_sr] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_problem)(p, s, time_sec, time_label, extra) for p, s in tasks
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
