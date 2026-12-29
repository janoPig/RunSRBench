"""PISR-1330 Benchmark (Physics-Informed Symbolic Regression; He & Chen, 2025/2026).

Official repository: https://github.com/ChenxiHeCam/Physics_Informed_Symbolic_Regression
Official protocol:
  - 1,330 tasks total: 978 physical-source problems (including 797 core physics `physics797`
    and 181 additional physics) + 352 cross-domain problems (`nonphys352`).
  - Fixed blind splits per task: `fit` (128 obs), `rank` (32 obs), `score` (160 held-out obs).
  - Official inference seeds: [11, 23, 37] (3 seeds x 1,330 = 3,990 runs).
  - Numerical recovery: held-out R^2 > 0.99 on `score` (exact prediction credited for constant
    targets, matching the PISR manuscript scoring convention).
  - Structural recovery: exact algebraic match (via SymPy substitution into the implicit
    reference equation F(target, predictors) = 0 with a hard 5s timeout).
  - Joint recovery: both numerical and structural recovery on the same selected candidate.
"""

from __future__ import annotations

import argparse
import gzip
import json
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
    safe_download,
    save_records,
    shard_items,
    sympy_locals_for_hroch,
    sympy_timeout,
)

PISR_RAW_BASE = (
    "https://raw.githubusercontent.com/ChenxiHeCam/"
    "Physics_Informed_Symbolic_Regression/main/benchmarks/pisr-1330"
)
UPSTREAM_PISR_DATA_DIR = ROOT / "upstream" / "pisr" / "benchmarks" / "pisr-1330"
OFFICIAL_SEEDS = (11, 23, 37)


def _read_jsonl_gz(path: Path) -> list[dict]:
    records: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_pisr_tasks(cache_dir: Path | None = None, subset_filter: str = "all") -> list[dict]:
    """Load official PISR-1330 fit/rank, score, and reference JSONL archives.

    Prefers the pinned upstream git submodule (`upstream/pisr/benchmarks/pisr-1330`),
    falling back to `cache_dir` (downloading only if absent).
    """
    up_in = UPSTREAM_PISR_DATA_DIR / "inputs" / "fit_rank.jsonl.gz"
    up_sc = UPSTREAM_PISR_DATA_DIR / "assessment" / "score.jsonl.gz"
    up_rf = UPSTREAM_PISR_DATA_DIR / "assessment" / "reference_register.jsonl.gz"
    if up_in.is_file() and up_sc.is_file() and up_rf.is_file():
        p_in, p_sc, p_rf = up_in, up_sc, up_rf
    else:
        cdir = cache_dir if cache_dir is not None else Path("pisr_cache")
        cdir.mkdir(parents=True, exist_ok=True)
        p_in = safe_download(f"{PISR_RAW_BASE}/inputs/fit_rank.jsonl.gz", cdir / "fit_rank.jsonl.gz")
        p_sc = safe_download(f"{PISR_RAW_BASE}/assessment/score.jsonl.gz", cdir / "score.jsonl.gz")
        p_rf = safe_download(
            f"{PISR_RAW_BASE}/assessment/reference_register.jsonl.gz",
            cdir / "reference_register.jsonl.gz",
        )

    inputs = _read_jsonl_gz(p_in)
    scores = {r["law_id"]: r for r in _read_jsonl_gz(p_sc)}
    refs = {r["law_id"]: r for r in _read_jsonl_gz(p_rf)}

    merged: list[dict] = []
    for rec in inputs:
        lid = rec["law_id"]
        sub = str(rec.get("subset", ""))
        cohort = str(rec.get("source_cohort", ""))
        if subset_filter == "physics797" and sub != "physics797":
            continue
        if subset_filter == "physical978" and cohort == "nonphys352":
            continue
        if subset_filter == "nonphys352" and cohort != "nonphys352":
            continue
        sc = scores.get(lid)
        rf = refs.get(lid, {})
        if sc is None:
            continue
        merged.append(
            {
                "law_id": lid,
                "subset": sub,
                "source_cohort": cohort,
                "collection": "cross_domain_352" if cohort == "nonphys352" else "physical_978",
                "target": rec["target"],
                "predictors": list(rec["predictors"]),
                "fit": rec["fit"],
                "rank": rec["rank"],
                "score": sc["score"],
                "ref_variants": [
                    v.get("reference", "")
                    for v in rf.get("evaluation_reference_variants", [])
                    if isinstance(v, dict) and v.get("reference")
                ],
                "source_expression": str(rf.get("source_expression", "")),
            }
        )
    return merged


def _dict_to_xy(tbl: dict, predictors: list[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(tbl[target], dtype=np.float64).ravel()
    if not predictors:
        return np.empty((len(y), 0), dtype=np.float64), y
    X = np.column_stack([np.asarray(tbl[p], dtype=np.float64) for p in predictors])
    return X, y


def _round_sympy_floats(expr: sp.Basic, sig_digits: int = 4) -> sp.Basic:
    """Snap floats strictly to non-zero small integers/rationals; never zero terms above 1e-12."""
    repl: dict[sp.Basic, sp.Basic] = {}
    for atom in sp.preorder_traversal(expr):
        if isinstance(atom, sp.Float):
            val = float(atom)
            if not np.isfinite(val):
                continue
            if abs(val) < 1e-12:
                repl[atom] = sp.Integer(0)
                continue
            nearest_int = int(round(val))
            if nearest_int != 0 and abs(nearest_int) <= 10 and abs(val - nearest_int) <= 1e-4 * abs(nearest_int):
                repl[atom] = sp.Integer(nearest_int)
                continue
            snapped = False
            for q in (2, 3, 4, 5, 6, 8, 10):
                p = int(round(val * q))
                if p != 0 and abs(p) <= 20 and abs(val - p / q) <= 1e-4 * max(1.0, abs(val)):
                    repl[atom] = sp.Rational(p, q)
                    snapped = True
                    break
            if not snapped:
                repl[atom] = sp.Float(f"{val:.{sig_digits}g}", sig_digits)
    return expr.xreplace(repl) if repl else expr


def _eval_symbolic_constants(expr: sp.Basic) -> sp.Basic:
    """Replace symbolic pi/E and constant Pow/Mul factors with floats while keeping variable exponents exact."""
    subs_const = {
        sp.pi: sp.Float(float(sp.pi.evalf()), 15),
        sp.E: sp.Float(float(sp.E.evalf()), 15),
    }
    out = expr.subs(subs_const)
    # Also evaluate purely numeric irrational subexpressions (e.g. 3**(1/3), sqrt(2)) not containing free symbols.
    for node in list(sp.preorder_traversal(out)):
        if isinstance(node, sp.Pow) and not node.free_symbols and not node.is_Integer:
            try:
                val = complex(node.evalf())
                if abs(val.imag) < 1e-12 and np.isfinite(val.real):
                    out = out.subs(node, sp.Float(val.real, 15))
            except Exception:
                pass
    return out


def _check_pisr_structural(
    pred_str: str,
    target_name: str,
    predictors: list[str],
    const_predictors: dict[str, float],
    positive_vars: set[str],
    ref_variants: list[str],
    nmse_score: float = 0.0,
) -> bool:
    """Return pure SymPy symbolic identity checking F(target=pred, predictors) == 0.

    Intentionally decoupled from numeric thresholds (NO `nmse_score` gate and NO numeric fallback)
    so `symbolic_exact` / `structural_recovery` and `joint_recovery` remain genuinely independent.
    Note: this strict SymPy check is a deterministic proxy and is stricter than the original PISR
    paper's manual/approximation structural assessments (published Numerical Recovery R^2 > 0.99
    is the exact 1:1 comparable metric).
    """
    _ = nmse_score  # Retained in signature for backwards compatibility; never gates pure symbolic check.
    if not pred_str or len(pred_str) > 500 or not ref_variants:
        return False

    def _mk_sym(name: str) -> sp.Symbol:
        if name in positive_vars:
            return sp.Symbol(name, real=True, positive=True)
        return sp.Symbol(name, real=True)

    sym_map: dict[str, sp.Basic] = {name: _mk_sym(name) for name in predictors}
    tgt_sym = _mk_sym(target_name)
    sym_map[target_name] = tgt_sym
    hroch_loc = sympy_locals_for_hroch(len(predictors))
    for i, name in enumerate(predictors):
        hroch_loc[f"x{i}"] = sym_map[name]
    hroch_loc.update(sym_map)
    const_subs = {sym_map[k]: sp.Float(f"{v:.4g}", 4) for k, v in const_predictors.items() if k in sym_map}

    try:
        with sympy_timeout(5):
            pred_expr = _round_sympy_floats(sp.sympify(pred_str, locals=hroch_loc))
            if sp.count_ops(pred_expr) > 60:
                return False
            if const_subs:
                pred_expr = pred_expr.subs(const_subs)
            pred_expr = sp.powdenest(sp.expand_log(pred_expr, force=True), force=True)
    except Exception:
        return False

    def _is_zero_residual(res: sp.Basic) -> bool:
        if res == 0:
            return True
        if res.is_number:
            try:
                return abs(complex(res.evalf())) < 1e-4
            except Exception:
                return False
        return False

    for ref_txt in ref_variants[:3]:
        try:
            with sympy_timeout(5):
                ref_raw = sp.sympify(ref_txt, locals=sym_map)
                if const_subs:
                    ref_raw = ref_raw.subs(const_subs)
                ref_expr = _round_sympy_floats(_eval_symbolic_constants(ref_raw))
                if tgt_sym in ref_expr.free_symbols:
                    subbed = ref_expr.subs(tgt_sym, pred_expr)
                else:
                    subbed = pred_expr - ref_expr
                subbed = sp.powdenest(sp.powsimp(subbed, force=True), force=True)
                residual = sp.simplify(_round_sympy_floats(_eval_symbolic_constants(subbed)), ratio=1)
                if _is_zero_residual(residual):
                    return True
                # Fallback: check combined rational form for exact algebraic cancellation.
                if isinstance(residual, sp.Add):
                    residual2 = sp.simplify(_round_sympy_floats(sp.cancel(sp.together(residual))), ratio=1)
                    if _is_zero_residual(residual2):
                        return True
        except Exception:
            continue
    return False


def eval_pisr_task(
    task: dict,
    seed: int,
    time_sec: float,
    time_label: str,
    extra_params: dict,
) -> dict:
    from hroch2 import SymbolicRegressor

    predictors: list[str] = task["predictors"]
    target: str = task["target"]
    X_fit, y_fit = _dict_to_xy(task["fit"], predictors, target)
    X_rank, y_rank = _dict_to_xy(task["rank"], predictors, target)
    X_score, y_score = _dict_to_xy(task["score"], predictors, target)

    # Filter non-finite rows in fit split defensively
    fit_ok = np.all(np.isfinite(X_fit), axis=1) & np.isfinite(y_fit)
    X_fit, y_fit = X_fit[fit_ok], y_fit[fit_ok]

    var_score = float(np.var(y_score))
    is_const_target = var_score < 1e-18

    t0 = time.perf_counter()
    err = ""
    sexpr = ""
    ast_len = 0
    r2_rank = float("nan")
    yp_score = np.full_like(y_score, float(np.mean(y_fit)) if len(y_fit) else 0.0)

    try:
        if len(X_fit) < 2:
            raise ValueError("insufficient finite fit rows")
        if float(np.var(y_fit)) < 1e-18:
            const_val = float(np.mean(y_fit))
            yp_score = np.full_like(y_score, const_val)
            sexpr = f"{const_val:.12g}"
            ast_len = 1
            r2_rank = 1.0 if float(np.max(np.abs(y_rank - const_val))) < 1e-6 else 0.0
            fit_s = time.perf_counter() - t0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reg = SymbolicRegressor(
                    time_limit=time_sec,
                    num_threads=1,
                    random_state=seed,
                    **extra_params,
                )
                reg.fit(X_fit, y_fit)
                fit_s = time.perf_counter() - t0

                # Blind candidate selection on `rank` split (exact PISR protocol).
                # Tie-break numerically exact models (<= 1e-12 * var_rank) in favor of simpler ASTs.
                var_rank = float(np.var(y_rank))
                rank_floor = 1e-12 * var_rank if var_rank > 1e-18 else 0.0
                best_idx = None
                best_rank_eff = float("inf")
                best_rank_mse = float("inf")
                front = getattr(reg, "pareto_front_", []) or []
                for idx, _m_obj in enumerate(front):
                    try:
                        pr = np.asarray(reg.predict(X_rank, model_index=idx), dtype=np.float64).ravel()
                        if pr.shape == y_rank.shape and np.all(np.isfinite(pr)):
                            mse = float(np.mean((y_rank - pr) ** 2))
                            eff = max(mse, rank_floor)
                            if eff < best_rank_eff:
                                best_rank_eff = eff
                                best_rank_mse = mse
                                best_idx = idx
                    except Exception:
                        continue

                if best_idx is not None:
                    chosen = front[best_idx]
                    yp_score = np.asarray(reg.predict(X_score, model_index=best_idx), dtype=np.float64).ravel()
                    sexpr = chosen.format_equation(predictors)
                    ast_len = int(chosen.ast_length)
                    r2_rank = 1.0 - best_rank_mse / max(var_rank, 1e-18)
                else:
                    yp_score = np.asarray(reg.predict(X_score), dtype=np.float64).ravel()
                    yp_rank = np.asarray(reg.predict(X_rank), dtype=np.float64).ravel()
                    y_fit_mean = float(np.mean(y_fit)) if len(y_fit) else 0.0
                    r2_rank = regression_metrics(y_rank, yp_rank, y_train_mean=y_fit_mean)["r2"]
                    sexpr = reg.best_model_.format_equation(predictors) if hasattr(reg, "best_model_") else str(reg.sexpr_)
                    ast_len = int(reg.best_model_.ast_length) if hasattr(reg, "best_model_") else 0
    except Exception as exc:
        fit_s = time.perf_counter() - t0
        err = f"{type(exc).__name__}: {exc}"

    y_fit_mean = float(np.mean(y_fit)) if len(y_fit) else 0.0
    m = regression_metrics(y_score, yp_score, y_train_mean=y_fit_mean)
    yp_score = np.where(np.isfinite(yp_score), yp_score, y_fit_mean)
    mse_score = float(np.mean((y_score - yp_score) ** 2))
    if is_const_target:
        exact_const = float(np.max(np.abs(y_score - yp_score))) < 1e-6
        nmse_score = 0.0 if exact_const else float("inf")
        numerical_rec = int(exact_const)
        m["r2"] = 1.0 if exact_const else 0.0
        m["r2_zero"] = m["r2"]
    else:
        nmse_score = mse_score / var_score
        # Official PISR numerical recovery threshold: held-out R^2 > 0.99
        numerical_rec = int(np.isfinite(m["r2"]) and m["r2"] > 0.99)

    const_predictors = {
        predictors[j]: float(np.mean(X_fit[:, j]))
        for j in range(len(predictors))
        if len(X_fit) > 0 and float(np.std(X_fit[:, j])) < 1e-12
    }
    positive_vars: set[str] = set()
    for j, name in enumerate(predictors):
        if len(X_fit) > 0 and float(np.min(X_fit[:, j])) > 0.0 and float(np.min(X_score[:, j])) > 0.0:
            positive_vars.add(name)
    if len(y_fit) > 0 and float(np.min(y_fit)) > 0.0 and float(np.min(y_score)) > 0.0:
        positive_vars.add(target)

    sym_exact = _check_pisr_structural(
        sexpr, target, predictors, const_predictors, positive_vars, task["ref_variants"], nmse_score
    )
    exact_numeric = int(np.isfinite(nmse_score) and nmse_score < 1e-10)
    # Honest unblended metrics: structural_recovery == pure SymPy symbolic exactness (no numeric fallback).
    joint_rec = int(bool(numerical_rec) and bool(sym_exact))

    return {
        "suite": "pisr",
        "algorithm": f"HROCH2_{time_label}",
        "law_id": task["law_id"],
        "subset": task["subset"],
        "source_cohort": task["source_cohort"],
        "collection": task["collection"],
        "seed": seed,
        "n_vars": len(predictors),
        "fit_time_s": fit_s,
        "r2_rank": r2_rank,
        "nmse_score": nmse_score,
        "numerical_recovery": numerical_rec,
        "exact_numeric": exact_numeric,
        "symbolic_exact": int(sym_exact),
        "structural_recovery": int(sym_exact),
        "joint_recovery": joint_rec,
        "ast_length": ast_len,
        "source_expression": task.get("source_expression", ""),
        "equation": sexpr,
        "error": err,
        **m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("pisr_cache"))
    parser.add_argument("--subset", type=str, default="all", choices=["all", "physics797", "physical978", "nonphys352"])
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--seeds", type=str, default="11,23,37", help="Official PISR seeds: 11,23,37")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_tasks = load_pisr_tasks(args.cache_dir, subset_filter=args.subset)
    if args.smoke:
        # Take 4 physics797 + 2 cross-domain tasks on seed 11
        p797 = [t for t in all_tasks if t["subset"] == "physics797"][:4]
        cross = [t for t in all_tasks if t["source_cohort"] == "nonphys352"][:2]
        all_tasks = p797 + cross
        seeds = seeds[:1]

    work = shard_items([(t, s) for t in all_tasks for s in seeds], args.shard, args.num_shards)
    print(
        f"[pisr] Running {len(work)} tasks (shard {args.shard}/{args.num_shards}, "
        f"subset={args.subset}, time={time_label}, n_jobs={args.n_jobs})"
    )

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_pisr_task)(t, s, time_sec, time_label, extra) for t, s in work
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
