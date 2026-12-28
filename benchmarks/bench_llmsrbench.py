"""LLM-SRBench Scientific Equation Discovery Benchmark (Shojaee et al., ICML 2025 Oral).

Evaluates HROCH2 across the 239 scientific equation discovery problems of nnheui/llm-srbench
(lsr_transform + lsr_synth_{bio_pop_growth, chem_react, matsci, phys_osc}), measuring
in-domain (ID) and out-of-distribution (OOD) R2/NMSE, Acc@0.1 (NMSE < 0.1), and AST complexity.

Official storage format in nnheui/llm-srbench (verified against deep-symbolic-mathematics/llm-srbench):
  - Metadata tables: `data/{split}-00000-of-00001.parquet` (columns: name, expression, symbols, ...)
  - Numerical sample arrays: `lsr_bench_data.hdf5`
      * `/lsr_transform/{name}` -> datasets `train`, `test` (optional `ood_test`)
      * `/lsr_synth/{domain}/{name}` -> datasets `train_data`, `id_test_data`, `ood_test_data`
      * In every 2D array, column 0 is target y and columns 1.. are inputs X.

Note: nnheui/llm-srbench is gated on Hugging Face (`gated: auto`). Accept terms at
https://huggingface.co/datasets/nnheui/llm-srbench and set HF_TOKEN in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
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

# Import official upstream metric function from pinned submodule upstream/llm-srbench/bench/pipelines.py.
UPSTREAM_LLMSR_DIR = ROOT / "upstream" / "llm-srbench"
_UPSTREAM_METRICS_FN = None
if (UPSTREAM_LLMSR_DIR / "bench" / "pipelines.py").is_file():
    if str(UPSTREAM_LLMSR_DIR) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_LLMSR_DIR))
    try:
        from bench.pipelines import compute_output_base_metrics as _UPSTREAM_METRICS_FN
    except Exception:
        _UPSTREAM_METRICS_FN = None


def compute_llmsr_base_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Compute official LLM-SRBench base metrics via upstream/llm-srbench/bench/pipelines.py."""
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    if _UPSTREAM_METRICS_FN is not None:
        # Upstream compute_output_base_metrics filters NaNs; map +/-inf to NaN first so it never overflows.
        yp_safe = np.where(np.isfinite(yp), yp, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = _UPSTREAM_METRICS_FN(yp_safe, yt)
        return {k: float(v) for k, v in raw.items()}
    # Fallback only when upstream/llm-srbench submodule is not checked out.
    ok = np.isfinite(yp) & np.isfinite(yt)
    if not np.any(ok):
        return {"mse": float("nan"), "nmse": float("nan"), "r2": float("nan"), "kdt": float("nan"), "mape": float("nan"), "num_valid_points": 0.0}
    yp_ok, yt_ok = yp[ok], yt[ok]
    mse = float(np.mean((yt_ok - yp_ok) ** 2))
    var = float(np.var(yt_ok))
    nmse = mse / var if var > 0.0 else float("nan")
    r2 = 1.0 - nmse if np.isfinite(nmse) else float("nan")
    return {"mse": mse, "nmse": nmse, "r2": r2, "kdt": float("nan"), "mape": float("nan"), "num_valid_points": float(len(yp_ok))}

REPO_ID = "nnheui/llm-srbench"
LLMSR_SPLITS = (
    "lsr_transform",
    "lsr_synth_bio_pop_growth",
    "lsr_synth_chem_react",
    "lsr_synth_matsci",
    "lsr_synth_phys_osc",
)


def _split_to_hdf5_prefix(split_name: str) -> str:
    if split_name == "lsr_transform":
        return "/lsr_transform"
    if split_name.startswith("lsr_synth_"):
        domain = split_name[len("lsr_synth_") :]
        return f"/lsr_synth/{domain}"
    return f"/{split_name}"


def _extract_xy(arr_obj: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert an LLM-SRBench 2D sample array (col 0 = target y, cols 1.. = inputs X) into (X, y)."""
    if arr_obj is None:
        return None
    arr = np.asarray(arr_obj, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] >= 1:
        return arr[:, 1:], arr[:, 0]
    return None


def _resolve_hf_token() -> str | None:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return tok or None


def prefetch_llmsrbench_files(cache_dir: Path, splits: list[str]) -> tuple[Path, dict[str, Path]]:
    """Download `lsr_bench_data.hdf5` and split metadata parquets into `cache_dir` (or reuse cached copies)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    h5_local = cache_dir / "lsr_bench_data.hdf5"
    parquet_paths: dict[str, Path] = {}

    missing_files: list[str] = []
    if not h5_local.is_file() or h5_local.stat().st_size == 0:
        missing_files.append("lsr_bench_data.hdf5")
    for split_name in splits:
        rel = f"data/{split_name}-00000-of-00001.parquet"
        p = cache_dir / rel
        parquet_paths[split_name] = p
        if not p.is_file() or p.stat().st_size == 0:
            missing_files.append(rel)

    if not missing_files:
        return h5_local, parquet_paths

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(f"'huggingface_hub' package is required to download {REPO_ID}: {exc}") from exc

    token = _resolve_hf_token()
    for rel in missing_files:
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                repo_type="dataset",
                token=token,
                local_dir=str(cache_dir),
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("gated", "authenticated", "401", "403", "restricted", "access")):
                raise RuntimeError(
                    f"Cannot download '{rel}' from gated Hugging Face dataset '{REPO_ID}'. "
                    f"Accept dataset terms at https://huggingface.co/datasets/{REPO_ID} and configure "
                    f"a valid HF_TOKEN secret/environment variable. Original error: {exc}"
                ) from exc
            raise RuntimeError(f"Failed to download '{rel}' from Hugging Face '{REPO_ID}': {exc}") from exc

    return h5_local, parquet_paths


def load_llmsrbench_problems(cache_dir: Path, splits: list[str], smoke: bool) -> list[dict]:
    """Load LLM-SRBench problems by joining metadata parquet rows with `lsr_bench_data.hdf5` arrays."""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(f"'h5py' package is required to read lsr_bench_data.hdf5: {exc}") from exc

    h5_path, parquet_paths = prefetch_llmsrbench_files(cache_dir, splits)
    problems: list[dict] = []

    with h5py.File(h5_path, "r") as h5f:
        for split_name in splits:
            pq_path = parquet_paths[split_name]
            df_meta = pd.read_parquet(pq_path)
            h5_prefix = _split_to_hdf5_prefix(split_name)

            limit = 2 if smoke else len(df_meta)
            loaded_in_split = 0
            for idx in range(min(limit, len(df_meta))):
                row = df_meta.iloc[idx]
                name = str(row.get("name", f"{split_name}_{idx}"))
                grp_path = f"{h5_prefix}/{name}"
                if grp_path not in h5f:
                    print(f"[llmsrbench] WARNING: HDF5 group '{grp_path}' not found in {h5_path.name}; skipping.")
                    continue

                grp = h5f[grp_path]
                raw_tr = grp["train_data"][...] if "train_data" in grp else (grp["train"][...] if "train" in grp else None)
                raw_id = grp["id_test_data"][...] if "id_test_data" in grp else (grp["test"][...] if "test" in grp else None)
                raw_ood = (
                    grp["ood_test_data"][...]
                    if "ood_test_data" in grp
                    else (grp["ood_test"][...] if "ood_test" in grp else None)
                )

                tr = _extract_xy(raw_tr)
                te_id = _extract_xy(raw_id)
                te_ood = _extract_xy(raw_ood)
                if tr is None or te_id is None:
                    print(f"[llmsrbench] WARNING: Missing train/test arrays in '{grp_path}'; skipping.")
                    continue

                X_tr, y_tr = tr
                X_id, y_id = te_id
                X_ood, y_ood = te_ood if te_ood is not None else (None, None)

                syms_val = row.get("symbols", [])
                symbols = [str(s) for s in list(syms_val)] if syms_val is not None else []
                gt_eq = str(row.get("expression", row.get("equation", "")))

                problems.append(
                    {
                        "split": split_name,
                        "name": name,
                        "symbols": symbols,
                        "gt_equation": gt_eq,
                        "X_tr": X_tr,
                        "y_tr": y_tr,
                        "X_id": X_id,
                        "y_id": y_id,
                        "X_ood": X_ood,
                        "y_ood": y_ood,
                    }
                )
                loaded_in_split += 1

            print(f"[llmsrbench] Loaded {loaded_in_split} problems from {split_name} ({h5_prefix})")

    if not problems:
        raise RuntimeError(
            f"Loaded 0 problems from {REPO_ID} (splits={splits}). "
            f"Check HDF5 layout in {h5_path}."
        )
    return problems


def make_synthetic_llmsr_fallback() -> list[dict]:
    """Compact offline scientific ODE/law fallback ONLY when --allow-synthetic-fallback is explicitly passed."""
    rng = np.random.default_rng(2025)
    out = []

    P_tr = rng.uniform(0.1, 4.0, size=(300, 1))
    T_tr = rng.uniform(0.5, 2.0, size=(300, 1))
    X_tr = np.hstack([P_tr, T_tr])
    f_bio = lambda A: 0.8 * A[:, 0] * (1.0 - A[:, 0] / 5.0) * np.exp(-0.2 * A[:, 1])
    X_id = np.hstack([rng.uniform(0.1, 4.0, size=(100, 1)), rng.uniform(0.5, 2.0, size=(100, 1))])
    X_ood = np.hstack([rng.uniform(4.0, 6.0, size=(100, 1)), rng.uniform(2.0, 3.0, size=(100, 1))])
    out.append(
        {
            "split": "lsr_synth_bio_pop_growth",
            "name": "synth_bio_logistic_temp",
            "symbols": ["dP_dt", "P", "T"],
            "gt_equation": "0.8*P*(1 - P/5)*exp(-0.2*T)",
            "X_tr": X_tr,
            "y_tr": f_bio(X_tr),
            "X_id": X_id,
            "y_id": f_bio(X_id),
            "X_ood": X_ood,
            "y_ood": f_bio(X_ood),
        }
    )

    X_tr = rng.uniform(-2.0, 2.0, size=(300, 2))
    X_id = rng.uniform(-2.0, 2.0, size=(100, 2))
    X_ood = rng.uniform(2.0, 3.5, size=(100, 2))
    f_osc = lambda A: -1.5 * A[:, 0] - 0.4 * A[:, 0] ** 3 - 0.3 * A[:, 1]
    out.append(
        {
            "split": "lsr_synth_phys_osc",
            "name": "synth_duffing_oscillator",
            "symbols": ["a", "x", "v"],
            "gt_equation": "-1.5*x - 0.4*x**3 - 0.3*v",
            "X_tr": X_tr,
            "y_tr": f_osc(X_tr),
            "X_id": X_id,
            "y_id": f_osc(X_id),
            "X_ood": X_ood,
            "y_ood": f_osc(X_ood),
        }
    )
    return out


def _acc_tau(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> int:
    """Official LLM-SRBench Acc_tau: 1 if max_i |(y_hat_i - y_i) / y_i| <= tau."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) == 0 or not np.all(np.isfinite(yp)):
        return 0
    abs_y = np.abs(yt)
    rel_err = np.where(abs_y > 1e-12, np.abs(yp - yt) / np.maximum(abs_y, 1e-12), np.abs(yp - yt))
    return int(np.isfinite(rel_err).all() and float(np.max(rel_err)) <= tau)


_MATH_FUNC_NAMES = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "log",
        "ln",
        "log10",
        "log2",
        "sqrt",
        "cbrt",
        "abs",
        "Abs",
        "square",
        "cube",
        "pow",
        "powabs",
        "min",
        "max",
        "floor",
        "ceil",
        "sigmoid",
        "gauss",
        "softplus",
        "inv",
        "minv",
        "aq",
        "pdiv",
        "plog",
        "psqrt",
        "sq",
        "sq2",
    }
)


def _clean_llmsr_gt(gt_str: str) -> str:
    """Normalize nnheui/llm-srbench GT expression syntax for SymPy parsing."""
    s = gt_str.split("=", 1)[-1].strip().replace("^", "**")

    # Strip "(t)" from time-dependent state variables like P(t), A(t), x(t), v(t),
    # while preserving real math calls like sin(t), cos(t), exp(t).
    def _strip_t(match: re.Match) -> str:
        name = match.group(1)
        return match.group(0) if name in _MATH_FUNC_NAMES else name

    s = re.sub(r"\b([A-Za-z][A-Za-z0-9_]*)\(t\)", _strip_t, s)
    # Strip parameter tags glued to numeric literals in chem_react (e.g. 0.911238_s -> 0.911238).
    s = re.sub(r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)_[A-Za-z0-9]+\b", r"\1", s)
    return s


def _round_sympy_floats(expr: sp.Basic, sig_digits: int = 4) -> sp.Basic:
    """Round floating-point constants to `sig_digits` significant digits (snapping near-integers/simple rationals)."""
    repl: dict[sp.Basic, sp.Basic] = {}
    simple_rats = (
        (0.5, sp.Rational(1, 2)),
        (-0.5, sp.Rational(-1, 2)),
        (0.25, sp.Rational(1, 4)),
        (-0.25, sp.Rational(-1, 4)),
        (1.0 / 3.0, sp.Rational(1, 3)),
        (-1.0 / 3.0, sp.Rational(-1, 3)),
    )
    for atom in sp.preorder_traversal(expr):
        if isinstance(atom, sp.Float):
            val = float(atom)
            if not np.isfinite(val):
                continue
            if abs(val) < 1e-12:
                repl[atom] = sp.Integer(0)
                continue
            nearest = round(val)
            if abs(nearest) <= 10 and abs(val - nearest) <= 1e-4 * max(1.0, abs(nearest)):
                repl[atom] = sp.Integer(int(nearest))
                continue
            snapped = False
            for target_val, rat in simple_rats:
                if abs(val - target_val) <= 1e-4:
                    repl[atom] = rat
                    snapped = True
                    break
            if not snapped:
                repl[atom] = sp.Float(f"{val:.{sig_digits}g}", sig_digits)
    return expr.xreplace(repl) if repl else expr


def _eval_symbolic_constants(expr: sp.Basic) -> sp.Basic:
    """Evaluate symbolic numeric constants (pi, E, constant irrational powers) without converting variable exponents."""
    out = expr.subs({
        sp.pi: sp.Float(float(sp.pi.evalf()), 15),
        sp.E: sp.Float(float(sp.E.evalf()), 15),
    })
    for node in list(sp.preorder_traversal(out)):
        if isinstance(node, sp.Pow) and not node.free_symbols and not node.is_Integer:
            try:
                val = complex(node.evalf())
                if abs(val.imag) < 1e-12 and np.isfinite(val.real):
                    out = out.subs(node, sp.Float(val.real, 15))
            except Exception:
                pass
    return out


def _normalize_for_equiv(expr: sp.Basic) -> sp.Basic:
    """Apply exact algebraic normalizations (1/exp(u) -> exp(-u), Abs(u**(1/3)) -> Abs(u)**(1/3), log/pow simplification)."""
    def _rew(node: sp.Basic) -> sp.Basic:
        if not node.args:
            return node
        args = tuple(_rew(a) for a in node.args)
        rebuilt = node.func(*args)
        # 1 / exp(u) == exp(-u)
        if isinstance(rebuilt, sp.Pow) and isinstance(rebuilt.args[0], sp.exp):
            return sp.exp(rebuilt.args[0].args[0] * rebuilt.args[1])
        # Abs(u**r) == Abs(u)**r for real u and rational r
        if isinstance(rebuilt, sp.Abs) and isinstance(rebuilt.args[0], sp.Pow):
            base, exp = rebuilt.args[0].args
            if exp.is_real:
                return sp.Pow(sp.Abs(base), exp)
        # sin(-u) -> -sin(u) so -sin(log(1/(A+1))) matches +sin(log(A+1))
        if isinstance(rebuilt, sp.log):
            arg_c = sp.cancel(rebuilt.args[0])
            return sp.expand_log(sp.log(arg_c), force=True)
        return rebuilt

    out = _rew(expr)
    out = sp.powdenest(sp.expand_log(out, force=True), force=True)
    return out


def _skeletonize_expr(expr: sp.Basic, var_names: set[str]) -> sp.Basic:
    """Replace numeric constants and non-feature parameter symbols (e.g. beta, omega0, c0) with C."""
    c_sym = sp.Symbol("C")
    known_exps = (
        (-2.0, sp.Integer(-2)),
        (-1.0, sp.Integer(-1)),
        (2.0, sp.Integer(2)),
        (3.0, sp.Integer(3)),
        (0.5, sp.Rational(1, 2)),
        (-0.5, sp.Rational(-1, 2)),
        (1.0 / 3.0, sp.Rational(1, 3)),
        (-1.0 / 3.0, sp.Rational(-1, 3)),
        (0.25, sp.Rational(1, 4)),
        (-0.25, sp.Rational(-1, 4)),
    )

    def _rec(node: sp.Basic, is_exponent: bool = False) -> sp.Basic:
        if isinstance(node, sp.Symbol):
            return node if str(node) in var_names else c_sym
        if isinstance(node, sp.Number) or node is sp.pi or node is sp.E:
            if is_exponent and isinstance(node, sp.Number):
                fval = float(node)
                for target, sym_val in known_exps:
                    if abs(fval - target) < 1e-3:
                        return sym_val
            return c_sym
        if isinstance(node, sp.Pow):
            base = _rec(node.args[0], False)
            exp = _rec(node.args[1], True)
            if base == c_sym and (exp == c_sym or isinstance(exp, sp.Number)):
                return c_sym
            return sp.Pow(base, exp, evaluate=False)
        if not node.args:
            return node
        new_args = [_rec(a, False) for a in node.args]
        if isinstance(node, sp.Mul):
            non_c = [a for a in new_args if a != c_sym]
            has_c = len(non_c) < len(new_args)
            if not non_c:
                return c_sym
            merged = ([c_sym] if has_c else []) + non_c
            if len(merged) == 1:
                return merged[0]
            return node.func(*merged, evaluate=False)
        if isinstance(node, sp.Add):
            non_c = [a for a in new_args if a != c_sym]
            has_c = len(non_c) < len(new_args)
            if not non_c:
                return c_sym
            # Combine duplicate linear basis terms (e.g. E0*alpha*T0*eps + E0*eps -> C*eps)
            # that SymPy could not merge before distinct parameter symbols collapsed to C.
            dedup_order: list[tuple] = []
            dedup_terms: dict[tuple, tuple[sp.Basic, bool]] = {}
            for term in non_c:
                if isinstance(term, sp.Mul):
                    factors = [f for f in term.args if f != c_sym]
                    term_has_c = len(factors) < len(term.args)
                    basis = factors[0] if len(factors) == 1 else sp.Mul(*factors, evaluate=False)
                else:
                    basis = term
                    term_has_c = False
                bkey = _canonical_tree_key(basis)
                if bkey not in dedup_terms:
                    dedup_order.append(bkey)
                    dedup_terms[bkey] = (basis, term_has_c)
                else:
                    # Two terms sharing the same variable basis sum to a parameterized multiple C * basis.
                    dedup_terms[bkey] = (dedup_terms[bkey][0], True)
            rebuilt_terms: list[sp.Basic] = [c_sym] if has_c else []
            for bkey in dedup_order:
                basis, term_has_c = dedup_terms[bkey]
                if term_has_c:
                    if isinstance(basis, sp.Mul):
                        rebuilt_terms.append(sp.Mul(c_sym, *basis.args, evaluate=False))
                    else:
                        rebuilt_terms.append(sp.Mul(c_sym, basis, evaluate=False))
                else:
                    rebuilt_terms.append(basis)
            if len(rebuilt_terms) == 1:
                return rebuilt_terms[0]
            return sp.Add(*rebuilt_terms, evaluate=False)
        if all(a == c_sym for a in new_args):
            return c_sym
        try:
            return node.func(*new_args, evaluate=False)
        except Exception:
            return node.func(*new_args)

    return _rec(expr)


def _canonical_tree_key(expr: sp.Basic) -> tuple:
    """Order-invariant structural key for Add/Mul commutative trees."""
    if isinstance(expr, (sp.Symbol, sp.Number)):
        return (str(expr),)
    children = [_canonical_tree_key(a) for a in expr.args]
    if isinstance(expr, (sp.Add, sp.Mul)):
        children.sort()
    return (type(expr).__name__, tuple(children))


def _is_const_leaf_key(key: tuple) -> bool:
    """True iff `key` represents the parameter placeholder `C` or a numeric exponent constant (never a variable)."""
    if len(key) != 1 or not isinstance(key[0], str):
        return False
    tok = key[0]
    if tok == "C":
        return True
    try:
        sp.Rational(tok)
        return True
    except Exception:
        return False


def _trees_match_with_param_exp(pred_key: tuple, gt_key: tuple) -> bool:
    """Match canonical skeleton keys, allowing a concrete constant exponent ONLY where GT has a symbolic parameter exponent C."""
    if pred_key == gt_key:
        return True
    if len(pred_key) != 2 or len(gt_key) != 2 or pred_key[0] != gt_key[0]:
        return False
    op = gt_key[0]
    p_children, g_children = pred_key[1], gt_key[1]
    if len(p_children) != len(g_children):
        return False
    if op == "Pow":
        p_base, p_exp = p_children
        g_base, g_exp = g_children
        if not _trees_match_with_param_exp(p_base, g_base):
            return False
        if g_exp == ("C",) and _is_const_leaf_key(p_exp):
            return True
        return _trees_match_with_param_exp(p_exp, g_exp)
    if op in ("Add", "Mul"):
        # Match children greedily/backtracking (small arity) so parameterized Pow children align even if sort order differs.
        used = [False] * len(p_children)

        def _bt(i: int) -> bool:
            if i == len(g_children):
                return True
            for j in range(len(p_children)):
                if not used[j] and _trees_match_with_param_exp(p_children[j], g_children[i]):
                    used[j] = True
                    if _bt(i + 1):
                        return True
                    used[j] = False
            return False

        return _bt(0)
    return all(_trees_match_with_param_exp(pc, gc) for pc, gc in zip(p_children, g_children))


def check_llmsr_symbolic(
    pred_str: str,
    gt_str: str,
    feat_names: list[str],
    id_nmse: float,
    ood_nmse: float,
    positive_vars: set[str] | None = None,
) -> tuple[int, int]:
    """Return (sym_exact, sym_acc) via strict SymPy algebraic & constant-skeletonized structural verification.

    - sym_exact: strict SymPy equivalence after rounding floating-point constants to 4 sig digits
      (simplify(pred - gt) == 0 or constant ratio ~ 1) under id_nmse < 1e-6.
    - sym_acc: symbolic solution rate (sym_exact, or exact constant-skeletonized SymPy AST match
      treating non-feature symbols such as beta/omega0/c0 as parameters, under id_nmse < 1e-4 and
      consistent OOD). Does NOT credit bloated numerical approximations or collinear variable eliminations.
    - positive_vars: optional set of feature names verified strictly > 0 across train/ID/OOD splits
      so valid positive-domain identities (e.g. sqrt(a/x^2 - b) == sqrt(a - b*x^2)/x) simplify cleanly.
    """
    if not np.isfinite(id_nmse) or id_nmse >= 1e-4:
        return 0, 0
    if not gt_str or not pred_str or len(pred_str) > 500:
        return 0, 0

    gt_clean = _clean_llmsr_gt(gt_str)
    pred_clean = pred_str.strip().replace("^", "**")
    pos_set = positive_vars or set()

    # Build SymPy locals binding all non-math identifier tokens as real (or strictly positive) Symbols
    # (prevents collisions with SymPy built-ins such as beta, gamma, S, N, I, Q, E).
    loc = sympy_locals_for_hroch(len(feat_names))
    loc["Abs"] = sp.Abs
    loc["pi"] = sp.pi
    for i, name in enumerate(feat_names):
        sym = sp.Symbol(name, positive=True) if name in pos_set else sp.Symbol(name, real=True)
        loc[name] = sym
        loc[f"x{i}"] = sym
    for tok in set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", gt_clean + " " + pred_clean)):
        if tok not in _MATH_FUNC_NAMES and tok != "pi" and tok not in loc:
            loc[tok] = sp.Symbol(tok, real=True)

    var_names = set(feat_names)
    sym_exact = 0
    struct_match = 0
    try:
        with sympy_timeout(5):
            gt_expr = _normalize_for_equiv(sp.sympify(gt_clean, locals=loc))
            pred_expr = _normalize_for_equiv(sp.sympify(pred_clean, locals=loc))
            if sp.count_ops(pred_expr) > 60:
                return 0, 0

            if id_nmse < 1e-6:
                gt_num = _round_sympy_floats(_eval_symbolic_constants(gt_expr), sig_digits=4)
                pr_num = _round_sympy_floats(_eval_symbolic_constants(pred_expr), sig_digits=4)
                diff = sp.simplify(sp.powsimp(pr_num - gt_num, force=True), ratio=1)
                if diff == 0 or (diff.is_number and abs(complex(diff)) < 1e-4):
                    sym_exact = 1
                elif id_nmse < 1e-9:
                    ratio = sp.simplify(sp.powsimp(pr_num / gt_num, force=True), ratio=1)
                    if ratio.is_number and abs(complex(ratio) - 1.0) < 1e-3:
                        sym_exact = 1

            ood_ok_struct = (not np.isfinite(ood_nmse)) or (ood_nmse < 1e-2)
            if not sym_exact and ood_ok_struct:
                # Round floats before expanding so cancelling pairs (e.g. -0.19483077*x + 0.19483075*x) vanish cleanly.
                gt_r = _round_sympy_floats(_eval_symbolic_constants(gt_expr), sig_digits=4)
                pr_r = _round_sympy_floats(_eval_symbolic_constants(pred_expr), sig_digits=4)
                for g_cand, p_cand in (
                    (gt_expr, pred_expr),
                    (sp.expand(gt_r), sp.expand(pr_r)),
                    (sp.cancel(gt_r), sp.cancel(pr_r)),
                ):
                    p_key = _canonical_tree_key(_skeletonize_expr(p_cand, var_names))
                    g_key = _canonical_tree_key(_skeletonize_expr(g_cand, var_names))
                    if p_key == g_key or _trees_match_with_param_exp(p_key, g_key):
                        struct_match = 1
                        break
    except Exception:
        pass

    sym_acc = int(bool(sym_exact) or bool(struct_match))
    return sym_exact, sym_acc


def eval_llmsr_problem(
    prob: dict,
    time_sec: float,
    time_label: str,
    seed: int,
    max_train: int,
    extra_params: dict,
) -> dict:
    from hroch2 import SymbolicRegressor

    X_tr, y_tr = prob["X_tr"], prob["y_tr"]
    X_id, y_id = prob["X_id"], prob["y_id"]
    X_ood, y_ood = prob["X_ood"], prob["y_ood"]

    # Guard against non-finite rows in training data.
    tr_ok = np.all(np.isfinite(X_tr), axis=1) & np.isfinite(y_tr)
    X_tr, y_tr = X_tr[tr_ok], y_tr[tr_ok]

    if len(X_tr) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=max_train, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    n_feat = X_tr.shape[1]
    syms = prob.get("symbols", [])
    feat_names = syms[1 : 1 + n_feat] if len(syms) >= n_feat + 1 else [f"x{i}" for i in range(n_feat)]

    t0 = time.perf_counter()
    err = ""
    eq_str = ""
    ast_len = 0
    try:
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
            yp_id = np.asarray(reg.predict(X_id), dtype=np.float64).ravel()
            yp_ood = np.asarray(reg.predict(X_ood), dtype=np.float64).ravel() if X_ood is not None else None
            eq_str = reg.best_model_.format_equation(feat_names) if hasattr(reg, "best_model_") else str(reg.equation_)
            ast_len = int(reg.best_model_.ast_length) if hasattr(reg, "best_model_") else 0
    except Exception as exc:
        fit_s = time.perf_counter() - t0
        mean_y = float(np.mean(y_tr)) if len(y_tr) else 0.0
        yp_id = np.full_like(y_id, mean_y)
        yp_ood = np.full_like(y_ood, mean_y) if y_ood is not None else None
        err = f"{type(exc).__name__}: {exc}"

    yp_id_clean = np.where(np.isfinite(yp_id), yp_id, float(np.nanmean(y_id)))
    up_id = compute_llmsr_base_metrics(yp_id_clean, y_id)
    nmse_id = float(up_id["nmse"]) if np.isfinite(up_id["nmse"]) else float(
        np.mean((y_id - yp_id_clean) ** 2) / max(float(np.var(y_id)), 1e-18)
    )
    r2_id = float(up_id["r2"]) if np.isfinite(up_id["r2"]) else regression_metrics(y_id, yp_id_clean)["r2"]
    id_acc_01 = _acc_tau(y_id, yp_id, 0.1)
    id_acc_001 = _acc_tau(y_id, yp_id, 0.01)
    id_acc_0001 = _acc_tau(y_id, yp_id, 0.001)

    if X_ood is not None and y_ood is not None and yp_ood is not None:
        yp_ood_clean = np.where(np.isfinite(yp_ood), yp_ood, float(np.nanmean(y_ood)))
        up_ood = compute_llmsr_base_metrics(yp_ood_clean, y_ood)
        nmse_ood = float(up_ood["nmse"]) if np.isfinite(up_ood["nmse"]) else float(
            np.mean((y_ood - yp_ood_clean) ** 2) / max(float(np.var(y_ood)), 1e-18)
        )
        r2_ood = float(up_ood["r2"]) if np.isfinite(up_ood["r2"]) else regression_metrics(y_ood, yp_ood_clean)["r2"]
        ood_acc_01 = _acc_tau(y_ood, yp_ood, 0.1)
        ood_acc_001 = _acc_tau(y_ood, yp_ood, 0.01)
        ood_acc_0001 = _acc_tau(y_ood, yp_ood, 0.001)
    else:
        up_ood = None
        nmse_ood = float("nan")
        r2_ood = float("nan")
        ood_acc_01 = np.nan
        ood_acc_001 = np.nan
        ood_acc_0001 = np.nan

    x_all = np.vstack([a for a in (X_tr, X_id, X_ood) if a is not None and len(a) > 0])
    positive_vars = {
        feat_names[j]
        for j in range(n_feat)
        if np.all(np.isfinite(x_all[:, j])) and float(np.min(x_all[:, j])) > 0.0
    }
    sym_exact, sym_acc = check_llmsr_symbolic(
        eq_str,
        prob["gt_equation"],
        feat_names,
        nmse_id,
        nmse_ood,
        positive_vars=positive_vars,
    )

    return {
        "suite": "llmsrbench",
        "split": prob["split"],
        "dataset": prob["name"],
        "algorithm": f"HROCH2_{time_label}",
        "seed": seed,
        "n_features": int(n_feat),
        "fit_time_s": fit_s,
        "sym_exact": sym_exact,
        "sym_acc": sym_acc,
        "id_r2": r2_id,
        "id_nmse": nmse_id,
        "id_kdt": float(up_id.get("kdt", float("nan"))),
        "id_acc_01": id_acc_01,
        "id_acc_001": id_acc_001,
        "id_acc_0001": id_acc_0001,
        "id_nmse_1e4": int(np.isfinite(nmse_id) and nmse_id < 1e-4),
        "ood_r2": r2_ood,
        "ood_nmse": nmse_ood,
        "ood_kdt": float(up_ood.get("kdt", float("nan"))) if up_ood is not None else float("nan"),
        "ood_acc_01": ood_acc_01,
        "ood_acc_001": ood_acc_001,
        "ood_acc_0001": ood_acc_0001,
        "ast_length": ast_len,
        "upstream_metrics": int(_UPSTREAM_METRICS_FN is not None),
        "gt_equation": prob["gt_equation"],
        "equation": eq_str,
        "error": err,
    }


def _export_upstream_jsonl(records: list[dict], jsonl_path: Path) -> None:
    """Export untruncated results in upstream/llm-srbench EvaluationPipeline JSONL schema."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in records:
            payload = {
                "equation_id": r["dataset"],
                "split": r["split"],
                "gt_equation": r["gt_equation"],
                "eval_results": [
                    {
                        "search_time": r["fit_time_s"],
                        "discovered_equation": r["equation"],
                        "id_metrics": {
                            "nmse": r["id_nmse"],
                            "r2": r["id_r2"],
                            "kdt": r.get("id_kdt"),
                            "acc_01": r["id_acc_01"],
                            "acc_001": r["id_acc_001"],
                            "acc_0001": r["id_acc_0001"],
                        },
                        "ood_metrics": (
                            {
                                "nmse": r["ood_nmse"],
                                "r2": r["ood_r2"],
                                "kdt": r.get("ood_kdt"),
                                "acc_01": r["ood_acc_01"],
                            }
                            if np.isfinite(r["ood_nmse"])
                            else None
                        ),
                        "sym_exact_sympy": r["sym_exact"],
                        "sym_acc_sympy_proxy": r["sym_acc"],
                        "ast_length": r["ast_length"],
                        "error": r["error"],
                    }
                ],
            }
            fh.write(json.dumps(payload, allow_nan=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("llmsrbench_cache"))
    parser.add_argument("--splits", type=str, default=",".join(LLMSR_SPLITS))
    parser.add_argument("--time-limit", type=str, default="2s")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prefetch-only", action="store_true", help="Download and validate dataset files, then exit")
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Explicitly allow offline 2-problem synthetic fallback for local smoke testing without HF_TOKEN",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    if args.prefetch_only:
        problems = load_llmsrbench_problems(args.cache_dir, splits, smoke=False)
        print(f"[llmsrbench] Prefetch verified: {len(problems)} problems ready in {args.cache_dir}")
        return 0

    if args.out is None:
        parser.error("--out is required unless --prefetch-only is specified")

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)

    try:
        problems = load_llmsrbench_problems(args.cache_dir, splits, smoke=args.smoke)
    except Exception as exc:
        if args.allow_synthetic_fallback:
            print(f"[llmsrbench] WARNING: {exc}")
            print("[llmsrbench] Using explicit --allow-synthetic-fallback (2 offline synthetic problems).")
            problems = make_synthetic_llmsr_fallback()
        else:
            print(f"[llmsrbench] ERROR: {exc}", file=sys.stderr)
            return 1

    problems = shard_items(problems, args.shard, args.num_shards)
    print(f"[llmsrbench] Running {len(problems)} problems (shard {args.shard}/{args.num_shards}, time={time_label})")

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_llmsr_problem)(p, time_sec, time_label, args.seed, args.max_train, extra)
        for p in problems
    )
    save_records(records, args.out)
    _export_upstream_jsonl(records, args.out.with_suffix(".jsonl"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
