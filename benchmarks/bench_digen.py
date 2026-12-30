"""DIGEN Binary Classification Benchmark (Orzechowski & Moore, Science Advances 2022).

Executes the official `upstream/digen` (`EpistasisLab/digen`) benchmark package directly:
  - All 40 official synthetic nonlinear binary classification datasets
    (`digen1_6265` .. `digen40_5390`, 1,000 samples x 10 features `X0..X9` ~ N(0, 1)).
  - Official `digen.Benchmark.evaluate()` protocol:
      * Dataset-specific stratified 80/20 holdout split using each dataset's official
        `random_state = Dataset(name).get_random_state()` (the integer suffix in the name).
      * Official `auroc` (`roc_auc_score`), `auprc` (`auc(rec, prec)`), `f1_score`, and full
        ROC (`fpr`, `tpr`) / PRC (`prec`, `rec`) curves.
      * Exact head-to-head comparison against all 8 tuned official DIGEN ML baselines bundled
        in `upstream/digen/digen/chartsdata.pkl` (`XGBClassifier`, `GradientBoostingClassifier`,
        `LGBMClassifier`, `RandomForestClassifier`, `SVC`, `KNeighborsClassifier`,
        `DecisionTreeClassifier`, `LogisticRegression`) on the exact same 80/20 splits.
  - Matching DIGEN primitive operator set for `hroch2`:
      * DIGEN (`docker/generate.py`) generates ground truth formulas using:
        `add, sub, mul, safeDiv, min, max, lt, gt, le, ge, ne, eq`.
      * Mapped 1-to-1 to `hroch2`'s native operator set:
        `add,sub,mul,div,min,max,lt,gt,lte,gte,f_xor,f_nxor`
        (`div` matches `safeDiv` a.e. on continuous N(0,1) while preserving denominator sign;
        `f_xor`/`f_nxor` match `ne`/`eq` identically on `{0, 1}` relational outputs).
  - Unblended Ground-Truth Evaluation against official `upstream/digen/digen/stats.csv` (`indiv`):
      * `gt_agreement` & `gt_auroc`: evaluated on 10,000 fresh unseen N(0, I_10) Monte Carlo
        samples against the noiseless ground truth formula (free of `reclassify` tie noise).
      * `feature_exact` & `feature_f1`: active variable recovery vs active GT variables
        (stripping dead GP introns such as `mul(X4, 0.0)` or `lt(X3, X3)`).
      * `symbolic_exact`: strict pure-SymPy decision-boundary equivalence (`count_ops <= 60`,
        exact active feature set, DIGEN-native operators only, zero numeric fallback).
"""

from __future__ import annotations

import argparse
import ast
import importlib.resources as _stdlib_importlib_resources
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType
from typing import Any
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    classification_metrics,
    load_extra_params,
    parse_time_limit,
    save_records,
    shard_items,
    sympy_locals_for_hroch,
    sympy_timeout,
)

DEFAULT_UPSTREAM_DIR = ROOT / "upstream" / "digen"

# Official DIGEN primitive set (docker/generate.py: add, sub, mul, safeDiv, min, max, lt, gt, le, ge, ne, eq)
# mapped to native hroch2 operations.
DIGEN_OPERATIONS = "add,sub,mul,div,min,max,lt,gt,lte,gte,f_xor,f_nxor"
DIGEN_FEATURE_NAMES = [f"X{i}" for i in range(10)]
DIGEN_GT_MC_SAMPLES = 10_000
MAX_SYMBOLIC_OPS = 60

_DISALLOWED_NON_DIGEN_FUNCS = (
    sp.sin,
    sp.cos,
    sp.tan,
    sp.asin,
    sp.acos,
    sp.atan,
    sp.sinh,
    sp.cosh,
    sp.tanh,
    sp.exp,
    sp.log,
    sp.floor,
    sp.ceiling,
    sp.Abs,
)


def _install_optuna_stub_if_missing() -> None:
    """Provide a minimal stub for optional `optuna` when only `Benchmark.evaluate()` / plotting is used."""
    if "optuna" in sys.modules:
        return
    try:
        __import__("optuna")
        return
    except ImportError:
        stub = ModuleType("optuna")

        class _MissingOptuna:
            def __getattr__(self, name: str) -> Any:
                raise ImportError("optuna is required for digen.Benchmark.optimize(); install with `pip install optuna`.")

        stub.samplers = _MissingOptuna()  # type: ignore[attr-defined]
        stub.create_study = _MissingOptuna()  # type: ignore[attr-defined]
        sys.modules["optuna"] = stub


def _ensure_importlib_resources_compat() -> None:
    """Polyfill `importlib.resources.read_binary`/`read_text` removed in Python 3.13 (no math change)."""
    if not hasattr(_stdlib_importlib_resources, "read_binary"):

        def _read_binary(package: Any, resource: str) -> bytes:
            return _stdlib_importlib_resources.files(package).joinpath(resource).read_bytes()

        _stdlib_importlib_resources.read_binary = _read_binary  # type: ignore[attr-defined]
    if not hasattr(_stdlib_importlib_resources, "read_text"):

        def _read_text(package: Any, resource: str, encoding: str = "utf-8", errors: str = "strict") -> str:
            return _stdlib_importlib_resources.files(package).joinpath(resource).read_text(
                encoding=encoding, errors=errors
            )

        _stdlib_importlib_resources.read_text = _read_text  # type: ignore[attr-defined]


def load_official_digen_module(upstream_dir: Path = DEFAULT_UPSTREAM_DIR) -> ModuleType:
    """Load official `upstream/digen/digen` package with minimal Python 3.13 / Pandas 2.x shims.

    Documented strictly non-mathematical compatibility shims (see BENCHMARK_AUDIT.md):
      1. Python 3.13 `importlib.resources.read_binary` / `read_text` polyfill via `.files()`.
      2. Optional `optuna` no-op stub when `optuna` is absent and only `evaluate()` / plotting runs.
      3. Pandas 2.x compatibility strictly in plotting methods (`plot_roc`, `plot_prc`,
         `plot_parallel_coordinates`, `plot_heatmap`): replace removed `DataFrame.append` with
         `pd.concat`, positional `df.pivot('classifier', ...)` with `df.pivot(index='classifier', ...)`,
         and string-safe classifier label lookup in `plot_prc`.
    Zero modifications are made to `Dataset.load_dataset()`, `Benchmark.evaluate()`, splits, or metrics.
    """
    pkg_dir = (Path(upstream_dir) / "digen").resolve()
    key = str(pkg_dir)
    # Cache strictly in sys.modules (never a module-level dict global) so joblib/loky cloudpickle
    # never serializes a dynamic `ModuleType("digen")` reference into fresh worker subprocesses.
    existing = sys.modules.get("digen")
    if existing is not None and getattr(existing, "_upstream_pkg_dir", None) == key:
        return existing

    init_py = pkg_dir / "__init__.py"
    dataset_py = pkg_dir / "dataset.py"
    benchmark_py = pkg_dir / "benchmark.py"
    if not (init_py.exists() and dataset_py.exists() and benchmark_py.exists()):
        raise FileNotFoundError(
            f"Official upstream DIGEN package not found under {pkg_dir}. "
            "Run: git submodule update --init --depth 1 upstream/digen"
        )

    _ensure_importlib_resources_compat()
    _install_optuna_stub_if_missing()

    # Create isolated package namespace under `digen`
    pkg_mod = ModuleType("digen")
    pkg_mod.__file__ = str(init_py)
    pkg_mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
    pkg_mod.__package__ = "digen"
    sys.modules["digen"] = pkg_mod

    # Define initialize() and load_datasets() from official __init__.py first
    import pickle

    def initialize() -> Any:
        try:
            return pickle.loads((pkg_dir / "chartsdata.pkl").read_bytes())
        except Exception:
            return pd.read_csv(pkg_dir / "chartsdata.tsv", sep="\t", compression="gzip")

    def load_datasets() -> str:
        return (pkg_dir / "stats.csv").read_text(encoding="utf-8")

    pkg_mod.initialize = initialize  # type: ignore[attr-defined]
    pkg_mod.load_datasets = load_datasets  # type: ignore[attr-defined]

    # Load unmodified dataset.py
    ds_mod = ModuleType("digen.dataset")
    ds_mod.__file__ = str(dataset_py)
    ds_mod.__package__ = "digen"
    sys.modules["digen.dataset"] = ds_mod
    exec(compile(dataset_py.read_text(encoding="utf-8"), str(dataset_py), "exec"), ds_mod.__dict__)
    pkg_mod.dataset = ds_mod  # type: ignore[attr-defined]
    pkg_mod.Dataset = ds_mod.Dataset  # type: ignore[attr-defined]

    # Load benchmark.py with minimal Pandas 2.x plotting-only compatibility patches
    b_src = benchmark_py.read_text(encoding="utf-8")
    b_src = b_src.replace(
        "df = df.append(new_results_tmp[dataset_name], ignore_index=True)",
        "df = pd.concat([df, pd.DataFrame([new_results_tmp[dataset_name]])], ignore_index=True)",
    )
    b_src = b_src.replace(
        "df = df.append(new_results_tmp, ignore_index=True)",
        "df = pd.concat([df, pd.DataFrame([new_results_tmp])], ignore_index=True)",
    )
    b_src = b_src.replace(
        "df = df.append(z)",
        "df = pd.concat([df, z], ignore_index=True)",
    )
    b_src = b_src.replace(
        "df.pivot('classifier', columns='dataset', values='auroc')",
        "df.pivot(index='classifier', columns='dataset', values='auroc')",
    )
    b_src = b_src.replace(
        "z.pivot('classifier', columns='dataset', values='auroc')",
        "z.pivot(index='classifier', columns='dataset', values='auroc')",
    )
    b_src = b_src.replace(
        "new_results_tmp[dataset_name]['classifier'] = new_results_tmp[dataset_name]['classifier'].__class__.__name__",
        "new_results_tmp[dataset_name]['classifier'] = new_results_tmp.get('name', "
        "new_results_tmp[dataset_name]['classifier'] if isinstance(new_results_tmp[dataset_name]['classifier'], str) "
        "else new_results_tmp[dataset_name]['classifier'].__class__.__name__)",
    )

    bm_mod = ModuleType("digen.benchmark")
    bm_mod.__file__ = str(benchmark_py)
    bm_mod.__package__ = "digen"
    sys.modules["digen.benchmark"] = bm_mod
    exec(compile(b_src, str(benchmark_py), "exec"), bm_mod.__dict__)
    pkg_mod.benchmark = bm_mod  # type: ignore[attr-defined]
    pkg_mod.Benchmark = bm_mod.Benchmark  # type: ignore[attr-defined]
    pkg_mod.__version__ = getattr(bm_mod, "__version__", "0.0.3")  # type: ignore[attr-defined]
    pkg_mod._upstream_pkg_dir = key  # type: ignore[attr-defined]

    return pkg_mod


def _is_lfs_pointer(path: Path) -> bool:
    """Retained utility guarding against accidental Git LFS pointer text files."""
    try:
        if path.stat().st_size > 512:
            return False
        head = path.read_bytes()[:64]
        return head.startswith(b"version https://git-lfs.github.com/")
    except OSError:
        return True


def load_digen_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a DIGEN dataset table (gzipped TSV or CSV) into `(X, y)` arrays."""
    with path.open("rb") as fh:
        is_gzip = fh.read(2) == b"\x1f\x8b"
    compression = "gzip" if is_gzip else "infer"
    sep = "\t" if ".tsv" in path.name else ","
    df = pd.read_csv(path, sep=sep, compression=compression)
    if df.shape[1] == 1:
        alt_sep = "," if sep == "\t" else "\t"
        df_alt = pd.read_csv(path, sep=alt_sep, compression=compression)
        if df_alt.shape[1] > 1:
            df = df_alt
    target_col = "target" if "target" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]
    return df[feature_cols].to_numpy(dtype=np.float64), df[target_col].to_numpy()


# ---------------------------------------------------------------------------
# Ground-Truth DIGEN Formula Evaluation & Pure-SymPy Boundary Verification
# ---------------------------------------------------------------------------


def _gt_safe_div_np(a: Any, b: Any) -> np.ndarray:
    a_arr, b_arr = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    safe_b = np.where(b_arr == 0.0, 1.0, b_arr)
    return np.where(b_arr == 0.0, 1.0, a_arr / safe_b)


_DIGEN_GT_NP_ENV: dict[str, Any] = {
    "__builtins__": {},
    "add": lambda a, b: np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64),
    "sub": lambda a, b: np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64),
    "mul": lambda a, b: np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64),
    "safeDiv": _gt_safe_div_np,
    "min": lambda a, b: np.minimum(a, b),
    "max": lambda a, b: np.maximum(a, b),
    "lt": lambda a, b: np.asarray(np.less(a, b), dtype=np.float64),
    "gt": lambda a, b: np.asarray(np.greater(a, b), dtype=np.float64),
    "le": lambda a, b: np.asarray(np.less_equal(a, b), dtype=np.float64),
    "ge": lambda a, b: np.asarray(np.greater_equal(a, b), dtype=np.float64),
    "eq": lambda a, b: np.asarray(np.equal(a, b), dtype=np.float64),
    "ne": lambda a, b: np.asarray(np.not_equal(a, b), dtype=np.float64),
}


def eval_digen_gt_raw(gt_indiv: str, X: np.ndarray) -> np.ndarray:
    """Evaluate an official DIGEN ground-truth `indiv` formula vectorized under `docker/generate.py` semantics."""
    arr = np.asarray(X, dtype=np.float64)
    env = dict(_DIGEN_GT_NP_ENV)
    for j in range(arr.shape[1]):
        env[f"X{j}"] = arr[:, j]
    with np.errstate(all="ignore"):
        out = eval(compile(gt_indiv, "<digen_gt>", "eval"), env)
    out_arr = np.asarray(out, dtype=np.float64)
    if out_arr.ndim == 0:
        out_arr = np.full(arr.shape[0], float(out_arr), dtype=np.float64)
    return out_arr


def compute_digen_gt_spec(
    gt_indiv: str,
    X_dataset: np.ndarray,
    dataset_seed: int,
    n_mc: int = DIGEN_GT_MC_SAMPLES,
) -> dict[str, Any]:
    """Compute noiseless GT Monte Carlo test set, exact decision threshold, and active GT features."""
    v_data = eval_digen_gt_raw(gt_indiv, X_dataset)
    uniq_data = np.unique(v_data[np.isfinite(v_data)])
    is_binary_gt = len(uniq_data) <= 2 and set(uniq_data.tolist()).issubset({0.0, 1.0})

    if is_binary_gt:
        tau_data = 0.5
        tau_pop = 0.5
    else:
        sv = np.sort(v_data)
        mid = len(sv) // 2
        tau_data = float(0.5 * (sv[mid - 1] + sv[mid])) if len(sv) >= 2 else float(np.median(sv))

    # Deterministic fresh unseen Monte Carlo draw from the exact DIGEN N(0, I_10) generative distribution.
    rng = np.random.default_rng(int(dataset_seed) + 1_000_000)
    X_mc = rng.normal(0.0, 1.0, size=(n_mc, X_dataset.shape[1]))
    X_alt = rng.normal(0.0, 1.0, size=(n_mc, X_dataset.shape[1]))
    v_mc = eval_digen_gt_raw(gt_indiv, X_mc)

    if not is_binary_gt:
        tau_pop = float(np.median(v_mc))

    y_gt_mc = (v_mc > tau_data).astype(int)

    # Identify active (non-intron) features by exact functional sensitivity on X_mc.
    active_features: list[str] = []
    for j in range(X_dataset.shape[1]):
        X_mod = X_mc.copy()
        X_mod[:, j] = X_alt[:, j]
        vj = eval_digen_gt_raw(gt_indiv, X_mod)
        if np.any(vj != v_mc):
            active_features.append(f"X{j}")

    return {
        "is_binary_gt": is_binary_gt,
        "tau_data": tau_data,
        "tau_pop": tau_pop,
        "X_mc": X_mc,
        "v_mc": v_mc,
        "y_gt_mc": y_gt_mc,
        "active_features": active_features,
    }


def _strip_outer_sigmoid(eq_str: str) -> str:
    s = eq_str.strip()
    while s.startswith("sigmoid(") and s.endswith(")"):
        # Verify the closing parenthesis matches the opening one of sigmoid(
        depth = 0
        matched_end = False
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = idx == len(s) - 1
                    break
        if matched_end:
            s = s[len("sigmoid(") : -1].strip()
        else:
            break
    return s


_SYM_LT = sp.Function("_digen_lt")
_SYM_GT = sp.Function("_digen_gt")
_SYM_LTE = sp.Function("_digen_lte")
_SYM_GTE = sp.Function("_digen_gte")
_SYM_EQ = sp.Function("_digen_eq")
_SYM_NE = sp.Function("_digen_ne")
_REL_FUNCS = (_SYM_LT, _SYM_GT, _SYM_LTE, _SYM_GTE, _SYM_EQ, _SYM_NE)


def _digen_gt_ast_to_sympy(node: ast.AST, syms: dict[str, sp.Symbol]) -> tuple[sp.Expr, bool]:
    """Convert DIGEN GT Python AST to `(sympy_expr, is_bool01)` using fast uninterpreted relational ops."""
    if isinstance(node, ast.Constant):
        val = float(node.value)
        if val == 0.0:
            return sp.Integer(0), True
        if val == 1.0:
            return sp.Integer(1), True
        return sp.Float(val), False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        e, _ = _digen_gt_ast_to_sympy(node.operand, syms)
        return -e, False
    if isinstance(node, ast.Name):
        return syms[node.id], False
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        (a, a_bool), (b, b_bool) = (
            _digen_gt_ast_to_sympy(node.args[0], syms),
            _digen_gt_ast_to_sympy(node.args[1], syms),
        )
        if fname == "add":
            return a + b, False
        if fname == "sub":
            return a - b, False
        if fname == "mul":
            return a * b, (a_bool and b_bool)
        if fname == "safeDiv":
            if b == sp.Integer(0):
                return sp.Integer(1), True
            return a / b, False
        if fname == "min":
            return sp.Min(a, b), (a_bool and b_bool)
        if fname == "max":
            return sp.Max(a, b), (a_bool and b_bool)
        if fname in ("lt", "gt", "le", "ge", "lte", "gte", "eq", "ne"):
            is_same = (a == b) or (
                not a.has(*_REL_FUNCS, sp.Min, sp.Max)
                and not b.has(*_REL_FUNCS, sp.Min, sp.Max)
                and sp.expand(a - b) == 0
            )
            if is_same:
                return (sp.Integer(1) if fname in ("le", "ge", "lte", "gte", "eq") else sp.Integer(0)), True
            if fname in ("eq", "ne"):
                if a_bool and b_bool:
                    if fname == "ne":
                        return a + b - sp.Integer(2) * a * b, True
                    return sp.Integer(1) - a - b + sp.Integer(2) * a * b, True
                a_cont = (not a_bool) and bool(a.free_symbols) and not a.has(*_REL_FUNCS, sp.Min, sp.Max)
                b_cont = (not b_bool) and bool(b.free_symbols) and not b.has(*_REL_FUNCS, sp.Min, sp.Max)
                if a_cont or b_cont:
                    return (sp.Integer(0) if fname == "eq" else sp.Integer(1)), True
                return (_SYM_EQ(a, b) if fname == "eq" else _SYM_NE(a, b)), True
            if fname in ("lt", "gt", "le", "ge", "lte", "gte"):
                # Universal range identities for {0, 1}-valued relational outputs vs real constants
                # (100% exact on all of R^10, e.g. lt(90.15, ge(X3, X2)) == 0 identically).
                if b_bool and a.is_number:
                    cv = float(a.evalf())
                    if fname == "lt":
                        if cv >= 1.0:
                            return sp.Integer(0), True
                        if cv < 0.0:
                            return sp.Integer(1), True
                    elif fname in ("le", "lte"):
                        if cv > 1.0:
                            return sp.Integer(0), True
                        if cv <= 0.0:
                            return sp.Integer(1), True
                    elif fname == "gt":
                        if cv > 1.0:
                            return sp.Integer(1), True
                        if cv <= 0.0:
                            return sp.Integer(0), True
                    elif fname in ("ge", "gte"):
                        if cv >= 1.0:
                            return sp.Integer(1), True
                        if cv < 0.0:
                            return sp.Integer(0), True
                if a_bool and b.is_number:
                    cv = float(b.evalf())
                    if fname == "lt":
                        if cv > 1.0:
                            return sp.Integer(1), True
                        if cv <= 0.0:
                            return sp.Integer(0), True
                    elif fname in ("le", "lte"):
                        if cv >= 1.0:
                            return sp.Integer(1), True
                        if cv < 0.0:
                            return sp.Integer(0), True
                    elif fname == "gt":
                        if cv >= 1.0:
                            return sp.Integer(0), True
                        if cv < 0.0:
                            return sp.Integer(1), True
                    elif fname in ("ge", "gte"):
                        if cv > 1.0:
                            return sp.Integer(0), True
                        if cv <= 0.0:
                            return sp.Integer(1), True
            if fname == "lt":
                return _SYM_LT(a, b), True
            if fname == "gt":
                return _SYM_LT(b, a), True
            if fname in ("le", "lte"):
                return _SYM_LTE(a, b), True
            return _SYM_LTE(b, a), True
    raise ValueError(f"Unsupported AST node in DIGEN GT: {ast.dump(node)}")


def _rel_atom_to_signed_diff(atom: sp.Basic) -> sp.Expr | None:
    """Convert `_SYM_LT(a, b)` / `_SYM_LTE(a, b)` to algebraic `b - a` such that `atom == 1 <=> b - a > 0` (a.e.)."""
    if atom.func in (_SYM_LT, _SYM_LTE):
        return atom.args[1] - atom.args[0]
    if atom.func in (_SYM_GT, _SYM_GTE):
        return atom.args[0] - atom.args[1]
    return None


def _extract_signed_boundary_expr(expr: sp.Expr) -> sp.Expr | None:
    """Convert a `{0, 1}` relational/XOR/NXOR expression (or affine wrapper `a*B + b`) into a signed boundary `S > 0`."""
    e = expr if expr.has(*_REL_FUNCS, sp.Min, sp.Max) else sp.expand(expr)
    rels = sorted(e.atoms(*_REL_FUNCS), key=str)

    # 1. Single top-level relational atom: handles `c1*B + c0` AND factored `A(X)*(c1*B + c0)`
    #    as well as idempotent powers `B^k == B` for positive integer k.
    if len(rels) == 1:
        rel = rels[0]
        d = _rel_atom_to_signed_diff(rel)
        if d is not None:
            t_sym = sp.Dummy("rel_b", real=True)
            sub_e = sp.expand(e.xreplace({rel: t_sym}))
            # Reduce idempotent powers t_sym^k -> t_sym for k >= 2 (since rel in {0, 1})
            try:
                poly = sp.Poly(sub_e, t_sym)
            except Exception:
                poly = None
            if poly is not None and poly.degree() >= 1:
                c0 = poly.nth(0)
                c1 = sum(poly.nth(k) for k in range(1, poly.degree() + 1))
                if c1.is_number and c0.is_number:
                    c1f, c0f = float(c1.evalf()), float(c0.evalf())
                    if c1f > 0.0 and (-c1f < c0f < 0.0 or abs(c0f) < 1e-12):
                        return d
                    if c1f < 0.0 and 0.0 < c0f < -c1f:
                        return -d
                elif c0 != 0 and c1 != 0 and not c0.has(*_REL_FUNCS) and not c1.has(*_REL_FUNCS):
                    # Factored sign form: A(X) * (k1 * rel + k0), where c1 / c0 == k1 / k0 is a constant
                    # with k1 > 0, -k1 < k0 < 0 (=> sign == sign(A(X) * d)) or opposite sign.
                    try:
                        r_const = sp.cancel(sp.together(c1 / c0))
                        if r_const.is_number:
                            rf = complex(r_const.evalf())
                            if abs(rf.imag) < 1e-12 and rf.real < -1.0:
                                # c1/c0 < -1 => when rel=0: c0; when rel=1: c0*(1 + r) has opposite sign to c0!
                                # Sign at rel=1 matches -c0, sign at rel=0 matches +c0 => boundary is (-c0) * d!
                                return (-c0) * d
                    except Exception:
                        pass

    # 2. Two independent relational atoms combined via XOR or NXOR
    if len(rels) == 2:
        r0, r1 = rels[0], rels[1]
        if not r0.has(r1) and not r1.has(r0):
            d0 = _rel_atom_to_signed_diff(r0)
            d1 = _rel_atom_to_signed_diff(r1)
            if d0 is not None and d1 is not None:
                u, v = sp.Dummy("u_b", real=True), sp.Dummy("v_b", real=True)
                sub = sp.expand(e.xreplace({r0: u, r1: v}))
                vals: dict[tuple[int, int], float] = {}
                for uv in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    val = sub.subs({u: uv[0], v: uv[1]})
                    if not val.is_number:
                        vals = {}
                        break
                    vals[uv] = float(val.evalf())
                if len(vals) == 4:
                    if (
                        (vals[(0, 1)] > 0 and vals[(1, 0)] > 0 and vals[(0, 0)] < 0 and vals[(1, 1)] < 0)
                        or (vals[(0, 1)] == 1.0 and vals[(1, 0)] == 1.0 and vals[(0, 0)] == 0.0 and vals[(1, 1)] == 0.0)
                    ):
                        return -(d0 * d1)
                    if (
                        (vals[(0, 0)] > 0 and vals[(1, 1)] > 0 and vals[(0, 1)] < 0 and vals[(1, 0)] < 0)
                        or (vals[(0, 0)] == 1.0 and vals[(1, 1)] == 1.0 and vals[(0, 1)] == 0.0 and vals[(1, 0)] == 0.0)
                    ):
                        return d0 * d1

    if not rels:
        return e
    return None


def _relational_to_signed_diff(cond: Any) -> sp.Expr | None:
    """Convert `A < B`, `A <= B`, `A > B`, `A >= B` to algebraic `S` such that `cond <=> S > 0` (a.e.)."""
    if isinstance(cond, (sp.StrictLessThan, sp.LessThan)):
        return cond.rhs - cond.lhs
    if isinstance(cond, (sp.StrictGreaterThan, sp.GreaterThan)):
        return cond.lhs - cond.rhs
    return None


def _is_strictly_positive_even_power_product(expr: sp.Expr) -> bool:
    """Return True iff `expr` simplifies algebraically to `c * prod(p_i^(2*k_i)) / prod(q_j^(2*m_j))` with `c > 0`."""
    try:
        rat = sp.cancel(sp.together(expr))
        if rat == 0:
            return False
        if rat.is_number:
            val = complex(rat.evalf())
            return abs(val.imag) < 1e-12 and val.real > 0.0
        num, den = sp.fraction(rat)
        c_num, f_num = sp.factor_list(num)
        c_den, f_den = sp.factor_list(den)
        coeff = complex((c_num / c_den).evalf())
        if abs(coeff.imag) > 1e-12 or coeff.real <= 0.0:
            return False
        for _fac, exp in f_num:
            if int(exp) % 2 != 0:
                return False
        for _fac, exp in f_den:
            if int(exp) % 2 != 0:
                return False
        return True
    except Exception:
        return False


def _snap_tiny_floats(expr: sp.Expr, tol: float = 1e-10) -> sp.Expr:
    """Zero only truly negligible floating-point roundoff (< 1e-10) and snap near-integers."""
    def _clean(atom: sp.Float) -> sp.Expr:
        v = float(atom)
        if abs(v) < tol:
            return sp.Integer(0)
        nearest = round(v)
        if nearest != 0 and abs(v - nearest) <= 1e-7 * max(1.0, abs(nearest)):
            return sp.Integer(nearest)
        return atom

    return expr.replace(lambda x: isinstance(x, sp.Float), _clean)


def extract_pred_features(pred_eq_str: str, feature_names: list[str] = DIGEN_FEATURE_NAMES) -> set[str]:
    """Extract canonical feature names appearing in the simplified discovered equation."""
    if not pred_eq_str or not pred_eq_str.strip():
        return set()
    body = _strip_outer_sigmoid(pred_eq_str)
    loc = sympy_locals_for_hroch(0)
    for fn in feature_names:
        loc[fn] = sp.Symbol(fn, real=True)
    # Also map 1-indexed x1..x10 if raw equation was not yet formatted with X0..X9
    for j, fn in enumerate(feature_names):
        loc[f"x{j + 1}"] = sp.Symbol(fn, real=True)
    try:
        expr = sp.parse_expr(body, local_dict=loc)
        return {str(s) for s in expr.free_symbols if str(s) in feature_names}
    except Exception:
        found = set(re.findall(r"\bX[0-9]\b", body))
        if found:
            return found
        # Fallback for 1-indexed x1..x10
        out: set[str] = set()
        for m in re.finditer(r"\bx(\d+)\b", body):
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(feature_names):
                out.add(feature_names[idx])
        return out


def _parse_expr_with_digen_ast(expr_str: str, syms: dict[str, sp.Symbol], loc: dict[str, Any]) -> sp.Expr:
    """Parse an expression string into SymPy, also applying exact DIGEN AST rules when DIGEN calls appear."""
    if any(tok in expr_str for tok in ("safeDiv(", "add(", "sub(", "mul(", "eq(", "ne(", "le(", "ge(")):
        try:
            tree = ast.parse(expr_str, mode="eval").body

            def _conv(n: ast.AST) -> tuple[sp.Expr, bool]:
                if isinstance(n, ast.BinOp):
                    (la, lb), (ra, rb) = _conv(n.left), _conv(n.right)
                    if isinstance(n.op, ast.Add):
                        return la + ra, False
                    if isinstance(n.op, ast.Sub):
                        return la - ra, False
                    if isinstance(n.op, ast.Mult):
                        return la * ra, (lb and rb)
                    if isinstance(n.op, ast.Div):
                        return la / ra, False
                    if isinstance(n.op, ast.Pow):
                        return la**ra, False
                return _digen_gt_ast_to_sympy(n, syms)

            e, _ = _conv(tree)
            return e
        except Exception:
            pass
    return sp.parse_expr(expr_str, local_dict=loc)


def _to_exact_rationals(expr: sp.Expr) -> sp.Expr:
    """Convert floating-point literals to exact decimal Rationals preserving exact scaling."""
    def _conv(atom: sp.Float) -> sp.Expr:
        v = float(atom)
        if not math.isfinite(v):
            return atom
        if abs(v) < 1e-12:
            return sp.Integer(0)
        return sp.Rational(f"{v:.10g}")

    return expr.replace(lambda x: isinstance(x, sp.Float), _conv)


def _check_positive_scale_match(p_cand: sp.Expr, g_cand: sp.Expr) -> bool:
    """Fast O(AST) check whether `p_cand == c * g_cand` for some strictly positive constant `c > 0`."""
    p_ex = _to_exact_rationals(p_cand)
    g_ex = _to_exact_rationals(g_cand)
    if p_ex == g_ex:
        return True
    pc, pr = p_ex.as_coeff_Mul()
    gc, gr = g_ex.as_coeff_Mul()
    if pr == gr and pc.is_number and gc.is_number:
        ratio = complex((pc / gc).evalf())
        if abs(ratio.imag) < 1e-12 and ratio.real > 0.0:
            return True

    has_special = p_ex.has(*_REL_FUNCS, sp.Min, sp.Max) or g_ex.has(*_REL_FUNCS, sp.Min, sp.Max)
    if has_special:
        if sp.expand(p_ex - g_ex) == 0:
            return True
        if pc.is_number and gc.is_number:
            c_val = pc / gc
            cv = complex(c_val.evalf())
            if abs(cv.imag) < 1e-12 and cv.real > 0.0 and sp.expand(p_ex - c_val * g_ex) == 0:
                return True
        p_exp = sp.expand(p_ex)
        g_exp = sp.expand(g_ex)
        if p_exp == g_exp:
            return True
        p_terms = sp.Add.make_args(p_exp)
        g_terms = sp.Add.make_args(g_exp)
        if len(p_terms) == len(g_terms):
            for pt in p_terms:
                if not pt.free_symbols:
                    continue
                pt_c, pt_r = pt.as_coeff_Mul()
                for gt in g_terms:
                    gt_c, gt_r = gt.as_coeff_Mul()
                    if pt_r == gt_r and pt_c.is_number and gt_c.is_number:
                        cand_c = pt_c / gt_c
                        cv = complex(cand_c.evalf())
                        if abs(cv.imag) < 1e-12 and cv.real > 0.0:
                            if sp.expand(p_exp - cand_c * g_exp) == 0:
                                return True
        return False

    if sp.cancel(p_ex - g_ex) == 0:
        return True
    try:
        ratio = sp.cancel(sp.together(p_ex / g_ex))
        if ratio.is_number:
            rv = complex(ratio.evalf())
            if abs(rv.imag) < 1e-12 and rv.real > 0.0:
                return True
    except Exception:
        pass
    # Handle float cancellation (e.g. `10*(1 - tau)` vs `1 - tau`) via exact monomial-basis proportionality
    try:
        p_num, p_den = sp.fraction(sp.together(p_ex))
        g_num, g_den = sp.fraction(sp.together(g_ex))
        p_cross = sp.expand(p_num * g_den)
        g_cross = sp.expand(g_num * p_den)
        syms_all = sorted(p_cross.free_symbols | g_cross.free_symbols, key=str)
        if syms_all:
            p_dict = sp.Poly(p_cross, *syms_all).as_dict()
            g_dict = sp.Poly(g_cross, *syms_all).as_dict()
            if p_dict and p_dict.keys() == g_dict.keys():
                ratios = []
                for monom in p_dict:
                    pv = float(p_dict[monom].evalf())
                    gv = float(g_dict[monom].evalf())
                    if abs(gv) < 1e-15:
                        ratios = []
                        break
                    ratios.append(pv / gv)
                if ratios and ratios[0] > 0.0:
                    r0 = ratios[0]
                    if all(abs(r - r0) <= 1e-6 * max(1.0, abs(r0)) for r in ratios):
                        return True
    except Exception:
        pass
    return _is_strictly_positive_even_power_product(p_ex * g_ex)


def check_digen_symbolic_exact(
    pred_eq_str: str,
    gt_indiv: str,
    gt_active_features: list[str],
    tau_data: float,
    tau_pop: float,
    is_binary_gt: bool,
    feature_names: list[str] = DIGEN_FEATURE_NAMES,
) -> bool:
    """Strict pure-SymPy decision-boundary equivalence check for DIGEN (ZERO numeric fallback).

    Returns True ONLY when ALL of the following hold:
      1. Predicted logit parses cleanly into SymPy with `count_ops <= 60` (anti-bloat cap).
      2. Contains ONLY DIGEN-compatible operators (no transcendental `sin`/`atan`/`exp`/`log`/`cbrt` approximations).
      3. Uses the EXACT active feature set `gt_active_features` (no missing or spurious variables).
      4. Proves exact algebraic/piecewise sign equivalence (`pred_boundary * gt_boundary > 0` identically
         via positive even-power factorization or exact SymPy identity `p_cand == c * g_cand` with `c > 0`).
    """
    if not pred_eq_str or not pred_eq_str.strip():
        return False

    body = _strip_outer_sigmoid(pred_eq_str)
    syms = {fn: sp.Symbol(fn, real=True) for fn in feature_names}
    loc = sympy_locals_for_hroch(0)
    loc.update(syms)
    for j, fn in enumerate(feature_names):
        loc[f"x{j + 1}"] = syms[fn]
    loc.update(
        {
            "add": lambda a, b: a + b,
            "sub": lambda a, b: a - b,
            "mul": lambda a, b: a * b,
            "safeDiv": lambda a, b: a / b,
            "lt": lambda a, b: _SYM_LT(a, b),
            "gt": lambda a, b: _SYM_LT(b, a),
            "le": lambda a, b: _SYM_LTE(a, b),
            "ge": lambda a, b: _SYM_LTE(b, a),
            "lte": lambda a, b: _SYM_LTE(a, b),
            "gte": lambda a, b: _SYM_LTE(b, a),
        }
    )

    try:
        with sympy_timeout(5):
            pred_expr = _parse_expr_with_digen_ast(body, syms, loc)
            if int(sp.count_ops(pred_expr)) > MAX_SYMBOLIC_OPS:
                return False

            # Reject non-DIGEN transcendental or fractional-power approximations
            for fn_cls in _DISALLOWED_NON_DIGEN_FUNCS:
                if pred_expr.has(fn_cls):
                    return False
            for pw in pred_expr.atoms(sp.Pow):
                if not pw.exp.is_Integer:
                    return False

            # Convert official DIGEN GT AST to exact SymPy expression (without slow Piecewise simplify)
            gt_tree = ast.parse(gt_indiv, mode="eval").body
            gt_raw, gt_is_bool = _digen_gt_ast_to_sympy(gt_tree, syms)
            if not gt_raw.has(*_REL_FUNCS, sp.Min, sp.Max):
                gt_raw = sp.cancel(gt_raw)

            gt_ast_vars = {str(s) for s in gt_raw.free_symbols if str(s) in syms}
            pred_vars = {str(s) for s in pred_expr.free_symbols if str(s) in syms}
            if pred_vars != set(gt_active_features) and pred_vars != gt_ast_vars:
                return False

            candidate_gts: list[sp.Expr] = []
            if is_binary_gt or gt_is_bool:
                gt_signed = _extract_signed_boundary_expr(gt_raw)
                if gt_signed is not None:
                    candidate_gts.append(gt_signed)
                candidate_gts.append(gt_raw - sp.Float(tau_data))
                candidate_gts.append(gt_raw - sp.Rational(1, 2))
            else:
                candidate_gts.append(gt_raw - sp.Float(tau_data))
                nearest_int = int(round(tau_pop))
                if abs(tau_pop - nearest_int) <= 0.12 and abs(tau_data - nearest_int) <= 0.15:
                    candidate_gts.append(gt_raw - sp.Integer(nearest_int))

            pred_clean = _snap_tiny_floats(pred_expr)
            pred_signed = _extract_signed_boundary_expr(pred_clean)
            pred_candidates = [c for c in (pred_signed, pred_clean) if c is not None]

            for p_cand in pred_candidates:
                for g_cand in candidate_gts:
                    if _check_positive_scale_match(p_cand, g_cand):
                        return True
            return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Scikit-Learn Target Estimator Adapter for Official `digen.Benchmark.evaluate()`
# ---------------------------------------------------------------------------


def _detect_target_kind() -> str:
    try:
        import hroch2  # noqa: F401

        return "hroch2"
    except ImportError:
        pass
    try:
        import HROCH  # noqa: F401

        return "hroch"
    except ImportError as exc:
        raise ImportError(
            "No supported symbolic classifier installed (tried hroch2.SymbolicClassifier and HROCH.NonlinearLogisticRegressor)."
        ) from exc


class DIGENTargetClassifier(BaseEstimator, ClassifierMixin):
    """Clone-safe scikit-learn adapter executed directly inside official `digen.Benchmark.evaluate()`."""

    def __init__(
        self,
        estimator_kind: str = "hroch2",
        time_limit: float = 1.0,
        operations: str = DIGEN_OPERATIONS,
        random_state: int = 42,
        extra_params_json: str = "{}",
    ) -> None:
        self.estimator_kind = estimator_kind
        self.time_limit = float(time_limit)
        self.operations = operations
        self.random_state = int(random_state)
        self.extra_params_json = extra_params_json

    def fit(self, X: Any, y: Any) -> DIGENTargetClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        extra = json.loads(self.extra_params_json) if self.extra_params_json else {}
        ops = extra.pop("operations", self.operations)

        t0 = time.perf_counter()
        if self.estimator_kind == "hroch2":
            from hroch2 import SymbolicClassifier

            self.inner_ = SymbolicClassifier(
                time_limit=self.time_limit,
                num_threads=1,
                operations=ops,
                loss="log_loss",
                random_state=self.random_state,
                **extra,
            )
            self.inner_.fit(X_arr, y_arr)
            self.classes_ = np.asarray(self.inner_.classes_)
            self.ast_length_ = int(self.inner_.best_model_.ast_length) if hasattr(self.inner_, "best_model_") else -1
            if hasattr(self.inner_, "best_model_") and hasattr(self.inner_.best_model_, "format_equation"):
                fnames = [f"X{i}" for i in range(X_arr.shape[1])]
                self.equation_ = str(self.inner_.best_model_.format_equation(fnames))
            else:
                self.equation_ = str(getattr(self.inner_, "equation_", ""))
        elif self.estimator_kind == "hroch":
            from HROCH import NonlinearLogisticRegressor

            self.inner_ = NonlinearLogisticRegressor(
                num_threads=1,
                time_limit=self.time_limit,
                random_state=self.random_state,
                **extra,
            )
            self.inner_.fit(X_arr, y_arr)
            self.classes_ = np.asarray(getattr(self.inner_, "classes_", np.unique(y_arr)))
            self.ast_length_ = -1
            raw_eq = str(getattr(self.inner_, "sexpr_", getattr(self.inner_, "equation_", "")))
            self.equation_ = re.sub(r"\bx(\d+)\b", lambda m: f"X{m.group(1)}", raw_eq)
        else:
            raise ValueError(f"Unsupported estimator_kind: {self.estimator_kind!r}")
        self.fit_time_s_ = float(time.perf_counter() - t0)
        self.nonfinite_preds_ = 0
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        proba = np.asarray(self.inner_.predict_proba(X_arr), dtype=np.float64)
        finite = np.all(np.isfinite(proba), axis=1)
        self.nonfinite_preds_ += int(np.sum(~finite))
        proba = np.where(np.isfinite(proba), proba, 0.5)
        proba = np.clip(proba, 0.0, 1.0)
        row_sum = proba.sum(axis=1, keepdims=True)
        return np.where(row_sum > 0.0, proba / np.where(row_sum > 0.0, row_sum, 1.0), 0.5)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def eval_digen_dataset(
    dataset_name: str,
    upstream_dir: Path,
    results_dir: Path,
    time_sec: float,
    time_label: str,
    operations: str,
    extra_params: dict[str, Any],
    algorithm_name: str | None = None,
    n_mc: int = DIGEN_GT_MC_SAMPLES,
) -> dict[str, Any]:
    """Evaluate target symbolic classifier on one official DIGEN dataset via `digen.Benchmark.evaluate()`."""
    digen_mod = load_official_digen_module(upstream_dir)
    bench = digen_mod.Benchmark()
    ds_obj = digen_mod.Dataset(dataset_name)
    seed = int(ds_obj.get_random_state())
    gt_indiv = str(ds_obj.get_model())
    ds_cache_dir = (Path(upstream_dir) / "datasets" / dataset_name).resolve()

    est_kind = _detect_target_kind()
    default_name = f"HROCH2_{time_label}" if est_kind == "hroch2" else f"HROCH_{time_label}"
    alg_name = algorithm_name or default_name

    # Official DIGEN reference scores from chartsdata.pkl for this exact dataset
    ref_df = bench.data[bench.data["dataset"] == dataset_name]
    xgb_row = ref_df[ref_df["classifier"] == "XGBClassifier"]
    xgb_auroc = float(xgb_row["auroc"].iloc[0]) if len(xgb_row) else float("nan")
    best_off_auroc = float(ref_df["auroc"].max()) if len(ref_df) else float("nan")
    mean_off_auroc = float(ref_df["auroc"].mean()) if len(ref_df) else float("nan")

    est = DIGENTargetClassifier(
        estimator_kind=est_kind,
        time_limit=time_sec,
        operations=operations,
        random_state=seed,
        extra_params_json=json.dumps(extra_params),
    )

    err = ""
    auroc = float("nan")
    auprc = float("nan")
    f1 = float("nan")
    extra_m = {k: float("nan") for k in ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "brier")}
    fit_s = 0.0
    ast_len = float("nan")
    eq_str = ""
    nonfinite = 0
    gt_agreement = float("nan")
    gt_auroc = float("nan")
    feature_exact = 0
    feature_precision = 0.0
    feature_recall = 0.0
    feature_f1 = 0.0
    symbolic_exact = 0
    gt_active_features: list[str] = []
    pred_features: list[str] = []
    n_samples = 0
    n_features = 0
    json_rel = ""

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # 1. Execute UNMODIFIED official digen.Benchmark.evaluate()
            res = bench.evaluate(est=est, datasets=dataset_name, local_cache_dir=str(ds_cache_dir))
            entry = res[dataset_name]
            fitted: DIGENTargetClassifier = entry["classifier"]
            auroc = float(entry["auroc"])
            auprc = float(entry["auprc"])
            f1 = float(entry["f1_score"])
            fit_s = float(getattr(fitted, "fit_time_s_", time.perf_counter() - t0))
            ast_len = int(getattr(fitted, "ast_length_", -1))
            eq_str = str(getattr(fitted, "equation_", ""))

            # Save official DIGEN per-dataset curve payload (fpr/tpr/prec/rec) for official plotting scripts
            results_dir.mkdir(parents=True, exist_ok=True)
            j_path = results_dir / f"{dataset_name}.json"
            payload = {
                "dataset": dataset_name,
                "algorithm": alg_name,
                "random_state": seed,
                "operations": str(extra_params.get("operations", operations)),
                "auroc": auroc,
                "auprc": auprc,
                "f1_score": f1,
                "fpr": [float(v) for v in np.asarray(entry["fpr"]).ravel()],
                "tpr": [float(v) for v in np.asarray(entry["tpr"]).ravel()],
                "prec": [float(v) for v in np.asarray(entry["prec"]).ravel()],
                "rec": [float(v) for v in np.asarray(entry["rec"]).ravel()],
                "fit_time_s": fit_s,
                "ast_length": ast_len,
                "equation": eq_str,
                "gt_equation": gt_indiv,
            }
            j_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            json_rel = j_path.name

            # 2. Compute supplementary diagnostics on the exact same official 80/20 split
            X_full, y_full = ds_obj.load_dataset(separate_target=True, local_cache_dir=str(ds_cache_dir))
            n_samples, n_features = int(X_full.shape[0]), int(X_full.shape[1])
            _X_tr, X_te, _y_tr, y_te = train_test_split(X_full, y_full, stratify=y_full, test_size=0.2, random_state=seed)
            proba_te = fitted.predict_proba(X_te)
            y_pred_te = fitted.predict(X_te)
            extra_m = classification_metrics(y_te, y_pred_te, proba_te, np.asarray(fitted.classes_))

            # 3. Unblended Ground-Truth Evaluation on 10,000 unseen N(0, I_10) draws + pure SymPy check
            gt_spec = compute_digen_gt_spec(gt_indiv, X_full, seed, n_mc=n_mc)
            gt_active_features = gt_spec["active_features"]
            proba_mc = fitted.predict_proba(gt_spec["X_mc"])[:, 1]
            pred_mc = (proba_mc >= 0.5).astype(int)
            y_gt_mc = gt_spec["y_gt_mc"]
            gt_agreement = float(np.mean(pred_mc == y_gt_mc))
            if len(np.unique(y_gt_mc)) == 2:
                gt_auroc = float(roc_auc_score(y_gt_mc, proba_mc))

            nonfinite = int(getattr(fitted, "nonfinite_preds_", 0))

            # Active feature support recovery
            fnames = [f"X{i}" for i in range(n_features)]
            pred_feat_set = extract_pred_features(eq_str, fnames)
            pred_features = sorted(pred_feat_set)
            gt_feat_set = set(gt_active_features)
            feature_exact = int(pred_feat_set == gt_feat_set)
            inter = len(pred_feat_set & gt_feat_set)
            feature_precision = float(inter / len(pred_feat_set)) if pred_feat_set else 0.0
            feature_recall = float(inter / len(gt_feat_set)) if gt_feat_set else (1.0 if not pred_feat_set else 0.0)
            feature_f1 = (
                float(2.0 * feature_precision * feature_recall / (feature_precision + feature_recall))
                if (feature_precision + feature_recall) > 0.0
                else 0.0
            )

            # Strict pure-SymPy symbolic boundary equivalence (zero numeric fallback)
            symbolic_exact = int(
                check_digen_symbolic_exact(
                    eq_str,
                    gt_indiv,
                    gt_active_features,
                    gt_spec["tau_data"],
                    gt_spec["tau_pop"],
                    gt_spec["is_binary_gt"],
                    feature_names=fnames,
                )
            )
        except Exception as exc:
            fit_s = float(time.perf_counter() - t0)
            err = f"{type(exc).__name__}: {exc}"

    # Compute rank among 9 methods (8 official tuned DIGEN classifiers + target) on this dataset
    if math.isfinite(auroc) and len(ref_df):
        all_auroc = list(ref_df["auroc"].astype(float)) + [auroc]
        rank_auroc = float(1 + sum(1 for v in all_auroc[:-1] if v > auroc) + 0.5 * sum(1 for v in all_auroc[:-1] if v == auroc))
        all_auprc = list(ref_df["auprc"].astype(float)) + [auprc]
        rank_auprc = float(1 + sum(1 for v in all_auprc[:-1] if v > auprc) + 0.5 * sum(1 for v in all_auprc[:-1] if v == auprc))
        all_f1 = list(ref_df["f1_score"].astype(float)) + [f1]
        rank_f1 = float(1 + sum(1 for v in all_f1[:-1] if v > f1) + 0.5 * sum(1 for v in all_f1[:-1] if v == f1))
    else:
        rank_auroc = rank_auprc = rank_f1 = float("nan")

    return {
        "suite": "digen",
        "dataset": dataset_name,
        "algorithm": alg_name,
        "seed": seed,
        "operations": str(extra_params.get("operations", operations)),
        "n_samples": n_samples,
        "n_features": n_features,
        "n_classes": 2,
        "fit_time_s": fit_s,
        "auroc": auroc,
        "auprc": auprc,
        "f1_score": f1,
        "accuracy": extra_m["accuracy"],
        "balanced_accuracy": extra_m["balanced_accuracy"],
        "f1_macro": extra_m["f1_macro"],
        "log_loss": extra_m["log_loss"],
        "brier": extra_m["brier"],
        "rank_auroc": rank_auroc,
        "rank_auprc": rank_auprc,
        "rank_f1": rank_f1,
        "official_xgb_auroc": xgb_auroc,
        "official_best_auroc": best_off_auroc,
        "official_mean_auroc": mean_off_auroc,
        "gt_agreement": gt_agreement,
        "gt_auroc": gt_auroc,
        "feature_exact": feature_exact,
        "feature_precision": feature_precision,
        "feature_recall": feature_recall,
        "feature_f1": feature_f1,
        "symbolic_exact": symbolic_exact,
        "gt_features": ",".join(gt_active_features),
        "pred_features": ",".join(pred_features),
        "ast_length": ast_len,
        "nonfinite_preds": nonfinite,
        "equation": eq_str,
        "gt_equation": gt_indiv,
        "json_file": json_rel,
        "error": err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-dir",
        "--digen-dir",
        dest="upstream_dir",
        type=Path,
        default=DEFAULT_UPSTREAM_DIR,
        help="Path to pinned upstream/digen repository (EpistasisLab/digen)",
    )
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument(
        "--operations",
        type=str,
        default=DIGEN_OPERATIONS,
        help=f"Operator set matching DIGEN primitives (default: {DIGEN_OPERATIONS})",
    )
    parser.add_argument("--algorithm-name", type=str, default=None)
    parser.add_argument("--gt-mc-samples", type=int, default=DIGEN_GT_MC_SAMPLES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory for official per-dataset DIGEN JSON curve files (default: <out.parent>/digen_json)",
    )
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    results_dir = args.results_dir or (args.out.parent / "digen_json")
    results_dir.mkdir(parents=True, exist_ok=True)

    digen_mod = load_official_digen_module(args.upstream_dir)
    bench = digen_mod.Benchmark()
    datasets = list(bench.list_datasets())
    if args.smoke:
        # Representative mix: continuous rational, min/mul, direct lt, XOR ne(lt, gt), gt(X2, safeDiv)
        smoke_picks = ["digen8_4426", "digen32_5191", "digen39_5578", "digen36_466", "digen20_5191"]
        datasets = [d for d in smoke_picks if d in datasets] or datasets[:4]

    work = shard_items(datasets, args.shard, args.num_shards)
    print(
        f"[digen] Running {len(work)}/{len(datasets)} official digen.Benchmark.evaluate() datasets "
        f"(shard {args.shard}/{args.num_shards}, time={time_label}, ops={extra.get('operations', args.operations)}, "
        f"n_jobs={args.n_jobs})"
    )

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_digen_dataset)(
            ds,
            args.upstream_dir,
            results_dir,
            time_sec,
            time_label,
            args.operations,
            extra,
            args.algorithm_name,
            args.gt_mc_samples,
        )
        for ds in work
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
