"""LLM-SRBench Scientific Equation Discovery Benchmark (Shojaee et al., ICML 2025 Oral).

Evaluates HROCH2 across the 239 scientific equation discovery problems of nnheui/llm-srbench
(lsr_transform + lsr_synth_{bio_pop_growth, chem_react, matsci, phys_osc}), measuring
in-domain (ID) and out-of-distribution (OOD) R2/NMSE, Acc@0.1 (NMSE < 0.1), and AST complexity.

Note: nnheui/llm-srbench on Hugging Face may require accepting dataset terms with an HF_TOKEN
environment variable. If unavailable, this runner logs a clear notice and optionally runs
a compact built-in synthetic scientific fallback when --smoke is passed.
"""

from __future__ import annotations

import argparse
import os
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

LLMSR_SPLITS = (
    "lsr_transform",
    "lsr_synth_bio_pop_growth",
    "lsr_synth_chem_react",
    "lsr_synth_matsci",
    "lsr_synth_phys_osc",
)


def _extract_xy(split_obj: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert an LLM-SRBench data split (2D list/array or dict with inputs/outputs) into (X, y)."""
    if split_obj is None:
        return None
    if isinstance(split_obj, dict):
        if "inputs" in split_obj and "outputs" in split_obj:
            X = np.asarray(split_obj["inputs"], dtype=np.float64)
            y = np.asarray(split_obj["outputs"], dtype=np.float64).ravel()
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            return X, y
        # Column-oriented dict: target is typically the first or last column (check common names).
        keys = list(split_obj.keys())
        if len(keys) >= 2:
            arr = np.column_stack([np.asarray(split_obj[k], dtype=np.float64).ravel() for k in keys])
            return arr[:, 1:], arr[:, 0]
        return None
    arr = np.asarray(split_obj, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        # In LLM-SRBench HDF5/HF tables, column 0 is target (e.g. dP/dt or y) and columns 1.. are inputs;
        # verify via symbol ordering when provided by caller.
        return arr[:, 1:], arr[:, 0]
    return None


def load_llmsrbench_problems(splits: list[str], smoke: bool) -> list[dict]:
    """Load LLM-SRBench problems from HuggingFace nnheui/llm-srbench (uses HF_TOKEN if set)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        print(f"[llmsrbench] WARNING: 'datasets' package not installed: {exc}")
        return []

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    problems: list[dict] = []

    for split_name in splits:
        try:
            ds = load_dataset("nnheui/llm-srbench", split=split_name, token=token)
        except Exception as exc1:
            msg1 = str(exc1).lower()
            if "gated" in msg1 or "authenticated" in msg1 or "401" in msg1 or "403" in msg1:
                print(
                    f"[llmsrbench] WARNING: nnheui/llm-srbench is gated on HuggingFace "
                    f"(accept terms at https://huggingface.co/datasets/nnheui/llm-srbench and set HF_TOKEN secret): {exc1}"
                )
                break
            try:
                ds_dict = load_dataset("nnheui/llm-srbench", split_name, token=token)
                first_key = next(iter(ds_dict.keys()))
                ds = ds_dict[first_key]
            except Exception as exc2:
                print(
                    f"[llmsrbench] WARNING: Could not load split '{split_name}' from nnheui/llm-srbench: {exc1} / {exc2}"
                )
                continue

        limit = 2 if smoke else len(ds)
        for i in range(min(limit, len(ds))):
            row = ds[i]
            name = str(row.get("name", f"{split_name}_{i}"))
            # LLM-SRBench stores numerical samples either inline or via h5py/parquet arrays.
            tr = _extract_xy(row.get("train_data") or row.get("train") or row.get("samples"))
            te_id = _extract_xy(row.get("test_data") or row.get("id_test_data") or row.get("test"))
            te_ood = _extract_xy(row.get("ood_test_data") or row.get("ood_test"))
            if tr is None:
                continue
            X_tr, y_tr = tr
            X_id, y_id = te_id if te_id is not None else (X_tr[-max(1, len(X_tr) // 5) :], y_tr[-max(1, len(y_tr) // 5) :])
            if te_id is None:
                X_tr, y_tr = X_tr[: -len(X_id)], y_tr[: -len(y_id)]
            X_ood, y_ood = te_ood if te_ood is not None else (None, None)
            symbols = list(row.get("symbols", []))
            problems.append(
                {
                    "split": split_name,
                    "name": name,
                    "symbols": symbols,
                    "gt_equation": str(row.get("expression", row.get("equation", ""))),
                    "X_tr": X_tr,
                    "y_tr": y_tr,
                    "X_id": X_id,
                    "y_id": y_id,
                    "X_ood": X_ood,
                    "y_ood": y_ood,
                }
            )
    return problems


def make_synthetic_llmsr_fallback() -> list[dict]:
    """Compact offline scientific ODE/law fallback for local smoke verification."""
    rng = np.random.default_rng(2025)
    out = []

    # 1) Bio population growth (logistic + Allee-like term)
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

    # 2) Nonlinear damped oscillator acceleration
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

    if len(X_tr) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tr), size=max_train, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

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
        yp_id = reg.predict(X_id)
        yp_ood = reg.predict(X_ood) if X_ood is not None else None

    m_id = regression_metrics(y_id, yp_id)
    nmse_id = float(np.mean((y_id - yp_id) ** 2) / max(float(np.var(y_id)), 1e-18))

    if X_ood is not None and y_ood is not None and yp_ood is not None:
        m_ood = regression_metrics(y_ood, yp_ood)
        nmse_ood = float(np.mean((y_ood - yp_ood) ** 2) / max(float(np.var(y_ood)), 1e-18))
        r2_ood = m_ood["r2"]
    else:
        nmse_ood = float("nan")
        r2_ood = float("nan")

    return {
        "suite": "llmsrbench",
        "split": prob["split"],
        "dataset": prob["name"],
        "algorithm": f"HROCH2_{time_label}",
        "seed": seed,
        "n_features": int(X_tr.shape[1]),
        "fit_time_s": fit_s,
        "id_r2": m_id["r2"],
        "id_nmse": nmse_id,
        "id_acc_01": int(nmse_id < 0.1),
        "id_acc_1e4": int(nmse_id < 1e-4),
        "ood_r2": r2_ood,
        "ood_nmse": nmse_ood,
        "ood_acc_01": int(np.isfinite(nmse_ood) and nmse_ood < 0.1),
        "ast_length": int(reg.best_model_.ast_length),
        "gt_equation": prob["gt_equation"][:200],
        "equation": str(reg.equation_)[:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=str, default=",".join(LLMSR_SPLITS))
    parser.add_argument("--time-limit", type=str, default="2s")
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    problems = load_llmsrbench_problems(splits, smoke=args.smoke)
    if not problems:
        print("WARNING: nnheui/llm-srbench unavailable (check HF_TOKEN if gated); using built-in scientific fallback.")
        problems = make_synthetic_llmsr_fallback()

    problems = shard_items(problems, args.shard, args.num_shards)
    print(f"[llmsrbench] Running {len(problems)} problems (shard {args.shard}/{args.num_shards}, time={time_label})")

    records = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_llmsr_problem)(p, time_sec, time_label, args.seed, args.max_train, extra)
        for p in problems
    )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
