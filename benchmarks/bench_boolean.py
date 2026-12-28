"""Boolean & Fuzzy Logic Classification Benchmark (UCI MONK/Tic-Tac-Toe + Synthetic Logic)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    classification_metrics,
    load_extra_params,
    parse_time_limit,
    safe_download,
    save_records,
    shard_items,
)


def load_monk(idx: int, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = "https://archive.ics.uci.edu/ml/machine-learning-databases/monks-problems"
    tr_p = safe_download(f"{base}/monks-{idx}.train", cache_dir / f"monks-{idx}.train")
    te_p = safe_download(f"{base}/monks-{idx}.test", cache_dir / f"monks-{idx}.test")

    def _parse(p: Path) -> tuple[pd.DataFrame, np.ndarray]:
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 8:
                rows.append([int(x) for x in parts[:7]])
        df = pd.DataFrame(rows, columns=["y", "a1", "a2", "a3", "a4", "a5", "a6"])
        return df.drop(columns=["y"]), df["y"].to_numpy(dtype=int)

    X_tr_df, y_tr = _parse(tr_p)
    X_te_df, y_te = _parse(te_p)
    # Leakage-free one-hot encoding fitted strictly on official MONK train split.
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_tr = ohe.fit_transform(X_tr_df.astype(str)).astype(np.float64)
    X_te = ohe.transform(X_te_df.astype(str)).astype(np.float64)
    return X_tr, y_tr, X_te, y_te


def make_synthetic_boolean_cases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(2025)
    out = []

    # 1) 4-bit Parity (XOR)
    X4 = rng.integers(0, 2, size=(512, 8)).astype(np.float64)
    y_par = (X4[:, 0].astype(int) ^ X4[:, 1].astype(int) ^ X4[:, 2].astype(int) ^ X4[:, 3].astype(int))
    Xtr, Xte, ytr, yte = train_test_split(X4, y_par, test_size=0.25, random_state=42, stratify=y_par)
    out.append(("parity_4_of_8", Xtr, ytr, Xte, yte))

    # 2) 6-bit Multiplexer (2 address + 4 data bits + 2 distractors)
    X6 = rng.integers(0, 2, size=(600, 8)).astype(np.float64)
    addr = X6[:, 0].astype(int) * 2 + X6[:, 1].astype(int)
    y_mux = np.array([int(X6[i, 2 + addr[i]]) for i in range(len(X6))], dtype=int)
    Xtr, Xte, ytr, yte = train_test_split(X6, y_mux, test_size=0.25, random_state=42, stratify=y_mux)
    out.append(("mux_6_of_8", Xtr, ytr, Xte, yte))

    # 3) 5-bit Majority (with 3 distractor bits)
    X5 = rng.integers(0, 2, size=(512, 8)).astype(np.float64)
    y_maj = (X5[:, :5].sum(axis=1) >= 3).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X5, y_maj, test_size=0.25, random_state=42, stratify=y_maj)
    out.append(("majority_5_of_8", Xtr, ytr, Xte, yte))

    # 4) 3-term DNF: (x0 & x1) | (~x2 & x3) | (x4 & ~x5)
    Xd = rng.integers(0, 2, size=(512, 10)).astype(np.float64)
    b = Xd.astype(int)
    y_dnf = ((b[:, 0] & b[:, 1]) | ((1 - b[:, 2]) & b[:, 3]) | (b[:, 4] & (1 - b[:, 5]))).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(Xd, y_dnf, test_size=0.25, random_state=42, stratify=y_dnf)
    out.append(("dnf_3term_10b", Xtr, ytr, Xte, yte))

    return out


def eval_boolean_task(
    cid: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    alg_kind: str,
    time_sec: float,
    time_label: str,
    seed: int,
    extra_params: dict,
) -> list[dict]:
    from hroch2 import SymbolicClassifier

    classes = np.unique(y_tr)
    if alg_kind == "fuzzy":
        models = [
            (
                f"HROCH2_FUZZY_{time_label}",
                SymbolicClassifier(
                    time_limit=time_sec,
                    num_threads=1,
                    operations="fuzzy_all",
                    loss="log_loss",
                    random_state=seed,
                    **extra_params,
                ),
            )
        ]
    elif alg_kind == "default":
        models = [
            (
                f"HROCH2_DEFAULT_{time_label}",
                SymbolicClassifier(
                    time_limit=time_sec,
                    num_threads=1,
                    operations="default",
                    loss="log_loss",
                    random_state=seed,
                    **extra_params,
                ),
            )
        ]
    else:
        models = [
            ("DecisionTree", DecisionTreeClassifier(random_state=seed)),
            ("RandomForest", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)),
        ]

    rows: list[dict] = []
    for alg, est in models:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            yp = est.predict(X_te)
            proba = est.predict_proba(X_te)
        m = classification_metrics(y_te, yp, proba, classes)
        rows.append(
            {
                "suite": "boolean",
                "dataset": cid,
                "algorithm": alg,
                "seed": seed,
                "n_train": int(len(X_tr)),
                "n_test": int(len(X_te)),
                "n_features": int(X_tr.shape[1]),
                "fit_time_s": fit_s,
                "ast_length": int(est.best_model_.ast_length) if hasattr(est, "best_model_") else float("nan"),
                "equation": str(est.equation_) if hasattr(est, "equation_") else "",
                **m,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None)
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
    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if args.cache_dir is not None:
        for idx in (1,) if args.smoke else (1, 2, 3):
            try:
                cases.append((f"monk{idx}", *load_monk(idx, args.cache_dir)))
            except Exception as exc:
                print(f"[boolean] WARNING: skipping monk{idx}: {exc}")

    synth = make_synthetic_boolean_cases()
    cases.extend(synth[:2] if args.smoke else synth)

    tasks = shard_items(
        [(cid, X_tr, y_tr, X_te, y_te, kind) for cid, X_tr, y_tr, X_te, y_te in cases for kind in ("fuzzy", "default", "baselines")],
        args.shard,
        args.num_shards,
    )
    print(f"[boolean] Running {len(tasks)} tasks (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")
    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_boolean_task)(cid, X_tr, y_tr, X_te, y_te, kind, time_sec, time_label, args.seed, extra)
        for cid, X_tr, y_tr, X_te, y_te, kind in tasks
    )
    records = [row for grp in nested for row in grp]
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
