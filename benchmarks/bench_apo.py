"""APO Absolute Pareto-Optimal Fronts Benchmark (Fong & Motani, ICML 2025)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import load_extra_params, parse_time_limit, safe_download, save_records, shard_items

APO_ZIP_URL = "https://huggingface.co/datasets/fongks/APOFront/resolve/main/APO_MoreMetricsWithCode.zip"
APO_OPTS = ["L-BFGS-B", "Nelder-Mead", "trust-constr", "BFGS", "CG", "Powell", "SLSQP", "TNC"]
APO_PAT = re.compile(r"^(.+)_(" + "|".join(re.escape(o) for o in APO_OPTS) + r")_(\d+)_(\d+)_final\.csv$")
LENGTH_THRESHOLDS = (1, 3, 5, 7, 9, 15, 21, 31)


def load_apo_ceilings(apo_cache: Path) -> tuple[list[str], dict[str, dict[int, float]]]:
    """Download/extract APOFront archive and compute APO-8 best R2 per dataset and length L."""
    final_dir = apo_cache / "final_csvs"
    final_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(final_dir.glob("*_final.csv"))
    if not existing:
        zip_path = safe_download(APO_ZIP_URL, apo_cache / "APO_MoreMetricsWithCode.zip", timeout=180)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("_final.csv") and not member.startswith("__MACOSX"):
                    base = Path(member).name
                    out = final_dir / base
                    if not out.exists():
                        out.write_bytes(zf.read(member))
        existing = sorted(final_dir.glob("*_final.csv"))

    ceilings: dict[str, dict[int, float]] = {}
    for csv_path in existing:
        m = APO_PAT.match(csv_path.name)
        if not m:
            continue
        ds_name = m.group(1)
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        len_col = "EquationLength" if "EquationLength" in df.columns else ("Complexity" if "Complexity" in df.columns else None)
        r2_col = "R2" if "R2" in df.columns else ("r2" if "r2" in df.columns else None)
        if len_col is None or r2_col is None:
            continue
        ds_map = ceilings.setdefault(ds_name, {})
        for _, row in df.iterrows():
            L = int(round(float(row[len_col])))
            r2 = float(row[r2_col])
            if np.isfinite(r2):
                ds_map[L] = max(ds_map.get(L, -np.inf), r2)

    # Make cumulative best R2 for length <= L.
    cum_ceilings: dict[str, dict[int, float]] = {}
    for ds_name, raw_map in ceilings.items():
        cum: dict[int, float] = {}
        best = 0.0
        for L in (1, 3, 5, 7, 9):
            for k, v in raw_map.items():
                if k <= L:
                    best = max(best, v)
            cum[L] = best
        cum_ceilings[ds_name] = cum

    return sorted(cum_ceilings.keys()), cum_ceilings


def eval_apo_dataset(
    ds_name: str,
    pmlb_dir: Path,
    ceilings: dict[int, float],
    ops_mode: str,
    time_limit: float,
    time_label: str,
    seed: int,
    extra_params: dict,
) -> dict | None:
    from hroch2 import SymbolicRegressor

    tsv_gz = pmlb_dir / "datasets" / ds_name / f"{ds_name}.tsv.gz"
    if not tsv_gz.is_file():
        tsv_gz = pmlb_dir / ds_name / f"{ds_name}.tsv.gz"
    if not tsv_gz.is_file():
        print(f"[apo] WARNING: PMLB dataset '{ds_name}' not found under {pmlb_dir}")
        return None
    df = pd.read_csv(tsv_gz, sep="\t", compression="gzip")
    target_col = "target" if "target" in df.columns else df.columns[-1]
    X_raw = df.drop(columns=[target_col]).to_numpy(dtype=np.float64)
    y_raw = df[target_col].to_numpy(dtype=np.float64)

    # Mode A: full standardized dataset (matches APOFront protocol).
    X_std = StandardScaler().fit_transform(X_raw)
    y_std = StandardScaler().fit_transform(y_raw.reshape(-1, 1)).ravel()

    ops_arg = "apo" if ops_mode == "apo" else "default"
    params = dict(
        time_limit=time_limit,
        num_threads=1,
        operations=ops_arg,
        complexity_mode="ast",
        random_state=seed,
    )
    params.update(extra_params)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg_full = SymbolicRegressor(**params)
        reg_full.fit(X_std, y_std)
    full_time = time.perf_counter() - t0

    # Extract best R2 along Pareto front at each AST length threshold L.
    front_r2: list[tuple[int, float]] = []
    for idx, mod in enumerate(reg_full.pareto_front_):
        yp = reg_full.predict(X_std, model_index=idx)
        r2_val = max(0.0, float(r2_score(y_std, yp)))
        front_r2.append((int(mod.ast_length), r2_val))

    rec: dict = {
        "suite": "apo",
        "dataset": ds_name,
        "ops_mode": ops_mode,
        "algorithm": f"HROCH2_{ops_mode}_{time_label}",
        "seed": seed,
        "n_samples": int(len(X_raw)),
        "n_features": int(X_raw.shape[1]),
        "full_time_s": full_time,
        "best_ast_length": int(reg_full.best_model_.ast_length),
        "best_equation": str(reg_full.equation_),
        "equation": str(reg_full.equation_),
    }
    for L in LENGTH_THRESHOLDS:
        best_l = max((r for ast_l, r in front_r2 if ast_l <= L), default=0.0)
        rec[f"r2_L{L}"] = best_l
        if L in ceilings:
            rec[f"apo_L{L}"] = float(ceilings[L])

    # Mode B: Out-of-sample 75/25 split (standard SRBench/APO OOS protocol).
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.25, random_state=11284)
    sc_x = StandardScaler()
    sc_y = StandardScaler()
    X_tr_s = sc_x.fit_transform(X_tr)
    X_te_s = sc_x.transform(X_te)
    y_tr_s = sc_y.fit_transform(y_tr.reshape(-1, 1)).ravel()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg_oos = SymbolicRegressor(**params)
        reg_oos.fit(X_tr_s, y_tr_s)
        yp_te = sc_y.inverse_transform(reg_oos.predict(X_te_s).reshape(-1, 1)).ravel()
    oos_r2 = float(r2_score(y_te, yp_te))
    rec["oos_r2"] = oos_r2
    rec["oos_r2_zero"] = max(0.0, oos_r2)
    rec["oos_ast_length"] = int(reg_oos.best_model_.ast_length)
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmlb-dir", type=Path, required=True)
    parser.add_argument("--apo-cache", type=Path, required=True)
    parser.add_argument("--ops-mode", choices=["apo", "default"], default="apo")
    parser.add_argument("--time-limit", type=str, default="1s")
    parser.add_argument("--seed", type=int, default=11284)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    extra = load_extra_params()
    time_sec, time_label = parse_time_limit(args.time_limit)
    datasets, ceilings = load_apo_ceilings(args.apo_cache)
    if not datasets:
        raise RuntimeError(f"No APOFront ceiling CSVs found/downloaded in '{args.apo_cache}'.")
    if args.smoke:
        datasets = datasets[:3]
    datasets = shard_items(datasets, args.shard, args.num_shards)
    print(f"[apo:{args.ops_mode}] Running {len(datasets)} datasets (shard {args.shard}/{args.num_shards})")

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_apo_dataset)(
            ds, args.pmlb_dir, ceilings[ds], args.ops_mode, time_sec, time_label, args.seed, extra
        )
        for ds in datasets
    )
    records = [r for r in results if r is not None]
    if datasets and not records:
        raise RuntimeError(
            f"All {len(datasets)} APO datasets were missing from PMLB dir '{args.pmlb_dir}'."
        )
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
