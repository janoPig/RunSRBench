"""Real-world peer-reviewed scientific papers benchmark (Regression + Classification + Omics)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common import (
    classification_metrics,
    load_extra_params,
    parse_time_limit,
    regression_metrics,
    safe_download,
    save_records,
    shard_items,
)

PAPER_SPECS = [
    {
        "id": "cheng2026_rough_drag",
        "domain": "Fluid dynamics (OOD DNSLC)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/ChengAo21/sr_rough_ks/main/results/csvFiles/rough_surface_statistics.csv",
        "paper_ref": "PySR template: R2=0.781, MARE=15.0% ([Cheng et al., 2026](https://github.com/ChengAo21/sr_rough_ks))",
    },
    {
        "id": "leroux2026_npp_annual",
        "domain": "Climate NPP 23D (RCP4.5 OOD)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/lerouxerwan/EquationDiscovery4ClimateImpact/main/data/dataset/NPP_annual_season.csv",
        "paper_ref": "RF RMSE~1.6; 4-feat OLS R2=0.459, RMSE=1.67 ([Le Roux et al., 2026](https://github.com/lerouxerwan/EquationDiscovery4ClimateImpact))",
    },
    {
        "id": "leroux2026_npp_full",
        "domain": "Climate NPP 115D (RCP4.5 OOD)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/lerouxerwan/EquationDiscovery4ClimateImpact/main/data/dataset/NPP_season_and_annual_season.csv",
        "paper_ref": "4-feat OLS R2=0.459, RMSE=1.67 ([Le Roux et al., 2026](https://github.com/lerouxerwan/EquationDiscovery4ClimateImpact))",
    },
    {
        "id": "bartel2019_double_perovskite_decomp",
        "domain": "Materials (double perovskite dHdec)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/CJBartel/perovskite-stability/master/TableS2.csv",
        "paper_ref": "SISSO tau descriptor ([Bartel et al., Sci. Adv. 2019](https://doi.org/10.1126/sciadv.aav0693))",
    },
    {
        "id": "delaney2004_esol_solubility",
        "domain": "Cheminformatics (ESOL logS)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv",
        "paper_ref": "ESOL (with cLogP): R2=0.807, RMSE=0.956 ([Delaney, JCICS 2004](https://doi.org/10.1021/ci034243x))",
    },
    {
        "id": "yeh1998_concrete_strength",
        "domain": "Civil engineering (Concrete MPa)",
        "task": "regression",
        "url": "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/concrete.csv",
        "paper_ref": "Literature SR (PySR/Operon/GP): R2~0.89-0.93 ([Yeh, CCR 1998](https://doi.org/10.1016/S0008-8846(98)00165-3))",
    },
    {
        "id": "bartel2019_perovskite_stability",
        "domain": "Materials (ABX3 stability)",
        "task": "classification",
        "url": "https://raw.githubusercontent.com/CJBartel/perovskite-stability/master/TableS1.csv",
        "paper_ref": "SISSO tau: Acc=92% vs Goldschmidt t: 74% ([Bartel et al., Sci. Adv. 2019](https://doi.org/10.1126/sciadv.aav0693))",
    },
    {
        "id": "christensen2022_omics_alzheimer",
        "domain": "Biomedicine (AD proteomics 1163D)",
        "task": "classification",
        "url": "https://raw.githubusercontent.com/abzu-ai/QLattice-clinical-omics/main/data/ad_omics.csv",
        "paper_ref": "QLattice: Test AUC=0.92 ([Christensen et al., Bioinf. 2022](https://doi.org/10.1093/bioinformatics/btac405))",
    },
    {
        "id": "christensen2022_omics_hcc",
        "domain": "Oncology (HCC omics 1712D)",
        "task": "classification",
        "url": "https://raw.githubusercontent.com/abzu-ai/QLattice-clinical-omics/main/data/cancer_hcc.csv",
        "paper_ref": "QLattice: Avg Test AUC=0.93 ([Christensen et al., Bioinf. 2022](https://doi.org/10.1093/bioinformatics/btac405))",
    },
]


def load_paper_split(spec: dict, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    cid = spec["id"]
    raw = safe_download(spec["url"], cache_dir / f"{cid}.csv")

    if cid == "cheng2026_rough_drag":
        df = pd.read_csv(raw)
        df["ks_over_krms"] = df["ks"] / df["krms_ch"]
        feats = ["pro_ch", "ESx_ch", "sk_ch", "Sx", "kbar_ch"]
        tr, te = df[df["label"] != "DNSLC"], df[df["label"] == "DNSLC"]
        return tr[feats].to_numpy(float), tr["ks_over_krms"].to_numpy(float), te[feats].to_numpy(float), te["ks_over_krms"].to_numpy(float), feats

    if cid in ("leroux2026_npp_annual", "leroux2026_npp_full"):
        df = pd.read_csv(raw, index_col=0)
        df = df.loc[~df.index.astype(str).isin(["LABEL", "UNIT"])].copy()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="raise")
        feats = [c for c in df.columns if c != "NPP_ANNUAL"]
        idx = df.index.astype(str)
        tr = df[idx.str.startswith("HIST_") | idx.str.startswith("RCP85_")]
        te = df[idx.str.startswith("RCP45_")]
        return tr[feats].to_numpy(float), tr["NPP_ANNUAL"].to_numpy(float), te[feats].to_numpy(float), te["NPP_ANNUAL"].to_numpy(float), feats

    if cid == "bartel2019_double_perovskite_decomp":
        df = pd.read_csv(raw)
        feats = ["nA", "nB1", "nB2", "rA (Ang)", "rB1 (Ang)", "rB2 (Ang)", "rX (Ang)"]
        tgt = "dHdec (meV/atom)"
        df = df.dropna(subset=feats + [tgt])
        tr, te = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
        return tr[feats].to_numpy(float), tr[tgt].to_numpy(float), te[feats].to_numpy(float), te[tgt].to_numpy(float), feats

    if cid == "delaney2004_esol_solubility":
        df = pd.read_csv(raw)
        feats = [
            "Minimum Degree",
            "Molecular Weight",
            "Number of H-Bond Donors",
            "Number of Rings",
            "Number of Rotatable Bonds",
            "Polar Surface Area",
        ]
        tgt = "measured log solubility in mols per litre"
        df = df.dropna(subset=feats + [tgt])
        tr, te = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
        return tr[feats].to_numpy(float), tr[tgt].to_numpy(float), te[feats].to_numpy(float), te[tgt].to_numpy(float), feats

    if cid == "yeh1998_concrete_strength":
        df = pd.read_csv(raw)
        feats = [c for c in df.columns if c != "strength"]
        df = df.dropna(subset=feats + ["strength"])
        tr, te = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
        return tr[feats].to_numpy(float), tr["strength"].to_numpy(float), te[feats].to_numpy(float), te["strength"].to_numpy(float), feats

    if cid == "bartel2019_perovskite_stability":
        df = pd.read_csv(raw)
        feats = ["nA", "nB", "nX", "rA (Ang)", "rB (Ang)", "rX (Ang)"]
        tr = df[df["is_train"] == 1].dropna(subset=feats + ["exp_label"])
        te = df[df["is_train"] == -1].dropna(subset=feats + ["exp_label"])
        return tr[feats].to_numpy(float), (tr["exp_label"].to_numpy(float) > 0).astype(int), te[feats].to_numpy(float), (te["exp_label"].to_numpy(float) > 0).astype(int), feats

    if cid in ("christensen2022_omics_alzheimer", "christensen2022_omics_hcc"):
        df = pd.read_csv(raw)
        tgt = "_clinical AD diagnosis" if cid.endswith("alzheimer") else "target"
        y_raw = df[tgt]
        if not pd.api.types.is_numeric_dtype(y_raw):
            labels = sorted(y_raw.dropna().astype(str).unique().tolist())
            y = y_raw.astype(str).map({labels[0]: 0, labels[1]: 1}).to_numpy(dtype=int)
        else:
            y = (pd.to_numeric(y_raw, errors="raise").to_numpy(dtype=float) > 0).astype(int)
        feats = [
            c for c in df.columns
            if c != tgt and pd.api.types.is_numeric_dtype(df[c]) and np.isfinite(df[c].to_numpy(float)).all()
        ]
        X = df[feats].to_numpy(dtype=np.float64)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        return X_tr, y_tr, X_te, y_te, feats

    raise ValueError(f"Unknown paper case {cid}")


def eval_paper(spec: dict, cache_dir: Path, time_limit: float, time_label: str, seed: int, extra_params: dict) -> list[dict]:
    from hroch2 import SymbolicClassifier, SymbolicRegressor, dependence_screen

    try:
        X_tr, y_tr, X_te, y_te, feats = load_paper_split(spec, cache_dir)
    except Exception as exc:
        return [
            {
                "suite": "papers",
                "dataset": spec["id"],
                "domain": spec["domain"],
                "task": spec["task"],
                "algorithm": "ERROR",
                "paper_ref": spec["paper_ref"],
                "error": str(exc),
            }
        ]

    # For wide omics (P >> N), screen top 32 features on TRAIN only using hroch2.dependence_screen!
    screened_feats = feats
    X_tr_h, X_te_h = X_tr, X_te
    if X_tr.shape[1] > 64:
        screen = dependence_screen(X_tr, y_tr.astype(np.float64))
        scores = np.asarray(screen["histogram"] if isinstance(screen, dict) else screen, dtype=float)
        top_idx = np.argsort(np.nan_to_num(scores, nan=-1.0))[::-1][:32]
        X_tr_h = X_tr[:, top_idx]
        X_te_h = X_te[:, top_idx]
        screened_feats = [feats[i] for i in top_idx]

    rows: list[dict] = []
    if spec["task"] == "regression":
        candidates = [
            (
                f"HROCH2_{time_label}",
                SymbolicRegressor(
                    time_limit=time_limit,
                    num_threads=1,
                    cross_validate=True,
                    validation_folds=5,
                    random_state=seed,
                    **extra_params,
                ),
                X_tr_h,
                X_te_h,
            ),
            ("RidgeCV", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))), X_tr, X_te),
            ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1), X_tr, X_te),
        ]
        for alg, est, xtr, xte in candidates:
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(xtr, y_tr)
                fit_s = time.perf_counter() - t0
                yp = est.predict(xte)
            m = regression_metrics(y_te, yp, y_train_mean=float(np.mean(y_tr)))
            ast_len = int(est.best_model_.ast_length) if hasattr(est, "best_model_") else float("nan")
            eq = est.best_model_.format_equation(screened_feats) if hasattr(est, "best_model_") else ""
            rows.append(
                {
                    "suite": "papers",
                    "dataset": spec["id"],
                    "domain": spec["domain"],
                    "task": "regression",
                    "algorithm": alg,
                    "seed": seed,
                    "n_train": int(len(X_tr)),
                    "n_test": int(len(X_te)),
                    "n_features": int(X_tr.shape[1]),
                    "fit_time_s": fit_s,
                    "ast_length": ast_len,
                    "paper_ref": spec["paper_ref"],
                    "equation": eq,
                    "error": "",
                    **m,
                }
            )
    else:
        classes = np.unique(y_tr)
        candidates = [
            (
                f"HROCH2_CLF_{time_label}",
                SymbolicClassifier(
                    time_limit=time_limit,
                    num_threads=1,
                    loss="log_loss",
                    cross_validate=True,
                    validation_folds=5,
                    random_state=seed,
                    **extra_params,
                ),
                X_tr_h,
                X_te_h,
            ),
            ("LogReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)), X_tr, X_te),
            ("RandomForest", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1), X_tr, X_te),
        ]
        for alg, est, xtr, xte in candidates:
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(xtr, y_tr)
                fit_s = time.perf_counter() - t0
                yp = est.predict(xte)
                proba = est.predict_proba(xte)
            m = classification_metrics(y_te, yp, proba, classes)
            ast_len = int(est.best_model_.ast_length) if hasattr(est, "best_model_") else float("nan")
            eq = est.best_model_.format_equation(screened_feats) if hasattr(est, "best_model_") else ""
            rows.append(
                {
                    "suite": "papers",
                    "dataset": spec["id"],
                    "domain": spec["domain"],
                    "task": "classification",
                    "algorithm": alg,
                    "seed": seed,
                    "n_train": int(len(X_tr)),
                    "n_test": int(len(X_te)),
                    "n_features": int(X_tr.shape[1]),
                    "fit_time_s": fit_s,
                    "ast_length": ast_len,
                    "paper_ref": spec["paper_ref"],
                    "equation": eq,
                    "error": "",
                    **m,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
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
    specs = PAPER_SPECS[:2] + [s for s in PAPER_SPECS if s["task"] == "classification"][:1] if args.smoke else PAPER_SPECS
    specs = shard_items(specs, args.shard, args.num_shards)
    print(f"[papers] Running {len(specs)} papers (shard {args.shard}/{args.num_shards}, time={time_label}, n_jobs={args.n_jobs})")
    nested = Parallel(n_jobs=args.n_jobs)(
        delayed(eval_paper)(spec, args.cache_dir, time_sec, time_label, args.seed, extra) for spec in specs
    )
    records = [row for grp in nested for row in grp]
    if specs and all(r.get("algorithm") == "ERROR" for r in records):
        errs = "; ".join(f"{r.get('dataset')}: {r.get('error')}" for r in records[:3])
        raise RuntimeError(f"All paper datasets in this shard failed to load: {errs}")
    save_records(records, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
