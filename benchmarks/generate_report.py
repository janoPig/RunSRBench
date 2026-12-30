"""Aggregate sharded multi-benchmark outputs into BENCHMARK_REPORT.md, plots, CSV/Feather, and Job Summary."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.audit import (
    collect_provenance,
    render_provenance_markdown,
    write_audit_samples,
    write_manifest,
)
from benchmarks.common import fmt_num, md_table
from benchmarks.literature_baselines import (
    CLASSIC_SR_PUBLISHED_TABLE,
    DIGEN_PUBLISHED_TABLE,
    LLMSR_POSTPAPER_SYNTH_TABLE,
    LLMSR_POSTPAPER_TRANSFORM_TABLE,
    LLMSR_PUBLISHED_TABLE,
    ODEBENCH_PUBLISHED_TABLE,
    OPENML_CTR23_PUBLISHED_TABLE,
    PISR_PUBLISHED_TABLE,
    SRBENCH2025_PUBLISHED_TABLE,
    SRSD_PUBLISHED_TABLE,
    cite,
    render_bibliography,
)

sns.set_theme(style="whitegrid", font_scale=1.1)


def load_all_suites(input_dir: Path) -> dict[str, pd.DataFrame]:
    buckets: dict[str, list[pd.DataFrame]] = {}
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".csv":
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
        elif path.suffix == ".feather":
            try:
                df = pd.read_feather(path)
            except Exception:
                continue
        else:
            continue
        if df.empty or "suite" not in df.columns:
            continue
        for suite_name, grp in df.groupby("suite"):
            buckets.setdefault(str(suite_name), []).append(grp.copy())

    merged: dict[str, pd.DataFrame] = {}
    for suite_name, frames in sorted(buckets.items()):
        merged[suite_name] = pd.concat(frames, ignore_index=True)
    return merged


_INRUN_BASELINES = frozenset(
    {
        "logreg",
        "ridgecv",
        "ridge",
        "randomforest",
        "histgb",
        "decisiontree",
        "sindy_poly3",
        "spearman",
        "mutualinfo",
        "pearson",
    }
)


def _is_target_alg(name: str) -> bool:
    """True for evaluated target algorithms (e.g. HROCH2, HROCH, PySR, Operon), False for in-run sklearn/SINDy baselines."""
    return str(name).strip().lower() not in _INRUN_BASELINES


def _target_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).map(_is_target_alg)


def _bold_if_hroch(name: str) -> str:
    return f"**{name}**" if _is_target_alg(name) else name


def _alg_heading_label(df: pd.DataFrame) -> str:
    if "algorithm" not in df.columns or df.empty:
        return "**Evaluated Model**"
    algs = sorted({str(a) for a in df["algorithm"].dropna() if _is_target_alg(str(a))})
    if not algs:
        algs = sorted({str(a) for a in df["algorithm"].dropna()})
    return ", ".join(_bold_if_hroch(a) for a in algs) if algs else "**Evaluated Model**"


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def section_digen(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    import json as _json

    out_dir = fig_dir.parent
    digen_off_dir = out_dir / "digen_official"
    lb_csv = digen_off_dir / "digen_official_leaderboard.csv"
    sum_json = digen_off_dir / "digen_official_summary.json"
    per_ds_csv = digen_off_dir / "digen_official_per_dataset.csv"

    t_df = df[_target_mask(df["algorithm"])].copy() if "algorithm" in df.columns else df.copy()
    if t_df.empty:
        t_df = df.copy()
    alg_name = str(t_df["algorithm"].iloc[0]) if "algorithm" in t_df.columns and len(t_df) else "HROCH2"
    n_ds = int(t_df["dataset"].nunique())
    ops_used = (
        str(t_df["operations"].dropna().iloc[0])
        if "operations" in t_df.columns and t_df["operations"].notna().any()
        else "add,sub,mul,div,min,max,lt,gt,lte,gte,f_xor,f_nxor"
    )

    # Load or construct exact 9-method comparison (target + 8 official tuned DIGEN classifiers from chartsdata.pkl)
    lb_df: pd.DataFrame | None = None
    merged_df: pd.DataFrame | None = None
    h2h_map: dict[str, dict[str, int]] = {}
    if lb_csv.exists():
        lb_df = pd.read_csv(lb_csv)
    if per_ds_csv.exists():
        merged_df = pd.read_csv(per_ds_csv)
    if sum_json.exists():
        try:
            s_obj = _json.loads(sum_json.read_text(encoding="utf-8"))
            h2h_map = dict(s_obj.get("head_to_head_auroc") or {})
        except Exception:
            pass

    if lb_df is None:
        # Fallback: compute exact 9-method leaderboard directly from upstream/digen/digen/chartsdata.pkl if available
        try:
            from benchmarks.bench_digen import DEFAULT_UPSTREAM_DIR, load_official_digen_module

            digen_mod = load_official_digen_module(DEFAULT_UPSTREAM_DIR)
            bench = digen_mod.Benchmark()
            eval_ds = sorted(t_df["dataset"].dropna().astype(str).unique().tolist())
            ref = bench.data[bench.data["dataset"].isin(eval_ds)][
                ["classifier", "dataset", "auroc", "auprc", "f1_score"]
            ].copy()
            ref["is_target"] = False
            t_ds = t_df.groupby("dataset", as_index=False).mean(numeric_only=True)
            t_rows = pd.DataFrame(
                {
                    "classifier": alg_name,
                    "dataset": t_ds["dataset"],
                    "auroc": t_ds["auroc"],
                    "auprc": t_ds["auprc"],
                    "f1_score": t_ds["f1_score"] if "f1_score" in t_ds.columns else t_ds.get("f1_macro", np.nan),
                    "is_target": True,
                }
            )
            merged_df = pd.concat([ref, t_rows], ignore_index=True)
            for col, rcol in (("auroc", "rank_auroc"), ("auprc", "rank_auprc"), ("f1_score", "rank_f1")):
                merged_df[rcol] = merged_df.groupby("dataset")[col].rank(ascending=False, method="min")
            lb_df = (
                merged_df.groupby(["classifier", "is_target"], as_index=False)
                .agg(
                    datasets=("dataset", "nunique"),
                    mean_auroc=("auroc", "mean"),
                    median_auroc=("auroc", "median"),
                    mean_auprc=("auprc", "mean"),
                    mean_f1=("f1_score", "mean"),
                    mean_rank_auroc=("rank_auroc", "mean"),
                    mean_rank_auprc=("rank_auprc", "mean"),
                    mean_rank_f1=("rank_f1", "mean"),
                    wins_rank1=("rank_auroc", lambda s: int((s <= 1.0).sum())),
                )
                .sort_values(["mean_auroc", "mean_rank_auroc"], ascending=[False, True])
                .reset_index(drop=True)
            )
        except Exception:
            lb_df = None

    # Build leaderboard rows & AUROC boxplot
    if lb_df is not None and not lb_df.empty:
        lb_rows = []
        for idx, r in lb_df.iterrows():
            clf_lbl = f"**{r['classifier']}**" if bool(r.get("is_target", False)) else str(r["classifier"])
            lb_rows.append(
                [
                    str(int(idx) + 1),
                    clf_lbl,
                    str(int(r["datasets"])),
                    fmt_num(r["mean_auroc"], 4),
                    fmt_num(r["median_auroc"], 4),
                    fmt_num(r["mean_auprc"], 4),
                    fmt_num(r["mean_f1"], 4),
                    fmt_num(r["mean_rank_auroc"], 2),
                    f"{int(r['wins_rank1'])}/{int(r['datasets'])}",
                ]
            )
        if merged_df is not None and not merged_df.empty:
            fig, ax = plt.subplots(figsize=(8.5, max(4.2, 0.48 * len(lb_df))))
            order = lb_df["classifier"].tolist()
            sns.boxplot(
                data=merged_df,
                y="classifier",
                x="auroc",
                order=order,
                hue="classifier",
                legend=False,
                palette="flare_r",
                ax=ax,
            )
            ax.set_title("DIGEN Official 80/20 Split — AUROC Distribution (Target vs 8 Tuned Baselines)")
            ax.set_xlabel("Test AUROC")
            ax.set_ylabel("")
            _save_fig(fig, fig_dir / "digen_auroc.png")
    else:
        ds = df.groupby(["algorithm", "dataset"], as_index=False).mean(numeric_only=True)
        agg = (
            ds.groupby("algorithm", as_index=False)
            .agg(
                datasets=("dataset", "nunique"),
                auroc=("auroc", "mean"),
                med_auroc=("auroc", "median"),
                auprc=("auprc", "mean"),
                f1=("f1_score" if "f1_score" in ds.columns else "f1_macro", "mean"),
            )
            .sort_values("auroc", ascending=False)
        )
        lb_rows = [
            [
                str(i + 1),
                _bold_if_hroch(str(r["algorithm"])),
                str(int(r["datasets"])),
                fmt_num(r["auroc"], 4),
                fmt_num(r["med_auroc"], 4),
                fmt_num(r["auprc"], 4),
                fmt_num(r["f1"], 4),
                "-",
                "-",
            ]
            for i, (_, r) in enumerate(agg.iterrows())
        ]
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(agg))))
        sns.boxplot(data=ds, y="algorithm", x="auroc", order=agg["algorithm"].tolist(), hue="algorithm", legend=False, palette="flare_r", ax=ax)
        ax.set_title("DIGEN Binary Classification — Per-Dataset AUROC")
        ax.set_xlabel("Test AUROC")
        ax.set_ylabel("")
        _save_fig(fig, fig_dir / "digen_auroc.png")

    # Target summary + unblended Ground-Truth Evaluation table
    t_auroc = float(t_df["auroc"].mean()) if "auroc" in t_df.columns else float("nan")
    t_auprc = float(t_df["auprc"].mean()) if "auprc" in t_df.columns else float("nan")
    t_f1 = float(t_df["f1_score"].mean()) if "f1_score" in t_df.columns else float("nan")
    t_ast = float(t_df["ast_length"].median()) if "ast_length" in t_df.columns else float("nan")
    t_time = float(t_df["fit_time_s"].mean()) if "fit_time_s" in t_df.columns else float("nan")

    has_gt = "gt_agreement" in t_df.columns and t_df["gt_agreement"].notna().any()
    gt_section: list[str] = []
    gt_exec_part = ""
    if has_gt:
        gt_agree = float(t_df["gt_agreement"].mean())
        gt_auc = float(t_df["gt_auroc"].mean()) if "gt_auroc" in t_df.columns else float("nan")
        feat_exact_n = int(t_df["feature_exact"].fillna(0).sum()) if "feature_exact" in t_df.columns else 0
        feat_exact_pct = 100.0 * feat_exact_n / max(len(t_df), 1)
        feat_f1 = float(t_df["feature_f1"].mean()) if "feature_f1" in t_df.columns else float("nan")
        sym_n = int(t_df["symbolic_exact"].fillna(0).sum()) if "symbolic_exact" in t_df.columns else 0
        sym_pct = 100.0 * sym_n / max(len(t_df), 1)
        gt_exec_part = f", GT-Agree={fmt_num(gt_agree, 4)}, SymExact={sym_n}/{len(t_df)}"
        gt_section = [
            "### Ground-Truth Formula Recovery (Unblended, Official `digen/stats.csv`)",
            "",
            "> Evaluated on **10,000 unseen $\\mathcal{N}(0, I_{10})$ draws** per dataset against the noiseless DIGEN generative formula (`gt_agreement`, `gt_auroc`), active variable recovery (`feature_exact`, `feature_f1`, stripping dead GP introns), and **strict pure-SymPy symbolic boundary equivalence** (`symbolic_exact`, `count_ops <= 60`, DIGEN-native operators only, zero numeric fallback).",
            "",
            md_table(
                [
                    "Algorithm",
                    "Datasets",
                    "GT Agreement (10k OOS)",
                    "GT AUROC (10k OOS)",
                    "Exact Active Features",
                    "Mean Feature F1",
                    "SymPy Exact",
                    "Med AST",
                    "Mean Time (s)",
                ],
                [
                    [
                        f"**{alg_name}**",
                        str(n_ds),
                        fmt_num(gt_agree, 4),
                        fmt_num(gt_auc, 4),
                        f"{feat_exact_n}/{len(t_df)} ({feat_exact_pct:.1f}%)",
                        fmt_num(feat_f1, 4),
                        f"{sym_n}/{len(t_df)} ({sym_pct:.1f}%)",
                        fmt_num(t_ast, 1),
                        fmt_num(t_time, 2),
                    ]
                ],
                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
            "",
        ]

    h2h_section: list[str] = []
    if h2h_map:
        h2h_rows = [
            [clf, str(st["wins"]), str(st["ties"]), str(st["losses"])]
            for clf, st in h2h_map.items()
        ]
        h2h_section = [
            f"### Head-to-Head AUROC Record (`{alg_name}` vs Official 8 Tuned Classifiers)",
            "",
            md_table(
                ["Official DIGEN Baseline (200 Optuna Trials)", "Target Wins", "Ties", "Target Losses"],
                h2h_rows,
                ["---", "---:", "---:", "---:"],
            ),
            "",
        ]

    # Executive summary row
    best_ref = "XGBClassifier (0.9568)"
    if lb_df is not None and not lb_df.empty:
        non_t = lb_df[~lb_df["is_target"].astype(bool)]
        if not non_t.empty:
            best_ref = f"{non_t.iloc[0]['classifier']} ({fmt_num(non_t.iloc[0]['mean_auroc'], 4)})"
    exec_row = [
        "DIGEN (Official 40 + GT)",
        str(n_ds),
        f"AUROC={fmt_num(t_auroc, 4)}, F1={fmt_num(t_f1, 4)}{gt_exec_part}",
        best_ref,
        fmt_num(t_ast, 1),
    ]

    official_plots: list[str] = []
    for fname, cap in (
        ("digen_auroc.png", "DIGEN Official AUROC Comparison"),
        ("digen_official_heatmap.png", "DIGEN Official Clustermap Heatmap (digen.Benchmark.plot_heatmap)"),
        ("digen_official_parallel_coordinates.png", "DIGEN Official Parallel Coordinates (digen.Benchmark.plot_parallel_coordinates)"),
        ("digen_official_roc.png", "DIGEN Official ROC Curves (digen.Benchmark.plot_roc)"),
        ("digen_official_prc.png", "DIGEN Official PRC Curves (digen.Benchmark.plot_prc)"),
    ):
        if (fig_dir / fname).exists():
            official_plots.extend([f"![{cap}](figs/{fname})", ""])

    lines = [
        f"## DIGEN Binary Classification Benchmark ({cite('digen2022')})",
        "",
        f"> **Protocol**: Official `upstream/digen` (`EpistasisLab/digen`) `digen.Benchmark.evaluate()` on all 40 HIBACHI generative binary classification datasets ({cite('digen2022')}) using each dataset's official `random_state` stratified 80/20 holdout split and official `auroc`, `auprc`, and `f1_score` metrics, compared 1:1 against all 8 tuned official ML baselines in `upstream/digen/digen/chartsdata.pkl` (200 Optuna trials each). Target operator set matches DIGEN's 12 primitives: `{ops_used}`.",
        "",
        "### Official 9-Method Leaderboard (Identical 80/20 Splits via `digen.Benchmark.evaluate()`)",
        "",
        md_table(
            ["Rank", "Classifier", "Datasets", "Mean AUROC", "Median AUROC", "Mean AUPRC", "Mean F1", "Mean AUROC Rank", "#1 Wins"],
            lb_rows,
            ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        *gt_section,
        *h2h_section,
        *official_plots,
        "### Published Official Reference Summary (`upstream/digen/digen/chartsdata.pkl`, All 40 Datasets)",
        "",
        md_table(
            ["Official Classifier", "Mean AUROC", "Mean AUPRC", "Mean F1", "Tuning Budget", "Reference"],
            DIGEN_PUBLISHED_TABLE,
            ["---", "---:", "---:", "---:", "---", "---"],
        ),
        "",
    ]
    return "\n".join(lines), exec_row


def section_pmlb_clf(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    lines = [
        f"## PMLB Classification Benchmark — Binary & Multiclass ({cite('pmlb2021')})",
        "",
        f"> **Protocol**: Curated real-world & synthetic tabular classification datasets from Penn Machine Learning Benchmarks v1.0 ({cite('pmlb2021')}, `p <= 100`, `classes <= 10`). Stratified 75/25 split; automatic `class_weight='balanced'` when class imbalance ratio $\\ge 2.0$, evaluated on identical splits against `LogisticRegression`, `RandomForest`, and `HistGradientBoosting`.",
        "",
    ]
    exec_parts: list[str] = []
    total_ds = int(df["dataset"].nunique())
    med_ast = float("nan")
    best_base = "-"

    for tg in ("binary", "multiclass"):
        sub = df[df["task_group"] == tg]
        if sub.empty:
            continue
        ds = sub.groupby(["algorithm", "dataset"], as_index=False).mean(numeric_only=True)
        agg = (
            ds.groupby("algorithm", as_index=False)
            .agg(
                datasets=("dataset", "nunique"),
                auroc=("auroc", "mean"),
                bal_acc=("balanced_accuracy", "mean"),
                f1=("f1_macro", "mean"),
                logloss=("log_loss", "mean"),
                ast=("ast_length", "median"),
                time_s=("fit_time_s", "mean"),
            )
            .sort_values("bal_acc", ascending=False)
        )
        rows = [
            [
                _bold_if_hroch(str(r["algorithm"])),
                str(int(r["datasets"])),
                fmt_num(r["auroc"], 4),
                fmt_num(r["bal_acc"], 4),
                fmt_num(r["f1"], 4),
                fmt_num(r["logloss"], 4),
                fmt_num(r["ast"], 1),
                fmt_num(r["time_s"], 2),
            ]
            for _, r in agg.iterrows()
        ]
        lines.append(f"### PMLB — {tg.title()} ({int(sub['dataset'].nunique())} datasets)")
        lines.append("")
        lines.append(
            md_table(
                ["Algorithm", "Datasets", "Mean AUROC", "Mean Bal. Acc", "Mean Macro-F1", "Mean Log-Loss", "Med AST", "Mean Time (s)"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            )
        )
        lines.append("")

        t_mask = _target_mask(agg["algorithm"])
        h_df = agg[t_mask]
        b_df = agg[~t_mask]
        if len(h_df):
            exec_parts.append(f"{tg[:3]} BalAcc={fmt_num(h_df.iloc[0]['bal_acc'], 3)}")
            if np.isnan(med_ast):
                med_ast = float(h_df.iloc[0]["ast"])
        if len(b_df) and tg == "binary":
            best_base = f"{b_df.iloc[0]['algorithm']} ({fmt_num(b_df.iloc[0]['bal_acc'], 3)})"

    ds_all = df.groupby(["algorithm", "dataset", "task_group"], as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=ds_all, y="algorithm", x="balanced_accuracy", hue="task_group", palette="Set2", ax=ax)
    ax.set_title("PMLB Classification — Balanced Accuracy (Binary vs Multiclass)")
    ax.set_xlabel("Test Balanced Accuracy")
    ax.set_ylabel("")
    _save_fig(fig, fig_dir / "pmlb_clf_bal_acc.png")
    lines.extend(["![PMLB Balanced Accuracy](figs/pmlb_clf_bal_acc.png)", ""])

    exec_row = ["PMLB Classification", str(total_ds), ", ".join(exec_parts) or "-", best_base, fmt_num(med_ast, 1)]
    return "\n".join(lines), exec_row


def section_apo(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    lengths = [1, 3, 5, 7, 9, 15, 21, 31]
    modes = sorted(df["ops_mode"].unique().tolist())

    curve_rows = []
    plot_data = []
    alg_tag = str(df["algorithm"].iloc[0]) if "algorithm" in df.columns and len(df) else "Evaluated"
    for L in lengths:
        apo_col = f"apo_L{L}"
        apo_val = float(df[apo_col].mean()) if apo_col in df.columns else float("nan")
        row = [str(L), fmt_num(apo_val, 4)]
        if np.isfinite(apo_val):
            plot_data.append({"L": L, "Mode": "APO-8 Ceiling", "Mean R2": apo_val})
        for mode in modes:
            sub = df[df["ops_mode"] == mode]
            val = float(sub[f"r2_L{L}"].mean()) if f"r2_L{L}" in sub.columns else float("nan")
            pct = f" ({100.0 * val / apo_val:.1f}%)" if (np.isfinite(apo_val) and apo_val > 0 and np.isfinite(val)) else ""
            row.append(fmt_num(val, 4) + pct)
            if np.isfinite(val):
                plot_data.append({"L": L, "Mode": f"{alg_tag} ({mode})", "Mean R2": val})
        curve_rows.append(row)

    headers = ["Max AST Length `L`", "APO-8 Ceiling"] + [f"**{alg_tag} (`{m}`)**" for m in modes]
    align = ["---:", "---:"] + ["---:"] * len(modes)

    oos_rows = []
    for mode in modes:
        sub = df[df["ops_mode"] == mode]
        oos_rows.append(
            [
                f"**{alg_tag} (`{mode}`)**",
                str(int(sub["dataset"].nunique())),
                fmt_num(sub["oos_r2"].median(), 4),
                fmt_num(sub["oos_r2_zero"].mean(), 4),
                fmt_num(sub["oos_ast_length"].median(), 1),
                fmt_num(sub["full_time_s"].mean(), 2),
            ]
        )

    if plot_data:
        pdf = pd.DataFrame(plot_data)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.lineplot(data=pdf, x="L", y="Mean R2", hue="Mode", marker="o", ax=ax)
        ax.set_title("APO Benchmark — Mean R² vs Max AST Length L")
        ax.set_xlabel("Max AST Length (L)")
        ax.set_ylabel("Mean R² (standardized)")
        _save_fig(fig, fig_dir / "apo_pareto_curve.png")

    sub0 = df[df["ops_mode"] == ("default" if "default" in modes else modes[0])]
    r9 = float(sub0["r2_L9"].mean()) if "r2_L9" in sub0.columns else float("nan")
    a9 = float(sub0["apo_L9"].mean()) if "apo_L9" in sub0.columns else float("nan")
    pct9 = f"{100.0 * r9 / a9:.1f}%" if (np.isfinite(a9) and a9 > 0) else "-"
    exec_row = [
        "APO Fronts (ICML'25)",
        str(int(sub0["dataset"].nunique())),
        f"L<=9: {fmt_num(r9, 3)} ({pct9} APO), OOS med R²={fmt_num(sub0['oos_r2'].median(), 3)}",
        f"APO-8 L<=9 ({fmt_num(a9, 3)})",
        fmt_num(sub0["oos_ast_length"].median(), 1),
    ]

    lines = [
        f"## APO Absolute Pareto-Optimal Fronts ({cite('apo2025')})",
        "",
        f"> **Protocol**: Evaluates the entire discovered Pareto front against the **exact exhaustive mathematical ceiling** (`APO-8`, optimized with 8 numerical solvers up to AST length $L \\le 9$) across 34 standardized SRBench datasets ({cite('apo2025')}). Mode A measures percentage of the theoretical APO-8 $R^2$ ceiling achieved on full standardized data (exact APOFront protocol); Mode B measures 75/25 out-of-sample generalization.",
        "",
        "### Mode A: Full Standardized Mean $R^2$ vs Exact APO-8 Exhaustive Ceiling",
        "",
        md_table(headers, curve_rows, align),
        "",
        "### Mode B: Out-of-Sample 75/25 Split",
        "",
        md_table(
            ["Mode", "Datasets", "Median OOS $R^2$", "Mean OOS $R^2_{\\ge 0}$", "Med OOS AST", "Mean Time (s)"],
            oos_rows,
            ["---", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "![APO Pareto Curve](figs/apo_pareto_curve.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_papers(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    lines = [
        "## Real-World Peer-Reviewed Scientific Papers Benchmark",
        "",
        f"> **Protocol**: Direct reproduction of 8 peer-reviewed domain studies — perovskite stability ({cite('bartel2019')}), clinical & cancer multi-omics with $P \\gg N$ ({cite('christensen2022')}), aqueous solubility ESOL ({cite('delaney2004')}), turbulent rough-wall drag OOD, and RCP4.5 climate NPP OOD. For wide omics ($P > 64$), `hroch2.dependence_screen` selects top-32 features strictly inside the training fold to prevent data leakage.",
        "",
    ]
    reg_df = df[(df["task"] == "regression") & (df["algorithm"] != "ERROR")]
    clf_df = df[(df["task"] == "classification") & (df["algorithm"] != "ERROR")]

    if not reg_df.empty:
        rows = []
        for ds_name, grp in reg_df.groupby("dataset"):
            h = grp[grp["algorithm"].str.startswith("HROCH2")].iloc[0]
            ridge = grp[grp["algorithm"] == "RidgeCV"]
            rf = grp[grp["algorithm"] == "RandomForest"]
            rows.append(
                [
                    f"`{ds_name}`",
                    f"**R²={fmt_num(h['r2'], 3)}** / RMSE={fmt_num(h['rmse'], 3)}",
                    fmt_num(h["ast_length"], 0),
                    fmt_num(ridge.iloc[0]["r2"], 3) if len(ridge) else "-",
                    fmt_num(rf.iloc[0]["r2"], 3) if len(rf) else "-",
                    str(h["paper_ref"]),
                ]
            )
        lines.append("### Scientific Regression Cases")
        lines.append("")
        lines.append(
            md_table(
                ["Case", "**HROCH2 Test**", "AST", "RidgeCV $R^2$", "RF $R^2$", "Paper Reference"],
                rows,
                ["---", "---", "---:", "---:", "---:", "---"],
            )
        )
        lines.append("")

    if not clf_df.empty:
        rows = []
        for ds_name, grp in clf_df.groupby("dataset"):
            h = grp[grp["algorithm"].str.startswith("HROCH2")].iloc[0]
            lr = grp[grp["algorithm"] == "LogReg"]
            rf = grp[grp["algorithm"] == "RandomForest"]
            rows.append(
                [
                    f"`{ds_name}`",
                    f"**AUC={fmt_num(h['auroc'], 3)}** / Acc={fmt_num(h['accuracy'], 3)}",
                    fmt_num(h["ast_length"], 0),
                    fmt_num(lr.iloc[0]["auroc"], 3) if len(lr) else "-",
                    fmt_num(rf.iloc[0]["auroc"], 3) if len(rf) else "-",
                    str(h["paper_ref"]),
                ]
            )
        lines.append("### Scientific Classification & Wide Omics Cases")
        lines.append("")
        lines.append(
            md_table(
                ["Case", "**HROCH2 Test**", "AST", "LogReg AUC", "RF AUC", "Paper Reference"],
                rows,
                ["---", "---", "---:", "---:", "---:", "---"],
            )
        )
        lines.append("")

    if not reg_df.empty or not clf_df.empty:
        plot_rows: list[dict] = []
        for _, r in reg_df.iterrows():
            val = float(r.get("r2_zero", max(0.0, float(r.get("r2", float("nan"))))))
            if np.isfinite(val):
                plot_rows.append({"Dataset": str(r["dataset"]), "Algorithm": str(r["algorithm"]), "Score": val})
        for _, r in clf_df.iterrows():
            val = float(r.get("auroc", float("nan")))
            if np.isfinite(val):
                plot_rows.append({"Dataset": str(r["dataset"]), "Algorithm": str(r["algorithm"]), "Score": val})
        if plot_rows:
            pdf = pd.DataFrame(plot_rows)
            fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.5 * pdf["Dataset"].nunique())))
            sns.barplot(data=pdf, y="Dataset", x="Score", hue="Algorithm", ax=ax)
            ax.set_xlim(0.0, 1.05)
            ax.set_title("Scientific Papers Benchmark — Test R² (Reg) / AUROC (Clf)")
            ax.set_xlabel("Test Score (R² ≥ 0 or AUROC)")
            ax.set_ylabel("")
            _save_fig(fig, fig_dir / "papers_summary.png")
            lines.extend(["![Scientific Papers Summary](figs/papers_summary.png)", ""])

    h_reg = reg_df[reg_df["algorithm"].str.startswith("HROCH2")]
    h_clf = clf_df[clf_df["algorithm"].str.startswith("HROCH2")]
    summary_parts = []
    if len(h_reg):
        summary_parts.append(f"Reg med R²={fmt_num(h_reg['r2'].median(), 3)}")
    if len(h_clf):
        summary_parts.append(f"Clf med AUC={fmt_num(h_clf['auroc'].median(), 3)}")
    all_h = pd.concat([h_reg, h_clf], ignore_index=True)
    exec_row = [
        "Scientific Papers",
        str(int(df["dataset"].nunique())),
        ", ".join(summary_parts) or "-",
        "Ridge/LogReg/RF + Paper",
        fmt_num(all_h["ast_length"].median(), 1) if len(all_h) else "-",
    ]
    return "\n".join(lines), exec_row


def section_survival(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    ds = df.groupby(["dataset", "algorithm"], as_index=False).mean(numeric_only=True)
    piv = ds.pivot(index="dataset", columns="algorithm", values="c_index")
    algs = sorted(piv.columns.tolist(), key=lambda a: (0 if a.startswith("HROCH2") else 1, a))

    rows = []
    for ds_name, r in piv.iterrows():
        h_sub = ds[(ds["dataset"] == ds_name) & (ds["algorithm"].str.startswith("HROCH2"))]
        ast_s = fmt_num(h_sub["ast_length"].mean(), 1) if len(h_sub) else "-"
        rows.append([f"`{ds_name}`"] + [fmt_num(r.get(a, np.nan), 4) for a in algs] + [ast_s])

    mean_row = ["**Mean C-index**"] + [f"**{fmt_num(piv[a].mean(), 4)}**" for a in algs] + [
        fmt_num(df[df["algorithm"].str.startswith("HROCH2")]["ast_length"].median(), 1)
    ]
    rows.append(mean_row)

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(piv))))
    sns.barplot(data=ds, y="dataset", x="c_index", hue="algorithm", palette="viridis", ax=ax)
    ax.set_xlim(0.45, 1.0)
    ax.set_title("Survival Analysis — Out-of-Sample Harrell's C-index")
    ax.set_xlabel("Harrell's C-index")
    ax.set_ylabel("")
    _save_fig(fig, fig_dir / "survival_cindex.png")

    h_alg = algs[0]
    base_algs = [a for a in algs if not a.startswith("HROCH2")]
    best_b = max(base_algs, key=lambda a: piv[a].mean()) if base_algs else None
    exec_row = [
        "Survival Analysis",
        str(int(df["dataset"].nunique())),
        f"Mean C-index={fmt_num(piv[h_alg].mean(), 4)}",
        f"{best_b} ({fmt_num(piv[best_b].mean(), 4)})" if best_b else "-",
        fmt_num(df[df["algorithm"].str.startswith("HROCH2")]["ast_length"].median(), 1),
    ]

    lines = [
        f"## Survival Analysis Benchmark (`SymbolicSurvival`, {cite('cox1972')})",
        "",
        f"> **Protocol**: Out-of-sample **Harrell's Concordance Index (C-index)** under right censoring on 6 standard clinical survival cohorts from R `survival` (`veteran`, `gbsg`, `pbc`, `flchain`, `lung`, `rotterdam`) plus 2 nonlinear proportional-hazards benchmarks where linear Cox models ({cite('cox1972')}) underfit.",
        "",
        md_table(
            ["Dataset"] + [_bold_if_hroch(a) for a in algs] + ["HROCH2 Med AST"],
            rows,
            ["---"] + ["---:"] * (len(algs) + 1),
        ),
        "",
        "![Survival Harrell C-index](figs/survival_cindex.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_dependence(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    lines = [
        f"## Nonlinear Dependence & High-Dimensional Screening ({cite('chatterjee2021')})",
        "",
        f"> **Protocol**: Compares `hroch2.nonlinear_dependence` ($\\psi_W$) and `hroch2.xicor` ({cite('chatterjee2021')}) against Pearson $|r|$, Spearman $|\\rho|$, and kNN Mutual Information across 8 functional/non-monotonic topologies, plus high-dimensional active-feature detection AUROC, Recall@10, and wall-clock latency (`ms`).",
        "",
    ]
    pat = df[df["part"] == "patterns"]
    scr = df[df["part"] == "screening"]

    if not pat.empty:
        # Show score at moderate noise (0.25 if present, else lowest nonzero or 0.0).
        avail_n = sorted(pat["noise"].unique().tolist())
        show_n = 0.25 if 0.25 in avail_n else avail_n[-1]
        sub = pat[pat["noise"] == show_n].groupby(["pattern", "method"], as_index=False)["score"].mean()
        piv = sub.pivot(index="pattern", columns="method", values="score")
        methods = [m for m in ("hroch2_psi", "hroch2_xicor", "mutual_info", "abs_spearman", "abs_pearson") if m in piv.columns]
        rows = [[f"`{p}`"] + [fmt_num(piv.loc[p, m], 3) for m in methods] for p in piv.index]
        lines.append(f"### Dependence Patterns (noise = {show_n:g})")
        lines.append("")
        lines.append(md_table(["Pattern"] + [f"`{m}`" for m in methods], rows, ["---"] + ["---:"] * len(methods)))
        lines.append("")

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sns.barplot(data=sub, x="pattern", y="score", hue="method", ax=ax)
        ax.set_title(f"Nonlinear Dependence Sensitivity (noise={show_n:g})")
        ax.tick_params(axis="x", rotation=25)
        _save_fig(fig, fig_dir / "dependence_patterns.png")
        lines.extend(["![Dependence Patterns](figs/dependence_patterns.png)", ""])

    exec_metric = "-"
    best_b = "-"
    if not scr.empty:
        agg = scr.groupby("method", as_index=False).agg(
            auroc=("auroc", "mean"),
            recall10=("recall_at_10", "mean"),
            ms=("runtime_ms", "median"),
        ).sort_values("auroc", ascending=False)
        rows = [
            [
                _bold_if_hroch(str(r["method"])),
                fmt_num(r["auroc"], 4),
                fmt_num(r["recall10"], 3),
                fmt_num(r["ms"], 1),
            ]
            for _, r in agg.iterrows()
        ]
        lines.append("### High-Dimensional Nonlinear Screening")
        lines.append("")
        lines.append(
            md_table(
                ["Method", "Detection AUROC", "Recall@10", "Median Time (ms)"],
                rows,
                ["---", "---:", "---:", "---:"],
            )
        )
        lines.append("")

        h_s = agg[agg["method"].str.startswith("hroch2_")]
        b_s = agg[~agg["method"].str.startswith("hroch2_")]
        if len(h_s):
            exec_metric = f"{h_s.iloc[0]['method']}: AUROC={fmt_num(h_s.iloc[0]['auroc'], 4)} ({fmt_num(h_s.iloc[0]['ms'], 1)} ms)"
        if len(b_s):
            best_b = f"{b_s.iloc[0]['method']} ({fmt_num(b_s.iloc[0]['auroc'], 4)}, {fmt_num(b_s.iloc[0]['ms'], 1)} ms)"

    exec_row = ["Dependence Screening", "8 pat + HD", exec_metric, best_b, "-"]
    return "\n".join(lines), exec_row


def section_boolean(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    piv = df.pivot_table(index="dataset", columns="algorithm", values="accuracy", aggfunc="mean")
    algs = sorted(piv.columns.tolist(), key=lambda a: (0 if a.startswith("HROCH2") else 1, a))
    rows = []
    for ds_name in piv.index:
        h_f = df[(df["dataset"] == ds_name) & (df["algorithm"].str.contains("FUZZY"))]
        ast_s = fmt_num(h_f["ast_length"].mean(), 1) if len(h_f) else "-"
        rows.append([f"`{ds_name}`"] + [fmt_num(piv.loc[ds_name, a], 4) for a in algs] + [ast_s])
    rows.append(
        ["**Mean Accuracy**"]
        + [f"**{fmt_num(piv[a].mean(), 4)}**" for a in algs]
        + [fmt_num(df[df["algorithm"].str.contains("FUZZY")]["ast_length"].median(), 1)]
    )

    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.55 * len(piv))))
    sns.barplot(data=df, y="dataset", x="accuracy", hue="algorithm", ax=ax)
    ax.set_xlim(0.4, 1.05)
    ax.set_title("Boolean & Fuzzy Logic Classification — Test Accuracy")
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel("")
    _save_fig(fig, fig_dir / "boolean_accuracy.png")

    h_f_alg = next((a for a in algs if "FUZZY" in a), algs[0])
    base_algs = [a for a in algs if not a.startswith("HROCH2")]
    best_b = max(base_algs, key=lambda a: piv[a].mean()) if base_algs else None
    exec_row = [
        "Boolean / Fuzzy Logic",
        str(int(df["dataset"].nunique())),
        f"Mean Acc={fmt_num(piv[h_f_alg].mean(), 4)}",
        f"{best_b} ({fmt_num(piv[best_b].mean(), 4)})" if best_b else "-",
        fmt_num(df[df["algorithm"] == h_f_alg]["ast_length"].median(), 1),
    ]

    lines = [
        "## Boolean & Fuzzy Logic Classification Benchmark",
        "",
        "> **Protocol**: Evaluates exact discrete & continuous fuzzy-logic synthesis (`operations='fuzzy_all'` vs `'default'`) against `DecisionTree` and `RandomForest` on UCI MONK 1-3 problems and canonical k-bit Parity (XOR), 6-bit Multiplexer, Majority, and DNF circuits with distractor bits.",
        "",
        md_table(
            ["Dataset"] + [_bold_if_hroch(a) for a in algs] + ["Fuzzy AST"],
            rows,
            ["---"] + ["---:"] * (len(algs) + 1),
        ),
        "",
        "![Boolean & Fuzzy Logic Accuracy](figs/boolean_accuracy.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_approx(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    rows = []
    for _, r in df.sort_values(["function", "profile"]).iterrows():
        rows.append(
            [
                f"`{r['function']}`",
                f"`{r['profile']}`",
                f"{r['max_error']:.2e}",
                f"{r['rmse']:.2e}",
                fmt_num(r["weighted_cost"], 1),
                fmt_num(r["ast_length"], 0),
                f"`{str(r['equation'])[:80]}`",
            ]
        )

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.barplot(data=df, x="function", y="max_error", hue="profile", ax=ax)
    ax.set_yscale("log")
    ax.set_title("Hardware Function Approximation — Max Absolute Error ($L_\\infty$)")
    ax.tick_params(axis="x", rotation=30)
    _save_fig(fig, fig_dir / "approx_linf.png")

    med_err = float(df["max_error"].median())
    exec_row = [
        "Function Approx ($L_\\infty$)",
        str(int(df["function"].nunique())),
        f"Med $L_\\infty$={med_err:.2e}",
        "op_weights (poly vs rat)",
        fmt_num(df["ast_length"].median(), 1),
    ]

    lines = [
        "## Hardware-Friendly Function Approximation (`max_error` + `op_weights`)",
        "",
        "> **Protocol**: Minimax ($L_\\infty$, `loss='max_error'`) approximation of 10 elementary transcendental/algebraic functions using instruction-cost-weighted AST complexity (`op_weights`: polynomial-only vs division-penalized rational profiles), evaluated on a dense 1,024-point test grid.",
        "",
        md_table(
            ["Function", "Profile", "Max Error ($L_\\infty$)", "RMSE", "Weighted Cost", "AST", "Formula"],
            rows,
            ["---", "---", "---:", "---:", "---:", "---:", "---"],
        ),
        "",
        "![Function Approximation Max Error](figs/approx_linf.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_classic_sr(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    alg_name = str(df["algorithm"].iloc[0])
    agg = (
        df.groupby("family", as_index=False)
        .agg(
            equations=("dataset", "nunique"),
            exact_pct=("exact_recovery", lambda s: 100.0 * float(np.mean(s))),
            nmse10_pct=("nmse_1e10", lambda s: 100.0 * float(np.mean(s))),
            med_r2=("r2", "median"),
            med_ast=("ast_length", "median"),
            med_s=("fit_time_s", "mean"),
        )
        .sort_values("family")
    )
    rows = [
        [
            f"`{r['family']}`",
            str(int(r["equations"])),
            f"**{fmt_num(r['exact_pct'], 1)}%**",
            f"{fmt_num(r['nmse10_pct'], 1)}%",
            fmt_num(r["med_r2"], 5),
            fmt_num(r["med_ast"], 1),
            fmt_num(r["med_s"], 2),
        ]
        for _, r in agg.iterrows()
    ]
    tot_exact = 100.0 * float(df["exact_recovery"].mean())
    tot_nmse = 100.0 * float(df["nmse_1e10"].mean())
    rows.append(
        [
            "**Overall**",
            str(int(df["dataset"].nunique())),
            f"**{tot_exact:.1f}%**",
            f"**{tot_nmse:.1f}%**",
            fmt_num(df["r2"].median(), 5),
            fmt_num(df["ast_length"].median(), 1),
            fmt_num(df["fit_time_s"].mean(), 2),
        ]
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    sns.barplot(data=agg, x="family", y="exact_pct", hue="family", legend=False, palette="crest", ax=ax)
    ax.set_ylim(0, 105)
    ax.set_title(f"Classic SR Suite ({alg_name}) — Exact Symbolic Recovery (%)")
    ax.set_ylabel("Exact Recovery (%)")
    ax.set_xlabel("")
    _save_fig(fig, fig_dir / "classic_sr_recovery.png")

    exec_row = [
        "Classic SR (Nguyen/Livermore/...)",
        str(int(df["dataset"].nunique())),
        f"Exact={tot_exact:.1f}%, NMSE<1e-10={tot_nmse:.1f}%",
        "DSR/uDSR/PySR lit.",
        fmt_num(df["ast_length"].median(), 1),
    ]
    alg_label = _alg_heading_label(df)
    lines = [
        f"## Classic Symbolic Regression Suite ({alg_label})",
        "",
        f"> **Protocol**: 55 canonical noiseless SR benchmarks (Nguyen 1-12, Nguyen-c, Livermore 1-22, Constant 1-8, Keijzer, Vladislavleva, Korns, Pagie, Jin) using standard domain intervals ({cite('dsr2021')}, {cite('nggp2021')}, {cite('udsr2022')}). Strict Exact Recovery verifies algebraic equivalence via SymPy (`simplify(pred - gt) == 0`) alongside numerical recovery (`NMSE < 1e-10`).",
        "",
        f"### Measured Results — {alg_label} (This Run)",
        "",
        md_table(
            ["Family", "Equations", "Exact Recovery", "NMSE < 1e-10", "Med $R^2$", "Med AST", "Mean Time (s)"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "### Published Literature Reference (Nguyen-12 & Livermore-22 Recovery Rates)",
        "",
        md_table(
            ["Published Method", "Nguyen Avg (%)", "Livermore Avg (%)", "Reported Compute Budget", "Reference"],
            CLASSIC_SR_PUBLISHED_TABLE,
            ["---", "---:", "---:", "---", "---"],
        ),
        "",
        "![Classic SR Exact Recovery](figs/classic_sr_recovery.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_srsd(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    alg_name = str(df["algorithm"].iloc[0])
    tier_order = {"easy": 0, "medium": 1, "hard": 2}
    agg = (
        df.groupby(["tier", "is_dummy"], as_index=False)
        .agg(
            equations=("dataset", "nunique"),
            mean_ned=("ned", "mean") if "ned" in df.columns else ("r2", lambda _: float("nan")),
            sol_pct=("exact_solution", lambda s: 100.0 * float(np.mean(s))) if "exact_solution" in df.columns else ("r2_999", lambda _: float("nan")),
            r2_999_pct=("r2_999", lambda s: 100.0 * float(np.mean(s))),
            zero_dum_pct=("zero_dummy", lambda s: 100.0 * float(s.dropna().mean()) if s.notna().any() else float("nan")) if "zero_dummy" in df.columns else ("r2", lambda _: float("nan")),
            var_f1=("var_f1", "mean") if "var_f1" in df.columns else ("r2", lambda _: float("nan")),
            med_ast=("ast_length", "median"),
        )
    )
    agg["_ord"] = agg["tier"].map(lambda t: tier_order.get(str(t), 9))
    agg = agg.sort_values(["is_dummy", "_ord"]).drop(columns=["_ord"])

    rows = [
        [
            f"`{r['tier']}`" + (" (+dummy)" if int(r["is_dummy"]) else ""),
            str(int(r["equations"])),
            f"**{fmt_num(r['mean_ned'], 3)}**",
            f"**{fmt_num(r['sol_pct'], 1)}%**",
            f"{fmt_num(r['r2_999_pct'], 1)}%",
            f"{fmt_num(r['zero_dum_pct'], 1)}%" if int(r["is_dummy"]) and np.isfinite(r["zero_dum_pct"]) else "-",
            fmt_num(r["var_f1"], 3),
            fmt_num(r["med_ast"], 1),
        ]
        for _, r in agg.iterrows()
    ]

    if "ned" in df.columns:
        plot_df = agg.copy()
        plot_df["Variant"] = plot_df["is_dummy"].map(lambda d: "+Dummy Vars" if int(d) else "Clean")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
        sns.barplot(data=plot_df, x="tier", y="mean_ned", hue="Variant", ax=axes[0])
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("SRSD-Feynman — Mean NED (lower is better)")
        axes[0].set_ylabel("Normalized Edit Distance (NED)")
        axes[0].set_xlabel("")
        sns.barplot(data=plot_df, x="tier", y="sol_pct", hue="Variant", ax=axes[1])
        axes[1].set_ylim(0, 105)
        axes[1].set_title("SRSD-Feynman — Solution Rate (%)")
        axes[1].set_ylabel("Exact Solution Rate (%)")
        axes[1].set_xlabel("")
        _save_fig(fig, fig_dir / "srsd_ned_and_soln.png")

    mean_ned = float(df["ned"].mean()) if "ned" in df.columns else float("nan")
    tot_sol = 100.0 * float(df["exact_solution"].mean()) if "exact_solution" in df.columns else float("nan")
    tot_999 = 100.0 * float(df["r2_999"].mean())
    dum_sub = df[df["is_dummy"] == 1]
    z_dum = 100.0 * float(dum_sub["zero_dummy"].mean()) if (len(dum_sub) and "zero_dummy" in df.columns) else float("nan")
    z_txt = f", 0-dummy={z_dum:.0f}%" if np.isfinite(z_dum) else ""

    exec_row = [
        "SRSD-Feynman (arXiv:2206.10540)",
        str(int(df["dataset"].nunique())),
        f"NED={fmt_num(mean_ned, 3)}, Soln={fmt_num(tot_sol, 1)}%, R²>=.999={tot_999:.1f}%{z_txt}",
        "Realistic scales + dummy",
        fmt_num(df["ast_length"].median(), 1),
    ]
    alg_label = _alg_heading_label(df)
    lines = [
        f"## SRSD-Feynman Benchmark — {cite('srsd2024')} ({alg_label})",
        "",
        f"> **Protocol**: Official SRSD-Feynman datasets from HuggingFace (`yoshitomo-matsubara/srsd-feynman_*`, {cite('srsd2024')}): 30 Easy + 40 Medium + 50 Hard physics laws sampled over realistic physical orders of magnitude ($10^{{-30}}..10^{{30}}$), evaluated both clean and with injected irrelevant dummy variables (`+dummy`). Structural **Normalized Edit Distance (NED)** is computed via Zhang-Shasha tree edit distance on constant-skeletonized SymPy trees (`0.000` = exact structural recovery).",
        "",
        f"### Measured Results — {alg_label} (This Run)",
        "",
        md_table(
            ["Tier", "Equations", "Mean NED (↓)", "Exact Soln (↑)", "$R^2 \\ge 0.999$", "Zero-Dummy (↑)", "Var F1 (↑)", "Med AST"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "### Published Literature Reference on Clean SRSD-Feynman (Table 4 / Sec. 5 of Matsubara et al.)",
        "",
        md_table(
            ["Published Method", "Easy $R^2>.999$", "Med $R^2>.999$", "Hard $R^2>.999$", "Easy NED (↓)", "Hard NED (↓)", "Reported Budget", "Reference"],
            SRSD_PUBLISHED_TABLE,
            ["---", "---:", "---:", "---:", "---:", "---:", "---", "---"],
        ),
        "",
        "![SRSD NED and Solution Rate](figs/srsd_ned_and_soln.png)",
        "",
    ]
    return "\n".join(lines), exec_row


def section_gecco(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    out_dir = fig_dir.parent
    alg_name = str(df["algorithm"].iloc[0])

    # Check if official GECCO 2022 Zenodo 6842176 notebooks have already been evaluated into out_dir
    lb0_path = out_dir / "gecco2022_stage0_leaderboard.csv"
    lb1_path = out_dir / "gecco2022_stage1_leaderboard.csv"
    lb1_task_path = out_dir / "gecco2022_stage1_by_task.csv"
    lb1_fix_path = out_dir / "gecco2022_stage1_bugfixed_leaderboard.csv"
    lb1_fix_task_path = out_dir / "gecco2022_stage1_bugfixed_by_task.csv"
    obj2_path = out_dir / "gecco2022_stage2_objective.csv"
    exp2_path = out_dir / "gecco2022_stage2_expert_baseline.csv"

    lines = [
        f"## GECCO 2022 SRBench Competition ({cite('gecco2022')}, {cite('gecco2022_zenodo')})",
        "",
        (
            f"> **Protocol**: Transparently downloads the official SRBench Competition 2022 Zenodo archive "
            f"({cite('gecco2022_zenodo')}, `srbench_competition_results.zip`), fits `{alg_name}` on the exact "
            f"official Stage 0 (20 PMLB datasets × 5 seeds) and Stage 1 (170 synthetic datasets across 5 properties; "
            f"Stage 2 is optional since 2022 human expert ratings are unavailable for new methods), scores models "
            f"with official `zenodo/postprocessing/evaluation.py`, merges the resulting JSON files with all 2022 "
            f"competitors, and executes the official Zenodo notebooks (`stage0.ipynb`, `stage1.ipynb`)."
        ),
        "",
    ]

    def _bold_target(name: str) -> str:
        return f"**{name}**" if name == alg_name else name

    def _render_stage1_block(
        title: str,
        note: str,
        csv_path: Path,
        task_csv_path: Path,
        fig_name: str,
    ) -> tuple[str, str]:
        lb = pd.read_csv(csv_path)
        s1_rows = [
            [
                str(int(r["rank"])),
                _bold_target(str(r["algorithm"])),
                fmt_num(r["hmean_score"], 2),
                fmt_num(r["r2_test_rank"], 2),
                fmt_num(r["simplicity_rank"], 2),
                fmt_num(r["property_score_rank"], 2),
                fmt_num(r["median_r2_test"], 4),
                str(int(r["completed_tasks"])) if pd.notna(r["completed_tasks"]) else "-",
            ]
            for _, r in lb.iterrows()
        ]
        t_chk = lb[lb["algorithm"] == alg_name]
        partial_note = ""
        if not t_chk.empty and pd.notna(t_chk.iloc[0]["completed_tasks"]) and int(t_chk.iloc[0]["completed_tasks"]) < 150:
            n_done = int(t_chk.iloc[0]["completed_tasks"])
            partial_note = (
                f"> **Smoke / Partial Run Note**: `{alg_name}` ran on `{n_done}/160` deduplicated Stage 1 tasks; "
                f"rankings against full 160-task 2022 competitors are indicative only until a full run completes."
            )
        lines.extend(
            [
                f"### {title}",
                "",
                *([] if not note else [note, ""]),
                *([] if not partial_note else [partial_note, ""]),
                md_table(
                    [
                        "Rank",
                        "Algorithm",
                        "Overall Harmonic Mean",
                        "$R^2$ Rank",
                        "Simplicity Rank",
                        "Property Rank",
                        "Median $R^2$",
                        "Tasks",
                    ],
                    s1_rows,
                    ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
                ),
                "",
            ]
        )
        fig_p = fig_dir / fig_name
        if fig_p.exists():
            lines.extend([f"![{title}](figs/{fig_p.name})", ""])
        if task_csv_path.exists():
            bt = pd.read_csv(task_csv_path)
            piv = bt.pivot(index="algorithm", columns="task", values="hmean_score")
            task_cols = [c for c in ("exact_formula", "extrapolation", "featureselection", "localopt", "noise") if c in piv.columns]
            ordered_algs = [a for a in lb["algorithm"].tolist() if a in piv.index]
            bt_rows = [
                [_bold_target(str(a)), *[fmt_num(piv.loc[a, c], 2) for c in task_cols]]
                for a in ordered_algs
            ]
            lines.extend(
                [
                    f"#### Per-Property Harmonic Mean ({title})",
                    "",
                    md_table(["Algorithm", *task_cols], bt_rows, ["---", *["---:"] * len(task_cols)]),
                    "",
                ]
            )

        other = lb[lb["algorithm"] != alg_name]
        ref_str = (
            f"{other.iloc[0]['algorithm']} (hmean {fmt_num(other.iloc[0]['hmean_score'], 2)})"
            if not other.empty
            else "QLattice (hmean 6.28)"
        )
        sum_str = ""
        if not t_chk.empty:
            tr = t_chk.iloc[0]
            sum_str = f"Stage 1 #{int(tr['rank'])}/{len(lb)} (hmean={fmt_num(tr['hmean_score'], 2)}, Med R²={fmt_num(tr['median_r2_test'], 4)})"
        return sum_str, ref_str

    # 1. Stage 1 Synthetic Track: show bug-fixed featureselection leaderboard + official unmodified leaderboard
    best_ref = "QLattice (hmean 6.28)"
    eval_summary = ""
    if lb1_fix_path.exists():
        bugfix_note = (
            "> **Verified `featureselection` Evaluator Bugfix (All Competitors Re-Scored Fairly)**: "
            "In Zenodo 6842176, all `*_featureselection_*` CSVs were generated from "
            "`y = 0.11*x1^3 + 0.91*x2*x3 + 0.68*x4*x5 + 0.26*x6^2*x7 + 0.13*x8*x9*x10 + noise` "
            "(true relevant features = contiguous `x1..x10`, test $R^2 = 0.973$; true noise features = `x11..x20`). "
            "Original `evaluation.py` erroneously marked odd-indexed `x2, x4, x6, x8, x10, ...` as irrelevant "
            "(capping any exact model at `feature_absence_score = 0.50`). Here **every** competitor's Zenodo JSON "
            "(`symbolic_model`) is uniformly re-scored against the verified noise features `x11..x20` and ranked by "
            "the unmodified `stage1.ipynb` notebook (`stage1_bugfixed_executed.ipynb`)."
        )
        eval_summary, best_ref = _render_stage1_block(
            "Stage 1 — Synthetic Track Leaderboard (Bug-Fixed `featureselection`: `x11..x20` noise)",
            bugfix_note,
            lb1_fix_path,
            lb1_fix_task_path,
            "gecco2022_stage1_bugfixed_cell19_fig1.png",
        )

    if lb1_path.exists():
        orig_summary, orig_ref = _render_stage1_block(
            "Stage 1 — Official Unmodified `stage1.ipynb` Leaderboard (Original 2022 Scoring)",
            "> *1:1 historical reproduction of the unmodified Zenodo 6842176 `stage1.ipynb` scoring (including the original `featureselection` index mismatch).*",
            lb1_path,
            lb1_task_path,
            "gecco2022_stage1_cell19_fig1.png",
        )
        if not eval_summary:
            eval_summary, best_ref = orig_summary, orig_ref
        elif orig_summary:
            # Show both bug-fixed and unmodified official hmean in executive summary
            lb_orig = pd.read_csv(lb1_path)
            t_orig = lb_orig[lb_orig["algorithm"] == alg_name]
            if not t_orig.empty:
                eval_summary += f" [orig: {fmt_num(t_orig.iloc[0]['hmean_score'], 2)}]"

    # 2. Stage 0 Qualification Track (from stage0.ipynb)
    if lb0_path.exists():
        lb0 = pd.read_csv(lb0_path)
        s0_rows = [
            [
                str(int(r["rank"])),
                _bold_target(str(r["algorithm"])),
                fmt_num(r["mean_r2_rank_diff"], 2),
                fmt_num(r["median_r2_diff_pct"], 1),
                fmt_num(r["median_r2_test"], 4),
                "PASS" if bool(r["beats_linear_regression"]) else "FAIL",
                str(int(r["completed_runs"])) if pd.notna(r["completed_runs"]) else "-",
            ]
            for _, r in lb0.iterrows()
        ]
        t_s0_check = lb0[lb0["algorithm"] == alg_name]
        s0_partial_note = ""
        if not t_s0_check.empty and pd.notna(t_s0_check.iloc[0]["completed_runs"]) and int(t_s0_check.iloc[0]["completed_runs"]) < 100:
            n_done = int(t_s0_check.iloc[0]["completed_runs"])
            s0_partial_note = (
                f"> **Smoke / Partial Run Note**: `{alg_name}` ran `{n_done}/100` Stage 0 runs; official `stage0.ipynb` "
                f"assigns worst rank to every missing `(dataset, seed)` pair, so `Mean R² Rank Diff` is penalized "
                f"until all 100 runs complete (check `Med R² Diff (%)` and `Med Test R²` on the executed subset)."
            )
        lines.extend(
            [
                "### Stage 0 — Qualification Track vs LinearRegression (`stage0.ipynb`)",
                "",
                "> *Note*: Legacy 2022 `HROCH` entries in Zenodo `results_stage0/` are excluded (officially withdrawn from GECCO 2022 due to an organizer evaluation bug; absent from Stage 1/2).",
                "",
                *([] if not s0_partial_note else [s0_partial_note, ""]),
                md_table(
                    [
                        "Rank",
                        "Algorithm",
                        "Mean $R^2$ Rank Diff (lower better)",
                        "Med $R^2$ Diff (%)",
                        "Med Test $R^2$",
                        "Beats LinReg",
                        "Runs",
                    ],
                    s0_rows,
                    ["---:", "---", "---:", "---:", "---:", "---", "---:"],
                ),
                "",
            ]
        )
        stage0_fig = fig_dir / "gecco2022_stage0_cell23_fig1.png"
        if stage0_fig.exists():
            lines.extend([f"![GECCO 2022 Stage 0 Qualification Plot](figs/{stage0_fig.name})", ""])

    # 3. Stage 2 Real-World NY COVID-19 Track (optional — rendered only if Stage 2 ran)
    if obj2_path.exists():
        obj2 = pd.read_csv(obj2_path)
        agg2 = (
            obj2.groupby("algorithm", as_index=False)
            .agg(
                mean_obj_hmean=("obj_hmean_2metric", "mean"),
                med_r2=("r2_test", "median"),
                mean_simplicity=("simplicity", "mean"),
                tasks=("task", "nunique"),
            )
            .sort_values("mean_obj_hmean", ascending=False)
        )
        piv_r2 = obj2.pivot(index="algorithm", columns="task", values="r2_test")
        s2_rows = []
        for idx_r, (_, r) in enumerate(agg2.iterrows(), start=1):
            a = str(r["algorithm"])
            s2_rows.append(
                [
                    str(idx_r),
                    _bold_target(a),
                    fmt_num(r["mean_obj_hmean"], 2),
                    fmt_num(piv_r2.loc[a, "cases"], 3) if a in piv_r2.index and "cases" in piv_r2.columns else "-",
                    fmt_num(piv_r2.loc[a, "hosp"], 3) if a in piv_r2.index and "hosp" in piv_r2.columns else "-",
                    fmt_num(piv_r2.loc[a, "deaths"], 3) if a in piv_r2.index and "deaths" in piv_r2.columns else "-",
                    fmt_num(r["mean_simplicity"], 3),
                ]
            )
        lines.extend(
            [
                "### Stage 2 — Real-World NY COVID-19 14-Day Forecast (`stage2_final_ratings.ipynb`)",
                "",
                (
                    "> **Transparency Note**: In GECCO 2022 Stage 2, Dr. Maimuna Majumder assigned subjective "
                    "human expert trust scores only to the 9 original 2022 competitors (`uDSR` 5.75, `QLattice` 5.21, ...). "
                    "We never fabricate human expert scores for newly evaluated methods; the table below reports the "
                    "exact objective `r2_test` and normalized `simplicity` computed by `stage2_final_ratings.ipynb`."
                ),
                "",
                md_table(
                    ["Rank", "Algorithm", "Obj. 2-Metric HMean", "Cases $R^2$", "Hosp $R^2$", "Deaths $R^2$", "Mean Simplicity"],
                    s2_rows,
                    ["---:", "---", "---:", "---:", "---:", "---:", "---:"],
                ),
                "",
            ]
        )
        if exp2_path.exists():
            exp2 = pd.read_csv(exp2_path)
            e_rows = [
                [
                    str(int(r["rank"])),
                    str(r["algorithm"]),
                    fmt_num(r["trust_score"], 2),
                    fmt_num(r["r2_test_rank"], 2),
                    fmt_num(r["simplicity_rank"], 2),
                    fmt_num(r["expert_score_rank"], 2),
                ]
                for _, r in exp2.iterrows()
            ]
            lines.extend(
                [
                    "<details><summary>Original 2022 Stage 2 Human-Judged Trust Reference (9 competitors)</summary>",
                    "",
                    md_table(
                        ["Rank", "Algorithm", "Trust Score", "$R^2$ Rank", "Simplicity Rank", "Expert Rank"],
                        e_rows,
                        ["---:", "---", "---:", "---:", "---:", "---:"],
                    ),
                    "",
                    "</details>",
                    "",
                ]
            )

    # 4. Always include direct target per-stage summary table & fallback plot from flat CSV
    stage_grp = (
        df.groupby(["track", "algorithm"], as_index=False)
        .agg(
            tasks=("dataset", "nunique"),
            runs=("dataset", "count"),
            med_r2=("r2", "median"),
            mean_r2_zero=("r2_zero", "mean"),
            med_ast=("ast_length", "median"),
            mean_s=("fit_time_s", "mean"),
        )
        .sort_values("track")
    )
    raw_rows = [
        [
            str(r["track"]),
            _bold_target(str(r["algorithm"])),
            str(int(r["tasks"])),
            str(int(r["runs"])),
            fmt_num(r["med_r2"], 4),
            fmt_num(r["mean_r2_zero"], 4),
            fmt_num(r["med_ast"], 1),
            fmt_num(r["mean_s"], 2),
        ]
        for _, r in stage_grp.iterrows()
    ]
    lines.extend(
        [
            "### Target Estimator Raw Per-Stage Summary",
            "",
            md_table(
                ["Stage", "Algorithm", "Datasets", "Runs", "Median Test $R^2$", "Mean Test $R^2_{\\ge 0}$", "Med AST", "Mean Time (s)"],
                raw_rows,
                ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
            "",
        ]
    )

    if not lb1_path.exists() and not lb1_fix_path.exists():
        ds = df.groupby(["track", "algorithm", "dataset"], as_index=False).mean(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.75 * ds["track"].nunique())))
        sns.boxplot(data=ds, y="track", x="r2_zero", hue="track", legend=False, palette="flare_r", ax=ax)
        ax.set_title(f"GECCO 2022 SRBench Competition — {alg_name} Test R² (>=0)")
        ax.set_xlabel("Test R² (clipped at 0)")
        ax.set_ylabel("")
        _save_fig(fig, fig_dir / "gecco_r2.png")
        lines.extend(["![GECCO Test R2](figs/gecco_r2.png)", ""])

    if not eval_summary:
        eval_summary = f"Med R²={fmt_num(df['r2'].median(), 4)}, Mean R²+={fmt_num(df['r2_zero'].mean(), 4)}"

    exec_row = [
        "GECCO 2022 Comp.",
        f"{int(df['dataset'].nunique())} ds / {len(df)} runs",
        eval_summary,
        best_ref,
        fmt_num(df["ast_length"].median(), 1),
    ]
    return "\n".join(lines), exec_row


def section_llmsrbench(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    alg_name = str(df["algorithm"].iloc[0])

    def _pct(col: str, sub: pd.DataFrame) -> float:
        if col not in sub.columns:
            return float("nan")
        s = pd.to_numeric(sub[col], errors="coerce").dropna()
        return 100.0 * float(s.mean()) if len(s) else float("nan")

    def _med(col: str, sub: pd.DataFrame) -> float:
        if col not in sub.columns:
            return float("nan")
        s = pd.to_numeric(sub[col], errors="coerce").dropna()
        return float(s.median()) if len(s) else float("nan")

    def _fmt_sci(val: float) -> str:
        if not np.isfinite(val):
            return "-"
        return f"{val:.2e}"

    def _fmt_pct(val: float, bold: bool = False) -> str:
        if not np.isfinite(val):
            return "-"
        txt = f"{val:.2f}%"
        return f"**{txt}**" if bold else txt

    split_order = [
        "lsr_transform",
        "lsr_synth_chem_react",
        "lsr_synth_bio_pop_growth",
        "lsr_synth_phys_osc",
        "lsr_synth_matsci",
    ]
    present_splits = [s for s in split_order if s in set(df["split"])] + sorted(
        s for s in df["split"].unique().tolist() if s not in split_order
    )

    def _summary_row(label: str, sub: pd.DataFrame, is_agg: bool = False) -> list[str]:
        b = is_agg
        sa = _pct("sym_acc", sub)
        ex = _pct("sym_exact", sub)
        a01 = _pct("id_acc_01", sub)
        a001 = _pct("id_acc_001", sub)
        a0001 = _pct("id_acc_0001", sub)
        ood01 = _pct("ood_acc_01", sub)
        med_id_nmse = _med("id_nmse", sub)
        med_ood_nmse = _med("ood_nmse", sub)
        med_id_r2 = _med("id_r2", sub)
        med_ood_r2 = _med("ood_r2", sub)
        med_ast = _med("ast_length", sub)
        lbl = f"**{label}**" if is_agg else f"`{label}`"
        return [
            lbl,
            str(int(sub["dataset"].nunique())),
            _fmt_pct(sa, bold=True),
            _fmt_pct(ex, bold=b),
            _fmt_pct(a01, bold=True),
            _fmt_pct(a001, bold=b),
            _fmt_pct(a0001, bold=b),
            _fmt_sci(med_id_nmse),
            _fmt_pct(ood01, bold=b),
            _fmt_sci(med_ood_nmse),
            fmt_num(med_id_r2, 4),
            fmt_num(med_ood_r2, 4),
            fmt_num(med_ast, 1),
        ]

    rows: list[list[str]] = []
    plot_rows: list[dict] = []
    for sp_name in present_splits:
        sub = df[df["split"] == sp_name]
        rows.append(_summary_row(sp_name, sub, is_agg=False))
        for metric_lbl, col in (
            ("Symbolic Acc (SA)", "sym_acc"),
            ("ID Acc_0.1", "id_acc_01"),
            ("ID Acc_0.01", "id_acc_001"),
            ("OOD Acc_0.1", "ood_acc_01"),
        ):
            val = _pct(col, sub)
            if np.isfinite(val):
                plot_rows.append({"Split": sp_name, "Metric": metric_lbl, "Rate (%)": val})

    synth_sub = df[df["split"].astype(str).str.startswith("lsr_synth_")]
    if not synth_sub.empty:
        rows.append(_summary_row("LSR-Synth (4 domains)", synth_sub, is_agg=True))
    rows.append(_summary_row("Overall (All splits)", df, is_agg=True))

    if plot_rows:
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        sns.barplot(data=pd.DataFrame(plot_rows), x="Split", y="Rate (%)", hue="Metric", ax=ax)
        ax.set_ylim(0, 105)
        ax.set_title(f"LLM-SRBench ({alg_name}) — Symbolic Accuracy & Numerical Precision (Acc_tau)")
        ax.tick_params(axis="x", rotation=16)
        _save_fig(fig, fig_dir / "llmsrbench_accuracy.png")

    is_synth = bool(df["dataset"].astype(str).str.startswith("synth_").any())
    synth_warn = (
        [
            "",
            "> **WARNING**: Offline synthetic fallback datasets detected (`synth_*`). These results are NOT from the official 239 `nnheui/llm-srbench` problems.",
        ]
        if is_synth
        else []
    )

    tot_sa = _pct("sym_acc", df)
    tot_id01 = _pct("id_acc_01", df)
    tot_id001 = _pct("id_acc_001", df)
    tot_ood01 = _pct("ood_acc_01", synth_sub if not synth_sub.empty else df)
    exec_row = [
        "LLM-SRBench (ICML'25)",
        str(int(df["dataset"].nunique())),
        f"SA={fmt_num(tot_sa, 1)}%, ID Acc0.1={fmt_num(tot_id01, 1)}%, Acc0.01={fmt_num(tot_id001, 1)}%, OOD Acc0.1={fmt_num(tot_ood01, 1)}%",
        "LLM-SR / LaSR / SR-Scientist / KeplerAgent / PySR",
        fmt_num(df["ast_length"].median(), 1),
    ]
    alg_label = _alg_heading_label(df)
    lines = [
        f"## LLM-SRBench Scientific Equation Discovery — {cite('llmsrbench2025')} ({alg_label})",
        "",
        f"> **Protocol**: 239 anti-memorization scientific discovery problems (`lsr_transform` [111] + 4 `lsr_synth` domains [128]: chemistry, biology, physics oscillators, material science; {cite('llmsrbench2025')}). Official pointwise accuracy $\\mathrm{{Acc}}_{{\\tau}} = \\mathbb{{1}}(\\max_i |(\\hat{{y}}_i - y_i)/y_i| \\le \\tau)$ is evaluated on both **In-Domain (ID)** and **Out-of-Distribution (OOD)** splits for $\\tau \\in \\{{0.1, 0.01, 0.001\\}}$ alongside **Symbolic Accuracy (SA)** via SymPy equivalence & structural skeleton verification (`Exact` = strict SymPy difference/ratio equivalence). Note: the evaluated regressor operates purely on numerical `(X, y)` arrays on 1 CPU thread without variable-name text prompts or LLM API calls. In official `nnheui/llm-srbench` `lsr_synth_matsci`, $T$ and $\\epsilon$ are exactly collinear ($T = 273 + 500\\epsilon$ across train/ID/OOD), so $(T - T_0)$ is unidentifiable from numerical data alone; `SymPy-SA (proxy)` intentionally does **not** perform manifold substitution so it remains strictly comparable to the official GPT-4o judge and published non-LLM baselines.",
        *synth_warn,
        "",
        f"### Measured Results — {alg_label} (This Run)",
        "",
        md_table(
            [
                "Split",
                "Problems",
                "SymPy-SA (proxy %)",
                "SymPy Exact (%)",
                "ID $\\text{Acc}_{0.1}$",
                "ID $\\text{Acc}_{0.01}$",
                "ID $\\text{Acc}_{0.001}$",
                "Med ID NMSE",
                "OOD $\\text{Acc}_{0.1}$",
                "Med OOD NMSE",
                "Med ID $R^2$",
                "Med OOD $R^2$",
                "Med AST",
            ],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "![LLM-SRBench Accuracy](figs/llmsrbench_accuracy.png)",
        "",
        f"### Published Literature Reference — Original LLM-SRBench Paper (Table 1, {cite('llmsrbench2025')})",
        "",
        "> Values shown as **SA (%) / $\\text{Acc}_{0.1}$ (%)** per domain directly from Table 1 of Shojaee et al. (ICML 2025 Oral).",
        "",
        md_table(
            ["Published Method", "LSR-Transform", "Chemistry", "Biology", "Physics", "Material Science", "Reference"],
            LLMSR_PUBLISHED_TABLE,
            ["---", "---:", "---:", "---:", "---:", "---:", "---"],
        ),
        "",
        f"### Post-Paper Literature Reference (2025–2026) — `LSR-Synth` ({cite('functionevolve2026')}, {cite('srharness2026')}, {cite('risr2026')}, {cite('srscientist2025')}, {cite('asr2026')})",
        "",
        "> Covers both **2026 SOTA structure-guided & agentic LLM methods** (`FunctionEvolve`, `SRHarness`, `RISR`, `SR-Scientist`, `A-SR`) and **non-LLM baselines** (`FunctionEvolve No-LLM`, `PySR`, `uDSR`, `NeSymReS`, `E2E`, `DSR`, `GPLearn`) across the `LSR-Synth` domains.",
        "",
        md_table(
            ["Published Method", "SA@1 (SA@50)", "$\\text{Acc}_{0.1}$", "$\\text{Acc}_{0.01}$", "Med NMSE", "Reference"],
            LLMSR_POSTPAPER_SYNTH_TABLE,
            ["---", "---:", "---:", "---:", "---:", "---"],
        ),
        "",
        f"### Post-Paper Literature Reference (2025–2026) — `LSR-Transform` & Full 239 ({cite('srharness2026')}, {cite('hybridsr2026')}, {cite('ptbsearch2026')}, {cite('kepleragent2026')}, {cite('drsr2025')})",
        "",
        md_table(
            ["Published Method", "SA / Recovery", "$\\text{Acc}_{0.1}$ / OOD", "NMSE / Runtime / Notes", "Reference"],
            LLMSR_POSTPAPER_TRANSFORM_TABLE,
            ["---", "---:", "---:", "---", "---"],
        ),
        "",
    ]
    return "\n".join(lines), exec_row


def section_pisr(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    alg_name = ", ".join(sorted(df["algorithm"].dropna().astype(str).unique())) if "algorithm" in df.columns and len(df) else "Evaluated Model"
    alg_label = _alg_heading_label(df)
    subsets = [
        ("All PISR-1330", df),
        ("Physical-source (978)", df[df["collection"] == "physical_978"]),
        ("Core Physics (797)", df[df["subset"] == "physics797"]),
        ("Cross-Domain (352)", df[df["collection"] == "cross_domain_352"]),
    ]
    rows: list[list[str]] = []
    plot_rows: list[dict] = []
    for label, sub in subsets:
        if sub.empty:
            continue
        n_runs = len(sub)
        n_probs = int(sub["law_id"].nunique())
        num_pct = 100.0 * float(sub["numerical_recovery"].mean())
        ex_num_col = sub["exact_numeric"] if "exact_numeric" in sub.columns else (pd.to_numeric(sub["nmse_score"], errors="coerce") < 1e-10).astype(int)
        ex_num_pct = 100.0 * float(ex_num_col.mean())
        sym_col = sub["symbolic_exact"] if "symbolic_exact" in sub.columns else sub["structural_recovery"]
        sym_pct = 100.0 * float(sym_col.mean())
        jnt_pct = 100.0 * float(sub["joint_recovery"].mean())
        rows.append(
            [
                label,
                f"{n_probs} ({n_runs})",
                f"**{num_pct:.1f}%** ({int(sub['numerical_recovery'].sum())})",
                f"**{sym_pct:.1f}%** ({int(sym_col.sum())})",
                f"**{jnt_pct:.1f}%** ({int(sub['joint_recovery'].sum())})",
                f"{ex_num_pct:.1f}% ({int(ex_num_col.sum())})",
                fmt_num(sub["r2_zero"].median(), 4),
                fmt_num(sub["ast_length"].median(), 1),
                fmt_num(sub["fit_time_s"].mean(), 2),
            ]
        )
        plot_rows.append({"Subset": label, "Metric": "Numerical (R²>0.99)", "Rate (%)": num_pct})
        plot_rows.append({"Subset": label, "Metric": "Structural (SymPy Exact)", "Rate (%)": sym_pct})
        plot_rows.append({"Subset": label, "Metric": "Exact Numeric (NMSE<1e-10)", "Rate (%)": ex_num_pct})

    if plot_rows:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        sns.barplot(data=pd.DataFrame(plot_rows), x="Subset", y="Rate (%)", hue="Metric", ax=ax)
        ax.set_title(f"PISR-1330 Recovery Rates ({alg_name})")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=12)
        _save_fig(fig, fig_dir / "pisr_recovery.png")

    num_all = 100.0 * float(df["numerical_recovery"].mean())
    sym_all = 100.0 * float((df["symbolic_exact"] if "symbolic_exact" in df.columns else df["structural_recovery"]).mean())
    jnt_all = 100.0 * float(df["joint_recovery"].mean())
    p797 = df[df["subset"] == "physics797"]
    p797_txt = f", Core797 Num={100.0 * float(p797['numerical_recovery'].mean()):.1f}%" if len(p797) else ""
    exec_row = [
        "PISR-1330 (Physics & Cross-Domain)",
        f"{int(df['law_id'].nunique())} ({len(df)} runs)",
        f"Num={num_all:.1f}%, Struct={sym_all:.1f}%, Joint={jnt_all:.1f}%{p797_txt}",
        "PISR: 55.7% Num / 49.1% Struct / 47.2% Joint; PySR(797): 75.7% / 64.2% / 63.8%",
        fmt_num(df["ast_length"].median(), 1),
    ]
    lines = [
        f"## PISR-1330 — Physics-Informed & Cross-Domain Symbolic Regression ({alg_label})",
        "",
        f"> **Protocol**: Official `pisr-1330` fixed blind splits (`fit`=128, `rank`=32, held-out `score`=160) from pinned `upstream/pisr` across 1,330 tasks (978 physical-source incl. 797 core physics + 352 cross-domain) with official inference seeds `[11, 23, 37]` ({cite('pisr2026')}). **Numerical** ($R^2 > 0.99$) is 1-to-1 comparable with the PISR paper; **Structural (SymPy Exact proxy)** is an independent pure-SymPy symbolic identity check $F(y,x)=0$ (decoupled from numeric `nmse` thresholds and stricter than the PISR paper's manual/approximation assessments); **Joint** = both Numerical and Structural pass. **Exact Numeric** ($\\text{{NMSE}} < 10^{{-10}}$) is an extra diagnostic column.",
        "",
        "![PISR-1330 Recovery](figs/pisr_recovery.png)",
        "",
        f"### Measured Results — {alg_label} (This Run)",
        "",
        md_table(
            ["Collection", "Problems (Runs)", "Numerical (R²>0.99)", "Structural (SymPy Exact)", "Joint (Num & Struct)", "Exact Numeric (NMSE<1e-10)", "Med R²", "Med AST", "Mean Time (s)"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "### Published Literature Reference on PISR-1330 (Official Repository Table)",
        "",
        "> **Numerical ($R^2 > 0.99$)** is directly 1-to-1 comparable with the table above; **Structural** and **Joint** in the published paper include manual/approximation assessments whereas the Measured Results table above uses strict pure-SymPy identity (`SymPy Exact proxy`).",
        "",
        md_table(
            ["Collection", "Published Method", "Numerical (R²>0.99)", "Structural (SymPy Exact)", "Joint (Num & Struct)", "Method Family", "Reference"],
            PISR_PUBLISHED_TABLE,
            ["---", "---", "---:", "---:", "---:", "---", "---"],
        ),
        "",
    ]
    return "\n".join(lines), exec_row


def section_odebench(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    agg = (
        df.groupby(["noise", "algorithm"], as_index=False)
        .agg(
            trajectories=("ode_id", "count"),
            odes=("ode_id", "nunique"),
            r2_gt_09=("r2_gt_09", "mean"),
            r2_gt_099=("r2_gt_099", "mean"),
            med_r2=("r2_zero", "median"),
            int_ok=("integration_ok", "mean"),
            ast=("ast_length", "median"),
            time_s=("fit_time_s", "mean"),
        )
        .sort_values(["noise", "r2_gt_09"], ascending=[True, False])
    )
    rows = [
        [
            f"{float(r['noise']):.2f}",
            _bold_if_hroch(str(r["algorithm"])),
            f"{int(r['odes'])} ({int(r['trajectories'])})",
            f"{100.0 * float(r['r2_gt_09']):.1f}%",
            f"{100.0 * float(r['r2_gt_099']):.1f}%",
            fmt_num(r["med_r2"], 4),
            f"{100.0 * float(r['int_ok']):.1f}%",
            fmt_num(r["ast"], 1),
            fmt_num(r["time_s"], 2),
        ]
        for _, r in agg.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    plot_df = agg.copy()
    plot_df["R²>0.9 (%)"] = 100.0 * plot_df["r2_gt_09"]
    plot_df["Noise"] = plot_df["noise"].map(lambda x: f"σ={x:.2f}")
    sns.barplot(data=plot_df, x="Noise", y="R²>0.9 (%)", hue="algorithm", ax=ax)
    ax.set_title("ODEBench (63 ODEs) — Trajectory Reconstruction Accuracy (R² > 0.9)")
    ax.set_ylim(0, 105)
    _save_fig(fig, fig_dir / "odebench_accuracy.png")

    t_mask = _target_mask(agg["algorithm"])
    h_df = agg[t_mask]
    c_row = h_df[h_df["noise"] == 0.0]
    n_row = h_df[h_df["noise"] > 0.0]
    c_txt = f"σ=0: {100.0 * float(c_row['r2_gt_09'].iloc[0]):.1f}%" if len(c_row) else "-"
    n_txt = f", σ=0.05: {100.0 * float(n_row['r2_gt_09'].iloc[0]):.1f}%" if len(n_row) else ""
    b_clean = agg[(~t_mask) & (agg["noise"] == 0.0)]
    b_txt = f"SINDy σ=0: {100.0 * float(b_clean['r2_gt_09'].iloc[0]):.1f}% | ODEFormer ~65%" if len(b_clean) else "ODEFormer ~65%"
    exec_row = [
        "ODEBench (63 Dynamical Systems)",
        f"{int(df['ode_id'].nunique())} ODEs",
        f"R²>0.9: {c_txt}{n_txt}",
        b_txt,
        fmt_num(h_df["ast"].median() if len(h_df) else float("nan"), 1),
    ]
    lines = [
        "## ODEBench — Symbolic Identification of Dynamical Systems (63 ODEs)",
        "",
        f"> **Protocol**: Official 63 ODEs (1D–4D, 2 initial conditions each) from `sdascoli/odeformer` ({cite('odebench2024')}) under clean ($\\sigma=0$) and 5% multiplicative noise ($\\sigma=0.05$). Discovered $\\dot{{x}}_k = f_k(x)$ systems are numerically re-integrated with LSODA over the full time horizon; headline metric is trajectory $R^2 > 0.9$.",
        "",
        "![ODEBench Trajectory Accuracy](figs/odebench_accuracy.png)",
        "",
        "### Measured Results (This Run)",
        "",
        md_table(
            ["Noise σ", "Algorithm", "ODEs (Traj)", "Acc (R²>0.9)", "Acc (R²>0.99)", "Med R²", "LSODA OK", "Med AST", "Mean Time (s)"],
            rows,
            ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "### Published Literature Reference on ODEBench",
        "",
        md_table(
            ["Published Method", "Clean (σ=0.0)", "Noisy (σ=0.05)", "Notes / Compute Budget", "Reference"],
            ODEBENCH_PUBLISHED_TABLE,
            ["---", "---:", "---:", "---", "---"],
        ),
        "",
    ]
    return "\n".join(lines), exec_row


def section_srbench2025(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    out_dir = fig_dir.parent
    alg_name = str(df["algorithm"].iloc[0])

    bb_lb_path = out_dir / "srbench2025_blackbox_perfprof_leaderboard.csv"
    bb_auc_path = out_dir / "srbench2025_blackbox_auc_by_dataset.csv"
    fp_lb_path = out_dir / "srbench2025_firstprinciples_leaderboard.csv"
    fp_opt_path = out_dir / "srbench2025_firstprinciples_pareto_optimal.csv"
    fried_path = out_dir / "srbench2025_blackbox_friedman_ranks.csv"
    wilc_path = out_dir / "srbench2025_blackbox_wilcoxon_summary.csv"

    def _bold_target(name: str) -> str:
        return f"**{name}**" if name == alg_name else name

    lines = [
        f"## SRBench 2.0 (2025) — Official Black-Box & First-Principles Evaluation ({cite('srbench2025')})",
        "",
        (
            f"> **Protocol**: Executes official `upstream/srbench2025/experiment/evaluate_model.py` directly "
            f"from pinned `cavalab/srbench@srbench_2025` on the exact 24 PMLB datasets (12 Black-Box + 12 "
            f"First-Principles) × official `SEEDS[:30]` (`75/25` split, `max_train_samples=40000`, "
            f"`scale_x=True`, `scale_y=True`, official SymPy `model_size` and `simplicity`). Target JSONs are "
            f"collated with the official 25-method Git LFS `results.feather` files and evaluated directly by the "
            f"official notebooks (`perfprof_plots.ipynb`, `firstprinciples_results.ipynb`, `blackbox_results.ipynb`, "
            f"`statistical_comparisons.ipynb`)."
        ),
        "",
    ]

    bb_summary = ""
    fp_summary = ""
    best_ref = "-"
    target_med_size = float("nan")

    # 1. Official Black-Box Performance Profile AUC + Friedman Leaderboard (all 25+1 methods)
    if bb_lb_path.exists():
        bb_lb = pd.read_csv(bb_lb_path)
        fried_map: dict[str, tuple[int, float]] = {}
        if fried_path.exists():
            fdf = pd.read_csv(fried_path)
            for _, fr in fdf.iterrows():
                fried_map[str(fr["algorithm"])] = (int(fr["rank"]), float(fr["friedman_avg_rank_r2"]))

        t_bb = bb_lb[bb_lb["algorithm"] == alg_name]
        partial_bb = ""
        if not t_bb.empty and int(t_bb.iloc[0]["completed_runs"]) < 360:
            n_done = int(t_bb.iloc[0]["completed_runs"])
            n_ds = int(t_bb.iloc[0]["completed_datasets"])
            partial_bb = (
                f"> **Smoke / Partial Run Note**: `{alg_name}` ran `{n_done}/360` Black-Box runs (`{n_ds}/12` datasets); "
                f"official Performance Profile `Mean AUC` and Friedman ranks penalize missing `(dataset, seed)` runs "
                f"until a full 360-run sweep completes."
            )

        bb_rows = []
        for _, r in bb_lb.iterrows():
            a = str(r["algorithm"])
            fr_info = fried_map.get(a)
            fr_txt = f"#{fr_info[0]} ({fr_info[1]:.2f})" if fr_info else "-"
            bb_rows.append(
                [
                    str(int(r["rank"])),
                    _bold_target(a),
                    fmt_num(r["mean_auc"], 4),
                    fmt_num(r["median_auc"], 4),
                    fmt_num(r["median_r2_zero"], 4),
                    fmt_num(r["median_model_size"], 1),
                    fmt_num(r["mean_time_s"], 1),
                    fr_txt,
                    str(int(r["completed_runs"])),
                ]
            )

        lines.extend(
            [
                "### Black-Box Track — Official Performance Profile AUC & Friedman Leaderboard (`perfprof_plots.ipynb`)",
                "",
                *([] if not partial_bb else [partial_bb, ""]),
                md_table(
                    [
                        "Rank",
                        "Algorithm",
                        "Mean AUC",
                        "Med AUC",
                        "Med $R^2_0$",
                        "Med Size",
                        "Mean Time (s)",
                        "Friedman $R^2$ Rank",
                        "Runs",
                    ],
                    bb_rows,
                    ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
                ),
                "",
            ]
        )

        # Pairwise Bonferroni-corrected Wilcoxon signed-rank summary
        if wilc_path.exists():
            wdf = pd.read_csv(wilc_path)
            if not wdf.empty:
                w_rows = [
                    [
                        _bold_target(str(r["target_algorithm"])),
                        str(r["metric"]),
                        f"{float(r['bonferroni_alpha']):.2e}",
                        str(int(r["sig_wins"])),
                        str(int(r["ties_ns"])),
                        str(int(r["sig_losses"])),
                        str(int(r["total_competitors"])),
                    ]
                    for _, r in wdf.iterrows()
                ]
                lines.extend(
                    [
                        "#### Pairwise Bonferroni-Corrected Wilcoxon Signed-Rank Summary (`statistical_comparisons.ipynb`)",
                        "",
                        md_table(
                            ["Target", "Metric", "Bonferroni $\\alpha$", "Sig. Wins", "Ties (n.s.)", "Sig. Losses", "Competitors"],
                            w_rows,
                            ["---", "---", "---:", "---:", "---:", "---:", "---:"],
                        ),
                        "",
                    ]
                )

        # Official Black-Box notebook figures
        for fig_name, caption in (
            ("srbench2025_bb_r2_perf_full.png", "SRBench 2.0 Official Black-Box Performance Profiles"),
            ("srbench2025_bb_r2_AUC_tuning_with_sizes.png", "SRBench 2.0 Official Per-Dataset AUC & Model Size Heatmap"),
            ("srbench2025_stats_critical_differences_r2_test.png", "SRBench 2.0 Official Conover-Friedman Critical Difference Diagram (R²)"),
            ("srbench2025_stats_Pairwise_comparison_of_R2_Test_on_black-box_problems.png", "SRBench 2.0 Official Pairwise Wilcoxon Heatmap (R²)"),
        ):
            if (fig_dir / fig_name).exists():
                lines.extend([f"![{caption}](figs/{fig_name})", ""])

        # Per-dataset AUC snapshot (target + top 5 competitors)
        if bb_auc_path.exists():
            piv = pd.read_csv(bb_auc_path)
            top_cols = [c for c in bb_lb["algorithm"].tolist()[:6] if c in piv.columns]
            if alg_name in piv.columns and alg_name not in top_cols:
                top_cols = [alg_name] + top_cols[:5]
            if top_cols:
                auc_rows = [
                    [f"`{r['dataset']}`", *[fmt_num(r[c], 3) for c in top_cols]]
                    for _, r in piv.iterrows()
                ]
                lines.extend(
                    [
                        "#### Per-Dataset Black-Box AUC (Target & Top Competitors)",
                        "",
                        md_table(
                            ["Dataset", *[_bold_target(c) for c in top_cols]],
                            auc_rows,
                            ["---", *["---:"] * len(top_cols)],
                        ),
                        "",
                    ]
                )

        other_bb = bb_lb[bb_lb["algorithm"] != alg_name]
        if not other_bb.empty:
            best_ref = f"BB: {other_bb.iloc[0]['algorithm']} (AUC {fmt_num(other_bb.iloc[0]['mean_auc'], 3)})"
        if not t_bb.empty:
            tr = t_bb.iloc[0]
            bb_summary = f"BB #{int(tr['rank'])}/{len(bb_lb)} (AUC={fmt_num(tr['mean_auc'], 3)}, Med R²={fmt_num(tr['median_r2_zero'], 3)})"
            target_med_size = float(tr["median_model_size"])

    # 2. Official First-Principles Pareto Front & AUC Leaderboard
    if fp_lb_path.exists():
        fp_lb = pd.read_csv(fp_lb_path)
        t_fp = fp_lb[fp_lb["algorithm"] == alg_name]
        partial_fp = ""
        if not t_fp.empty and int(t_fp.iloc[0]["completed_runs"]) < 360:
            n_done = int(t_fp.iloc[0]["completed_runs"])
            n_ds = int(t_fp.iloc[0]["completed_datasets"])
            partial_fp = (
                f"> **Smoke / Partial Run Note**: `{alg_name}` ran `{n_done}/360` First-Principles runs (`{n_ds}/12` datasets); "
                f"Pareto Front 0 count and Mean AUC reflect only executed datasets."
            )

        fp_rows = [
            [
                str(int(r["rank"])),
                _bold_target(str(r["algorithm"])),
                f"{int(r['pareto_front0_count'])}/12",
                f"{int(r['closest_to_gt_count'])}/12",
                fmt_num(r["mean_auc"], 4),
                fmt_num(r["median_r2_zero"], 4),
                fmt_num(r["median_model_size"], 1),
                fmt_num(r["mean_time_s"], 1),
                str(int(r["completed_runs"])),
            ]
            for _, r in fp_lb.iterrows()
        ]
        lines.extend(
            [
                "### First-Principles Track — Official Pareto Front & AUC Leaderboard (`firstprinciples_results.ipynb`)",
                "",
                *([] if not partial_fp else [partial_fp, ""]),
                md_table(
                    [
                        "Rank",
                        "Algorithm",
                        "Pareto Front 0",
                        "Closest to GT",
                        "Mean AUC",
                        "Med $R^2_0$",
                        "Med Size",
                        "Mean Time (s)",
                        "Runs",
                    ],
                    fp_rows,
                    ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
                ),
                "",
            ]
        )

        fp_fig = fig_dir / "srbench2025_fp_pareto_facets_r2_zero_test_model_size.png"
        if fp_fig.exists():
            lines.extend([f"![SRBench 2.0 Official First-Principles Pareto Facets](figs/{fp_fig.name})", ""])

        if fp_opt_path.exists():
            opt_df = pd.read_csv(fp_opt_path).sort_values("dataset")
            if not opt_df.empty:
                opt_rows = [
                    [
                        f"`{str(r['dataset']).replace('first_principles_', '')}`",
                        _bold_target(str(r["algorithm"])),
                        fmt_num(r.get("r2_zero_test"), 4),
                        fmt_num(r.get("model_size"), 1),
                    ]
                    for _, r in opt_df.iterrows()
                ]
                lines.extend(
                    [
                        "#### Official Closest-to-Ground-Truth Pareto Model per First-Principles Dataset",
                        "",
                        md_table(["Dataset", "Closest Pareto Algorithm", "$R^2_0$", "Model Size"], opt_rows, ["---", "---", "---:", "---:"]),
                        "",
                    ]
                )

        other_fp = fp_lb[fp_lb["algorithm"] != alg_name]
        if not other_fp.empty:
            fp_best = f"FP: {other_fp.iloc[0]['algorithm']} (PF0 {int(other_fp.iloc[0]['pareto_front0_count'])}/12)"
            best_ref = f"{best_ref}; {fp_best}" if best_ref != "-" else fp_best
        if not t_fp.empty:
            tr = t_fp.iloc[0]
            fp_summary = f"FP #{int(tr['rank'])}/{len(fp_lb)} (PF0={int(tr['pareto_front0_count'])}/12, AUC={fmt_num(tr['mean_auc'], 3)})"

    # 3. Raw Target Run Summary (always included for direct verification / fallback if notebooks were skipped)
    ds = df.groupby(["track", "algorithm", "dataset"], as_index=False).mean(numeric_only=True)
    size_col = "model_size" if "model_size" in ds.columns else "ast_length"
    agg = (
        ds.groupby(["track", "algorithm"], as_index=False)
        .agg(
            datasets=("dataset", "nunique"),
            med_r2=("r2_zero", "median"),
            mean_r2=("r2_zero", "mean"),
            med_nmse=("nmse", "median"),
            size=(size_col, "median"),
            time_s=("fit_time_s", "mean"),
        )
        .sort_values(["track", "med_r2"], ascending=[True, False])
    )
    raw_rows = [
        [
            str(r["track"]),
            _bold_if_hroch(str(r["algorithm"])),
            str(int(r["datasets"])),
            fmt_num(r["med_r2"], 4),
            fmt_num(r["mean_r2"], 4),
            fmt_num(r["med_nmse"], 4),
            fmt_num(r["size"], 1),
            fmt_num(r["time_s"], 2),
        ]
        for _, r in agg.iterrows()
    ]
    lines.extend(
        [
            f"### Target Raw Summary (`{alg_name}` via Official `evaluate_model.py`)",
            "",
            md_table(
                ["Track", "Algorithm", "Datasets", "Median $R^2_0$", "Mean $R^2_0$", "Median NMSE", "Med SymPy Size", "Mean Time (s)"],
                raw_rows,
                ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
            "",
            "> Executed official SRBench 2.0 notebooks (`notebooks/perfprof_plots_executed.ipynb`, "
            "`notebooks/firstprinciples_results_executed.ipynb`, `notebooks/blackbox_results_executed.ipynb`, "
            "`notebooks/statistical_comparisons_executed.ipynb`) and raw official JSON outputs are archived with this report.",
            "",
        ]
    )

    if not bb_summary and not fp_summary:
        h_rows = agg[_target_mask(agg["algorithm"])]
        bb = h_rows[h_rows["track"] == "blackbox"]
        fp = h_rows[h_rows["track"] == "first_principles"]
        h_txt = (
            f"BB Med R²={fmt_num(bb['med_r2'].iloc[0], 4) if len(bb) else '-'}, "
            f"FP Med R²={fmt_num(fp['med_r2'].iloc[0], 4) if len(fp) else '-'}"
        )
        target_med_size = float(h_rows["size"].median()) if len(h_rows) else float("nan")
        if best_ref == "-":
            best_ref = "Rils-Rols (BB AUC 0.630) / QLattice (FP PF0 8/12)"
    else:
        h_txt = "; ".join(p for p in (bb_summary, fp_summary) if p)

    exec_row = [
        "SRBench 2.0 (2025)",
        f"{int(df['dataset'].nunique())} ds ({int(df['seed'].nunique())} seeds)",
        h_txt,
        best_ref,
        fmt_num(target_med_size, 1),
    ]
    return "\n".join(lines), exec_row


def section_openml_ctr23(df: pd.DataFrame, fig_dir: Path) -> tuple[str, list[str]]:
    ds = df.groupby(["algorithm", "dataset"], as_index=False).mean(numeric_only=True)
    agg = (
        ds.groupby("algorithm", as_index=False)
        .agg(
            datasets=("dataset", "nunique"),
            med_r2=("r2_zero", "median"),
            mean_r2=("r2_zero", "mean"),
            med_nrmse=("nrmse", "median"),
            ast=("ast_length", "median"),
            time_s=("fit_time_s", "mean"),
        )
        .sort_values("med_r2", ascending=False)
    )
    # Surface raw catastrophic fold instability (R^2 < -1) and minimum raw R^2 per algorithm
    raw_r2_col = "r2" if "r2" in df.columns else "r2_zero"
    stab_map: dict[str, tuple[int, float]] = {}
    for alg_k, sub_a in df.groupby("algorithm"):
        r2v = pd.to_numeric(sub_a[raw_r2_col], errors="coerce")
        fin = r2v[np.isfinite(r2v)]
        cat_n = int((fin < -1.0).sum())
        min_v = float(fin.min()) if len(fin) else float("nan")
        stab_map[str(alg_k)] = (cat_n, min_v)

    rows = []
    for _, r in agg.iterrows():
        alg_s = str(r["algorithm"])
        cat_n, min_v = stab_map.get(alg_s, (0, float("nan")))
        min_s = f"{min_v:.3g}" if np.isfinite(min_v) else "-"
        rows.append(
            [
                _bold_if_hroch(alg_s),
                str(int(r["datasets"])),
                fmt_num(r["med_r2"], 4),
                fmt_num(r["mean_r2"], 4),
                min_s,
                str(cat_n),
                fmt_num(r["med_nrmse"], 4),
                fmt_num(r["ast"], 1),
                fmt_num(r["time_s"], 2),
            ]
        )

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(agg))))
    order = agg["algorithm"].tolist()
    sns.boxplot(data=ds, y="algorithm", x="r2_zero", order=order, hue="algorithm", legend=False, palette="crest", ax=ax)
    ax.set_title("OpenML-CTR23 (Study 353, 35 Datasets) — 10-Fold CV Mean Test R²")
    ax.set_xlabel("Test R² (0-floored)")
    ax.set_ylabel("")
    _save_fig(fig, fig_dir / "openml_ctr23_r2.png")

    t_mask = _target_mask(agg["algorithm"])
    h_row = agg[t_mask].iloc[0] if t_mask.any() else agg.iloc[0]
    b_rows = agg[~t_mask]
    best_b = f"{b_rows.iloc[0]['algorithm']} (Med R²={fmt_num(b_rows.iloc[0]['med_r2'], 4)})" if len(b_rows) else "-"
    exec_row = [
        "OpenML-CTR23 (Study 353)",
        f"{int(h_row['datasets'])} ds (10-fold CV)",
        f"Med R²={fmt_num(h_row['med_r2'], 4)}, NRMSE={fmt_num(h_row['med_nrmse'], 4)}",
        best_b,
        fmt_num(h_row["ast"], 1),
    ]
    lines = [
        "## OpenML-CTR23 — Curated Tabular Regression Suite (Study 353)",
        "",
        f"> **Protocol**: All 35 curated tabular regression datasets from OpenML Study 353 ({cite('openml_ctr23')}), evaluated under uniform 10-fold cross-validation (`random_state=42`) with leakage-free in-fold median imputation & ordinal encoding alongside matched in-run Ridge, RandomForest, and HistGB baselines. Note: official OpenML Study 353 uses heterogeneous task-specific resampling (10×10-fold CV / 10-fold CV / holdout); `Min Raw R²` and `Catastrophic (R²<-1)` are reported explicitly so `r2_zero` never masks fold-level extrapolation blowups.",
        "",
        "![OpenML-CTR23 R2](figs/openml_ctr23_r2.png)",
        "",
        "### Measured Results (This Run)",
        "",
        md_table(
            ["Algorithm", "Datasets", "Median $R^2_0$", "Mean $R^2_0$", "Min Raw $R^2$", "Catastrophic ($R^2<-1$)", "Median NRMSE", "Med AST", "Mean Time (s)"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "### Published Literature Reference (OpenML-CTR23)",
        "",
        md_table(
            ["Published Method Family", "Reported Positioning", "Protocol", "Notes", "Reference"],
            OPENML_CTR23_PUBLISHED_TABLE,
            ["---", "---", "---", "---", "---"],
        ),
        "",
    ]
    return "\n".join(lines), exec_row


def render_sample_equations(suites: dict[str, pd.DataFrame]) -> str:
    """Render a compact showcase table of top discovered symbolic equations across evaluated suites."""
    rows: list[list[str]] = []
    metric_specs = (
        ("r2", "R²", 4, 0.90),
        ("r2_score", "R²", 4, 0.90),
        ("id_r2", "ID R²", 4, 0.90),
        ("oos_r2", "OOS R²", 4, 0.90),
        ("auroc", "AUC", 4, 0.70),
        ("c_index", "C-idx", 4, 0.65),
        ("accuracy", "Acc", 4, 0.80),
    )
    pass_cols = ("symbolic_exact", "sym_exact", "sym_acc", "exact_recovery", "exact_solution", "exact_match")
    for suite_name, df in suites.items():
        eq_col = "equation" if "equation" in df.columns else ("best_equation" if "best_equation" in df.columns else None)
        if eq_col is None:
            continue
        sub = df[df[eq_col].fillna("").astype(str).str.len() > 0].copy()
        if "algorithm" in sub.columns:
            t_sub = sub[_target_mask(sub["algorithm"])]
            if not t_sub.empty:
                sub = t_sub
        if sub.empty:
            continue
        # Pick up to 2 compact, genuinely high-performing non-trivial formulas per suite
        # (never showcase failed AST=1 constant fallbacks when real symbolic solutions exist).
        ast_col = "ast_length" if "ast_length" in sub.columns else ("best_ast_length" if "best_ast_length" in sub.columns else None)
        ast_vals = pd.to_numeric(sub[ast_col], errors="coerce").fillna(999.0) if ast_col else pd.Series(5.0, index=sub.index)
        nontrivial = ast_vals >= 3

        # Identify primary numeric accuracy column for ranking.
        m_col_found = None
        m_thresh = 0.0
        for mcol, _lbl, _dig, thresh in metric_specs:
            if mcol in sub.columns:
                m_col_found = mcol
                m_thresh = thresh
                break

        pass_mask = pd.Series(False, index=sub.index)
        for pcol in pass_cols:
            if pcol in sub.columns:
                pass_mask = pass_mask | (pd.to_numeric(sub[pcol], errors="coerce").fillna(0) >= 1)

        if suite_name == "approx" and "max_error" in sub.columns:
            acc_mask = pd.to_numeric(sub["max_error"], errors="coerce") <= 1e-2
        elif m_col_found is not None:
            acc_mask = pd.to_numeric(sub[m_col_found], errors="coerce") >= m_thresh
        else:
            acc_mask = pd.Series(True, index=sub.index)

        # Tiered selection: (1) symbolic pass + nontrivial -> (2) high accuracy + nontrivial -> (3) best accuracy overall.
        if (pass_mask & nontrivial).any():
            cand = sub[pass_mask & nontrivial].copy()
            cand = cand.assign(_ast=ast_vals[cand.index]).sort_values("_ast", ascending=True)
        elif (acc_mask & nontrivial).any():
            cand = sub[acc_mask & nontrivial].copy()
            cand = cand.assign(_ast=ast_vals[cand.index]).sort_values("_ast", ascending=True)
        elif m_col_found is not None:
            cand = sub.assign(_m=pd.to_numeric(sub[m_col_found], errors="coerce").fillna(-1e9)).sort_values("_m", ascending=False)
        else:
            cand = sub.assign(_ast=ast_vals).sort_values("_ast", ascending=True)

        seen_ds: set[str] = set()
        for _, r in cand.iterrows():
            ds_id = next(
                (str(r[k]) for k in ("law_id", "ode_id", "dataset", "function", "problem", "case") if k in r and pd.notna(r[k]) and str(r[k]).strip()),
                suite_name,
            )
            if ds_id in seen_ds:
                continue
            seen_ds.add(ds_id)
            metric_txt = "-"
            for mcol, lbl, dig, _thresh in metric_specs:
                if mcol in r and pd.notna(r[mcol]) and np.isfinite(float(r[mcol])):
                    metric_txt = f"{lbl}={float(r[mcol]):.{dig}f}"
                    break
            if "max_error" in r and suite_name == "approx":
                metric_txt = f"L_inf={float(r['max_error']):.2e}"
            ast_txt = fmt_num(r[ast_col], 0) if ast_col else "-"
            eq_txt = str(r[eq_col]).replace("|", "\\|")[:110]
            rows.append([f"`{suite_name}`", f"`{ds_id}`", metric_txt, ast_txt, f"`{eq_txt}`"])
            if len(seen_ds) >= 2:
                break
    if not rows:
        return ""
    return "\n".join(
        [
            "## Sample Discovered Symbolic Equations",
            "",
            md_table(
                ["Suite", "Problem / Dataset", "Test Metric", "AST", "Discovered Analytical Formula"],
                rows,
                ["---", "---", "---:", "---:", "---"],
            ),
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", type=str, default="hroch2")
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args()

    suites = load_all_suites(args.input_dir)
    if not suites:
        print("ERROR: No benchmark results found in", args.input_dir, file=sys.stderr)
        return 1

    data_dir = args.out_dir / "data"
    fig_dir = args.out_dir / "figs"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for suite_name, df in suites.items():
        df.to_csv(data_dir / f"{suite_name}.csv", index=False)
        try:
            df.reset_index(drop=True).to_feather(data_dir / f"{suite_name}.feather")
        except Exception:
            pass

    builders = [
        ("srbench2025", section_srbench2025),
        ("pisr", section_pisr),
        ("odebench", section_odebench),
        ("srsd", section_srsd),
        ("llmsrbench", section_llmsrbench),
        ("apo", section_apo),
        ("classic_sr", section_classic_sr),
        ("gecco", section_gecco),
        ("openml_ctr23", section_openml_ctr23),
        ("digen", section_digen),
        ("pmlb_clf", section_pmlb_clf),
        ("papers", section_papers),
        ("survival", section_survival),
        ("boolean", section_boolean),
        ("approx", section_approx),
        ("dependence", section_dependence),
    ]

    suite_citations: dict[str, list[str]] = {
        "srbench2025": ["srbench2025", "operon2020", "rilsrols2023", "eggp2025", "pysr2023"],
        "pisr": ["pisr2026", "pysr2023"],
        "odebench": ["odebench2024", "pysr2023"],
        "srsd": ["srsd2024", "pysr2023", "udsr2022", "dsr2021"],
        "llmsrbench": [
            "llmsrbench2025",
            "lasr2024",
            "sga2024",
            "drsr2025",
            "srscientist2025",
            "kepleragent2026",
            "functionevolve2026",
            "ptbsearch2026",
            "asr2026",
            "srharness2026",
            "risr2026",
            "hybridsr2026",
            "pysr2023",
            "udsr2022",
        ],
        "apo": ["apo2025", "srbench2021"],
        "classic_sr": ["dsr2021", "nggp2021", "udsr2022"],
        "gecco": ["gecco2022", "gecco2022_zenodo"],
        "openml_ctr23": ["openml_ctr23"],
        "digen": ["digen2022"],
        "pmlb_clf": ["pmlb2021"],
        "papers": ["cheng2026", "leroux2026", "bartel2019", "christensen2022", "delaney2004", "yeh1998"],
        "survival": ["cox1972"],
        "boolean": ["thrun1991"],
        "approx": [],
        "dependence": ["chatterjee2021"],
    }

    exec_rows: list[list[str]] = []
    sections: list[str] = []
    used_cites: list[str] = []
    for key, fn in builders:
        if key not in suites or suites[key].empty:
            continue
        sec_md, exec_row = fn(suites[key], fig_dir)
        sections.append(sec_md)
        exec_rows.append(exec_row)
        used_cites.extend(suite_citations.get(key, []))

    manifest = collect_provenance(suites, label=args.label)
    write_manifest(manifest, args.out_dir / "manifest.json")
    write_audit_samples(suites, args.out_dir / "audit_samples.md")
    provenance_md = render_provenance_markdown(manifest)

    eq_showcase_md = render_sample_equations(suites)
    bib_md = render_bibliography(used_cites)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report_lines = [
        f"# Multi-Domain Symbolic Regression & ML Benchmark Report — {args.label}",
        "",
        f"*Generated: {now} · Suites evaluated: {', '.join(f'`{k}`' for k in suites.keys())}*",
        "",
        provenance_md,
        "> **Transparency Note**: In-run baselines (`LogReg`, `RidgeCV`, `RandomForest`, `HistGB`, `DecisionTree`, `SINDy_Poly3`, `Spearman`, `MutualInfo`) are executed in the **same workflow run on identical splits and hardware (1 CPU thread per estimator)**. Published literature reference tables below cite peer-reviewed numbers directly from the original and follow-up papers alongside their reported compute budgets.",
        "",
        "## Executive Summary",
        "",
        md_table(
            ["Benchmark Suite", "Scope", "**Evaluated Model Result**", "In-Run / Literature Reference", "Med AST"],
            exec_rows,
            ["---", "---:", "---", "---", "---:"],
        ),
        "",
        *sections,
        eq_showcase_md,
        bib_md,
    ]
    report_md = "\n".join(report_lines) + "\n"

    report_path = args.out_dir / "BENCHMARK_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Wrote Markdown report -> {report_path} ({len(report_md):,} bytes)")

    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        # Strip relative local image links for GitHub Job Summary (which cannot load local artifact files)
        # and keep within GitHub Actions 1 MB Job Summary limit.
        clean_lines = [ln for ln in report_md.splitlines() if not ln.startswith("![")]
        clean_md = "\n".join(clean_lines) + "\n"
        summary_text = clean_md if len(clean_md.encode("utf-8")) < 900_000 else clean_md[:850_000] + "\n\n*(truncated; see BENCHMARK_REPORT.md artifact)*\n"
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
