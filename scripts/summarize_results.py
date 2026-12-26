"""Generate concise Markdown benchmark summary tables for GitHub Actions Job Summary."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.literature_baselines import SRBENCH_MODERN_CONTEXT_TABLE, cite, render_bibliography


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _fmt(val: float, digits: int = 4) -> str:
    if pd.isna(val) or not np.isfinite(val):
        return "-"
    return f"{val:.{digits}f}"


def summarize_blackbox(result_path: Path, baseline_path: Path | None, label: str) -> str:
    df_new = pd.read_feather(result_path)
    new_algs = sorted(df_new["algorithm"].unique().tolist())
    eval_datasets = set(df_new["dataset"].unique().tolist())

    lines = [
        f"## Black-Box SRBench Summary ({label})",
        "",
        f"- **Algorithms**: {', '.join(f'`{a}`' for a in new_algs)}",
        f"- **Datasets evaluated**: {len(eval_datasets)} | **Total trials**: {len(df_new)}",
        "",
    ]

    if baseline_path and baseline_path.exists():
        df_base = pd.read_feather(baseline_path)
        df_base = df_base[df_base["dataset"].isin(eval_datasets)]
        df_all = pd.concat([df_base, df_new], ignore_index=True)
    else:
        df_all = df_new.copy()

    # Per-dataset median across trials (standard SRBench aggregation)
    df_sum = df_all.groupby(["algorithm", "dataset"], as_index=False).median(numeric_only=True)
    df_sum["r2_rank"] = df_sum.groupby("dataset")["r2_test"].transform(
        lambda s: s.round(3).rank(ascending=False)
    )
    df_sum["size_rank"] = df_sum.groupby("dataset")["model_size"].transform(
        lambda s: s.round(3).rank(ascending=True)
    )

    agg = (
        df_sum.groupby("algorithm", as_index=False)
        .agg(
            datasets=("dataset", "nunique"),
            median_r2=("r2_test", "median"),
            mean_r2_zero=("r2_zero_test", "mean"),
            median_r2_rank=("r2_rank", "median"),
            median_size=("model_size", "median"),
            median_time=("training time (s)", "median"),
        )
        .sort_values("median_r2", ascending=False)
    )

    top = agg.head(12)
    extra = agg[agg["algorithm"].isin(new_algs) & ~agg["algorithm"].isin(top["algorithm"])]
    shown = pd.concat([top, extra], ignore_index=True)

    rows = []
    for _, r in shown.iterrows():
        alg = str(r["algorithm"])
        is_new = alg in new_algs
        name = f"**{alg}**" if is_new else alg
        rows.append(
            [
                name,
                str(int(r["datasets"])),
                _fmt(r["median_r2"], 4),
                _fmt(r["mean_r2_zero"], 4),
                _fmt(r["median_r2_rank"], 1),
                _fmt(r["median_size"], 1),
                _fmt(r["median_time"], 2),
            ]
        )

    lines.append(
        _md_table(
            [
                "Algorithm",
                "Datasets",
                "Median $R^2$",
                "Mean $R^2_{\\ge 0}$",
                "Median $R^2$ Rank",
                "Median Size",
                "Median Time (s)",
            ],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    lines.append("")
    lines.extend(_modern_srbench_context_lines())
    return "\n".join(lines)


def _compute_gt_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sym_cols = [
        "symbolic_error_is_zero",
        "symbolic_error_is_constant",
        "symbolic_fraction_is_constant",
    ]
    present = [c for c in sym_cols if c in df.columns]
    if present and "simplified_symbolic_model" in df.columns:
        df["symbolic_solution"] = (
            df[present].fillna(False).astype(bool).any(axis=1)
            & ~df["simplified_symbolic_model"].isna()
            & ~(df["simplified_symbolic_model"] == "0")
            & ~(df["simplified_symbolic_model"] == "nan")
        ).astype(float)
    else:
        df["symbolic_solution"] = 0.0
    df["accuracy_solution"] = (df["r2_test"] > 0.999).astype(float)
    return df


def summarize_groundtruth(result_path: Path, baseline_path: Path | None, label: str) -> str:
    df_new = _compute_gt_metrics(pd.read_feather(result_path))
    new_algs = sorted(df_new["algorithm"].unique().tolist())
    eval_datasets = set(df_new["dataset"].unique().tolist())
    eval_noises = sorted(df_new["target_noise"].unique().tolist())

    lines = [
        f"## Ground-Truth SRBench Summary ({label})",
        "",
        f"- **Algorithms**: {', '.join(f'`{a}`' for a in new_algs)}",
        f"- **Datasets evaluated**: {len(eval_datasets)} | **Noise levels**: {', '.join(str(n) for n in eval_noises)} | **Total trials**: {len(df_new)}",
        "",
        "### Per-Noise Breakdown (New Run)",
        "",
    ]

    per_noise_rows = []
    for (alg, tn), grp in df_new.groupby(["algorithm", "target_noise"]):
        ds_rates = grp.groupby("dataset", as_index=False).agg(
            sym=("symbolic_solution", "mean"),
            acc=("accuracy_solution", "mean"),
            r2=("r2_test", "median"),
            cplx=("simplified_complexity", "median") if "simplified_complexity" in grp.columns else ("model_size", "median"),
            t=("training time (s)", "median"),
        )
        per_noise_rows.append(
            [
                f"**{alg}**",
                f"{tn:g}",
                str(int(ds_rates["dataset"].nunique())),
                _fmt(100.0 * ds_rates["sym"].mean(), 1) + "%",
                _fmt(100.0 * ds_rates["acc"].mean(), 1) + "%",
                _fmt(ds_rates["r2"].median(), 4),
                _fmt(ds_rates["cplx"].median(), 1),
                _fmt(ds_rates["t"].median(), 2),
            ]
        )
    lines.append(
        _md_table(
            [
                "Algorithm",
                "Noise",
                "Datasets",
                "Symbolic Soln",
                "Acc Soln ($R^2>0.999$)",
                "Median $R^2$",
                "Median Complexity",
                "Median Time (s)",
            ],
            per_noise_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )
    lines.append("")

    if baseline_path and baseline_path.exists():
        df_base = _compute_gt_metrics(pd.read_feather(baseline_path))
        df_base = df_base[
            df_base["dataset"].isin(eval_datasets) & df_base["target_noise"].isin(eval_noises)
        ]
        df_all = pd.concat([df_base, df_new], ignore_index=True)

        ds_agg = df_all.groupby(["algorithm", "target_noise", "dataset"], as_index=False).agg(
            sym=("symbolic_solution", "mean"),
            acc=("accuracy_solution", "mean"),
            r2=("r2_test", "median"),
            cplx=("simplified_complexity", "median"),
            t=("training time (s)", "median"),
        )
        alg_agg = (
            ds_agg.groupby("algorithm", as_index=False)
            .agg(
                sym_pct=("sym", lambda s: 100.0 * s.mean()),
                acc_pct=("acc", lambda s: 100.0 * s.mean()),
                median_r2=("r2", "median"),
                median_cplx=("cplx", "median"),
                median_t=("t", "median"),
            )
            .sort_values(["sym_pct", "acc_pct"], ascending=False)
        )

        lines.append("### Comparison on Same Datasets & Noise Levels")
        lines.append("")
        top_gt = alg_agg.head(12)
        extra_gt = alg_agg[alg_agg["algorithm"].isin(new_algs) & ~alg_agg["algorithm"].isin(top_gt["algorithm"])]
        shown_gt = pd.concat([top_gt, extra_gt], ignore_index=True)
        cmp_rows = []
        for _, r in shown_gt.iterrows():
            alg = str(r["algorithm"])
            name = f"**{alg}**" if alg in new_algs else alg
            cmp_rows.append(
                [
                    name,
                    _fmt(r["sym_pct"], 1) + "%",
                    _fmt(r["acc_pct"], 1) + "%",
                    _fmt(r["median_r2"], 4),
                    _fmt(r["median_cplx"], 1),
                    _fmt(r["median_t"], 2),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Algorithm",
                    "Symbolic Soln",
                    "Acc Soln ($R^2>0.999$)",
                    "Median $R^2$",
                    "Median Complexity",
                    "Median Time (s)",
                ],
                cmp_rows,
                ["---", "---:", "---:", "---:", "---:", "---:"],
            )
        )
        lines.append("")

    lines.extend(_modern_srbench_context_lines())
    return "\n".join(lines)


def _modern_srbench_context_lines() -> list[str]:
    bib = render_bibliography(
        [
            "srbench2021",
            "operon2020",
            "udsr2022",
            "pysr2023",
            "rilsrols2023",
            "tpsr2023",
            "gecco2022",
            "parfam2025",
            "eggp2025",
            "srbench2025",
        ]
    )
    return [
        f"### Contemporary Literature Context (2020-2025, beyond original {cite('srbench2021')} feather baselines)",
        "",
        "> **Protocol note**: Rows in the primary table above are computed directly from identical PMLB / Feynman / Strogatz splits in `results/*.feather` (10 random seeds per dataset). The reference table below summarizes additional post-2021 methods reported in peer-reviewed SRBench literature alongside their typical compute budgets.",
        "",
        _md_table(
            ["Published Method", "BBox Med $R^2$ / Rank", "Typical Size", "GT Clean / Noise=0.1", "Typical Compute Budget", "Reference"],
            SRBENCH_MODERN_CONTEXT_TABLE,
            ["---", "---", "---", "---", "---", "---"],
        ),
        "",
        bib,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["blackbox", "groundtruth"], required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--label", type=str, default="SRBench")
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None, help="Optional standalone Markdown report file")
    args = parser.parse_args()

    if args.mode == "blackbox":
        md = summarize_blackbox(args.result, args.baseline, args.label)
    else:
        md = summarize_groundtruth(args.result, args.baseline, args.label)

    print(md)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(md + "\n", encoding="utf-8")
    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
