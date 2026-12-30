"""Collate sharded DIGEN JSON results with official 8-method chartsdata.pkl and generate official plots.

Transparently executes the official `upstream/digen` (`EpistasisLab/digen`) postprocessing pipeline:
  1. Loads all per-dataset JSON curve files written by `benchmarks/bench_digen.py` (produced by
     official `digen.Benchmark.evaluate()`).
  2. Merges target method metrics with all 8 official tuned DIGEN classifiers bundled in
     `upstream/digen/digen/chartsdata.pkl` (`XGBClassifier`, `GradientBoostingClassifier`,
     `LGBMClassifier`, `RandomForestClassifier`, `SVC`, `KNeighborsClassifier`,
     `DecisionTreeClassifier`, `LogisticRegression`) on the exact same official 80/20 splits.
  3. Computes exact 9-method per-dataset rankings (`rank_auroc`, `rank_auprc`, `rank_f1`),
     head-to-head win counts, and aggregated leaderboard tables (`digen_official_leaderboard.csv`,
     `digen_official_per_dataset.csv`, `digen_official_summary.json`).
  4. Executes the official `digen.Benchmark` visualizations directly from `upstream/digen/digen/benchmark.py`:
       - `plot_heatmap(new_results=...)` -> `figs/digen_official_heatmap.png`
       - `plot_parallel_coordinates(new_results=...)` -> `figs/digen_official_parallel_coordinates.png`
       - `plot_roc(dataset_name, new_results=...)` -> `figs/digen_official_roc.png`
       - `plot_prc(dataset_name, new_results=...)` -> `figs/digen_official_prc.png`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_digen import DEFAULT_UPSTREAM_DIR, load_official_digen_module


def load_target_digen_jsons(results_dirs: list[Path]) -> tuple[str, dict[str, Any]]:
    """Collect sharded per-dataset official DIGEN curve JSONs into `digen.Benchmark` `new_results` format."""
    seen: set[Path] = set()
    entries: dict[str, dict[str, Any]] = {}
    alg_name = "HROCH2"

    for rdir in results_dirs:
        rdir = Path(rdir)
        if not rdir.exists():
            continue
        candidates: list[Path] = []
        if rdir.name == "digen_json":
            candidates.append(rdir)
        direct = rdir / "digen_json"
        if direct.is_dir():
            candidates.append(direct)
        for p in rdir.rglob("digen_json"):
            if p.is_dir() and p not in candidates:
                candidates.append(p)
        if not candidates:
            candidates.append(rdir)

        for cand in candidates:
            for jf in sorted(cand.rglob("*.json")):
                res_p = jf.resolve()
                if res_p in seen:
                    continue
                seen.add(res_p)
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict) or "dataset" not in data or "fpr" not in data or "tpr" not in data:
                    continue
                ds = str(data["dataset"])
                alg_name = str(data.get("algorithm", alg_name))
                entries[ds] = {
                    "dataset": ds,
                    "classifier": alg_name,
                    "fpr": np.asarray(data["fpr"], dtype=np.float64),
                    "tpr": np.asarray(data["tpr"], dtype=np.float64),
                    "prec": np.asarray(data["prec"], dtype=np.float64),
                    "rec": np.asarray(data["rec"], dtype=np.float64),
                    "auroc": float(data["auroc"]),
                    "f1_score": float(data["f1_score"]),
                    "auprc": float(data["auprc"]),
                    "fit_time_s": float(data.get("fit_time_s", float("nan"))),
                    "ast_length": float(data.get("ast_length", float("nan"))),
                }

    new_results: dict[str, Any] = dict(entries)
    new_results["name"] = alg_name
    return alg_name, new_results


def build_official_comparison(
    bench: Any,
    alg_name: str,
    new_results: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Merge target results with official 8-method `bench.data` and compute exact 9-method rankings."""
    eval_datasets = [k for k in bench.list_datasets() if k in new_results]
    if not eval_datasets:
        raise ValueError("No matching DIGEN datasets found in target JSON results.")

    ref = bench.data[bench.data["dataset"].isin(eval_datasets)][
        ["classifier", "dataset", "auroc", "auprc", "f1_score"]
    ].copy()
    ref["is_target"] = False

    target_rows = [
        {
            "classifier": alg_name,
            "dataset": ds,
            "auroc": float(new_results[ds]["auroc"]),
            "auprc": float(new_results[ds]["auprc"]),
            "f1_score": float(new_results[ds]["f1_score"]),
            "is_target": True,
        }
        for ds in eval_datasets
    ]
    merged = pd.concat([ref, pd.DataFrame.from_records(target_rows)], ignore_index=True)

    # Exact per-dataset dense/average rankings across all 9 methods (higher metric = better rank 1)
    for col, rcol in (("auroc", "rank_auroc"), ("auprc", "rank_auprc"), ("f1_score", "rank_f1")):
        merged[rcol] = merged.groupby("dataset")[col].rank(ascending=False, method="min")

    lb = (
        merged.groupby(["classifier", "is_target"], as_index=False)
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

    # Head-to-head win/tie/loss summary vs every official DIGEN classifier
    piv = merged.pivot(index="dataset", columns="classifier", values="auroc")
    h2h: dict[str, dict[str, int]] = {}
    if alg_name in piv.columns:
        t_col = piv[alg_name]
        for clf in sorted(c for c in piv.columns if c != alg_name):
            diff = t_col - piv[clf]
            h2h[clf] = {
                "wins": int((diff > 1e-12).sum()),
                "ties": int((diff.abs() <= 1e-12).sum()),
                "losses": int((diff < -1e-12).sum()),
            }

    summary = {
        "algorithm": alg_name,
        "n_datasets": len(eval_datasets),
        "datasets": eval_datasets,
        "leaderboard": lb.to_dict(orient="records"),
        "head_to_head_auroc": h2h,
    }
    return merged, lb, summary


def render_official_digen_plots(
    bench: Any,
    alg_name: str,
    new_results: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    """Execute official `digen.Benchmark` plotting methods and save PNG artifacts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    eval_datasets = [k for k in bench.list_datasets() if k in new_results]
    saved: list[str] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. Official DIGEN Clustermap Heatmap (requires >= 2 datasets)
        if len(eval_datasets) >= 2:
            try:
                cg, _ax = bench.plot_heatmap(datasets=eval_datasets, new_results=new_results)
                out_p = fig_dir / "digen_official_heatmap.png"
                cg.fig.savefig(out_p, dpi=150, bbox_inches="tight")
                plt.close(cg.fig)
                saved.append(out_p.name)
            except Exception as exc:
                print(f"[digen-eval] Warning: official plot_heatmap failed: {exc}")

        # 2. Official DIGEN Parallel Coordinates Plot (relative AUROC difference vs evaluated method)
        if len(eval_datasets) >= 1:
            try:
                fig, _ax = bench.plot_parallel_coordinates(datasets=eval_datasets, new_results=new_results)
                out_p = fig_dir / "digen_official_parallel_coordinates.png"
                fig.savefig(out_p, dpi=150, bbox_inches="tight")
                plt.close(fig)
                saved.append(out_p.name)
            except Exception as exc:
                print(f"[digen-eval] Warning: official plot_parallel_coordinates failed: {exc}")

        # 3. Official DIGEN ROC & PRC curves (canonical tutorial datasets if present, else best/hardest)
        roc_ds = "digen10_8322" if "digen10_8322" in eval_datasets else max(
            eval_datasets, key=lambda d: float(new_results[d]["auroc"])
        )
        prc_ds = "digen18_5578" if "digen18_5578" in eval_datasets else min(
            eval_datasets, key=lambda d: float(new_results[d]["auroc"])
        )
        try:
            fig, ax = bench.plot_roc(dataset_name=roc_ds, new_results=new_results)
            ax.set_title(f"Official DIGEN ROC Curves — {roc_ds}", fontweight="bold", fontsize=22)
            out_p = fig_dir / "digen_official_roc.png"
            fig.savefig(out_p, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p.name)
        except Exception as exc:
            print(f"[digen-eval] Warning: official plot_roc({roc_ds}) failed: {exc}")

        try:
            fig, ax = bench.plot_prc(dataset_name=prc_ds, new_results=new_results)
            ax.set_title(f"Official DIGEN PRC Curves — {prc_ds}", fontweight="bold", fontsize=22)
            out_p = fig_dir / "digen_official_prc.png"
            fig.savefig(out_p, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(out_p.name)
        except Exception as exc:
            print(f"[digen-eval] Warning: official plot_prc({prc_ds}) failed: {exc}")

    return saved


def evaluate_official_digen(
    upstream_dir: Path,
    results_dirs: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    """Run full official DIGEN collation, 9-method ranking, and official visualization export."""
    digen_mod = load_official_digen_module(upstream_dir)
    bench = digen_mod.Benchmark()
    alg_name, new_results = load_target_digen_jsons(results_dirs)
    merged, lb, summary = build_official_comparison(bench, alg_name, new_results)

    out_dir = Path(out_dir)
    digen_out = out_dir / "digen_official"
    digen_out.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figs"

    merged.to_csv(digen_out / "digen_official_per_dataset.csv", index=False)
    lb.to_csv(digen_out / "digen_official_leaderboard.csv", index=False)

    saved_plots = render_official_digen_plots(bench, alg_name, new_results, fig_dir)
    summary["plots"] = saved_plots
    (digen_out / "digen_official_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[digen-eval] Collated {summary['n_datasets']} datasets for {alg_name}; "
        f"saved {len(saved_plots)} official DIGEN plots -> {fig_dir}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, default=DEFAULT_UPSTREAM_DIR)
    parser.add_argument("--results-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluate_official_digen(args.upstream_dir, args.results_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
