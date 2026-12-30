"""Benchmark audit metadata, provenance manifest generation, and human-auditable sample tables."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class SuiteAuditMeta:
    """Single source of truth for a suite's verification tier and upstream provenance."""

    tier: str  # "A", "B", or "C"
    tier_label: str
    upstream_submodule: str | None
    upstream_url: str | None
    notes: str


BENCHMARK_AUDIT: dict[str, SuiteAuditMeta] = {
    "srbench": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Official Upstream Code)",
        upstream_submodule="upstream/srbench",
        upstream_url="https://github.com/janoPig/srbench",
        notes=(
            "Runs original SRBench analyze.py / evaluate_model.py / assess_symbolic_model.py "
            "from pinned fork upstream/srbench@git_workflow with 4 documented compatibility/bugfix patches "
            "in scripts/prepare_srbench.py (see BENCHMARK_AUDIT.md)."
        ),
    ),
    "pisr": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Official Blind PISR-1330 Splits & 1:1 Numerical (Strict SymPy Proxy)",
        upstream_submodule="upstream/pisr",
        upstream_url="https://github.com/ChenxiHeCam/Physics_Informed_Symbolic_Regression",
        notes=(
            "Uses pinned official PISR-1330 blind fit/rank/score/reference archives from upstream/pisr. "
            "Numerical Recovery (R^2>0.99) is 1:1 comparable to the paper; SymPy Exact (structural_recovery) is "
            "an independent pure-SymPy strict identity proxy (decoupled from nmse thresholds, stricter than the "
            "paper's manual/approximation assessments). Documented fixes: 0-predictor guard, exact rank tie-break, sharding."
        ),
    ),
    "llmsrbench": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Verified Official Numeric Metrics + Deterministic SymPy-SA Proxy",
        upstream_submodule="upstream/llm-srbench",
        upstream_url="https://github.com/deep-symbolic-mathematics/llm-srbench",
        notes=(
            "Calls official upstream compute_output_base_metrics from upstream/llm-srbench/bench/pipelines.py "
            "and computes exact pointwise Acc_tau. Symbolic Accuracy (SymPy-SA) is a strict deterministic "
            "SymPy proxy for the paper's GPT-4o LLM-as-a-Judge; full untruncated results.jsonl is exported "
            "in upstream schema for independent LLM judging."
        ),
    ),
    "srbench2025": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Official cavalab/srbench@srbench_2025 Evaluator, Feathers & Notebooks)",
        upstream_submodule="upstream/srbench2025",
        upstream_url="https://github.com/cavalab/srbench/tree/srbench_2025",
        notes=(
            "Executes official upstream/srbench2025/experiment/evaluate_model.py directly on the exact 12 Black-Box "
            "+ 12 First-Principles PMLB datasets and official SEEDS[:30] (75/25 split, max_train=40000, scale_x=True, "
            "scale_y=True, official SymPy model_size & simplicity), collates JSONs with the official 25-method Git LFS "
            "results.feather files, and executes official perfprof_plots.ipynb, firstprinciples_results.ipynb, "
            "blackbox_results.ipynb, and statistical_comparisons.ipynb."
        ),
    ),
    "odebench": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Pinned Official 63-ODE Archive)",
        upstream_submodule="upstream/odeformer",
        upstream_url="https://github.com/sdascoli/odeformer",
        notes=(
            "Loads pinned upstream/odeformer/odeformer/odebench/strogatz_extended.json (63 ODEs, 1D-4D, "
            "2 ICs, sigma in {0, 0.05}), LSODA re-integration with blow-up/timeout guards, in-run SINDy-Poly3 "
            "baseline, untruncated equations, contract-tested."
        ),
    ),
    "srsd": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Pinned Official NED Evaluator)",
        upstream_submodule="upstream/srsd-benchmark",
        upstream_url="https://github.com/omron-sinicx/srsd-benchmark",
        notes=(
            "Calls official upstream/srsd-benchmark sympy2zss_module + compute_distance for NED when zss is "
            "installed (matching pure-Python Zhang-Shasha fallback). Strict SymPy exactness with zero numeric "
            "fallback, official HF train/test splits and dummy_vars, untruncated equations, contract-tested."
        ),
    ),
    "apo": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Official APO-8 Ceilings)",
        upstream_submodule=None,
        upstream_url="https://huggingface.co/datasets/fongks/APOFront",
        notes=(
            "Compares against official APO_MoreMetricsWithCode.zip APO-8 ceilings at AST lengths L=1..31 "
            "plus 75/25 OOS split (SRBench seed 11284), untruncated equations, contract-tested."
        ),
    ),
    "classic_sr": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Strict Unblended SymPy Exact)",
        upstream_submodule=None,
        upstream_url="https://arxiv.org/abs/1912.04871",
        notes=(
            "57 canonical SR equations (Nguyen, Nguyen-c, Livermore, Constant, Keijzer, Pagie, Vladislavleva, "
            "Korns, Jin), 10 seeds. Pure SymPy exact_recovery (removed nmse<1e-10 shortcut; nmse_1e10 reported "
            "separately), untruncated equations, contract-tested."
        ),
    ),
    "gecco": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Official GECCO 2022 Zenodo 6842176 Data, Evaluator & Notebooks)",
        upstream_submodule="upstream/srbench",
        upstream_url="https://zenodo.org/records/6842176",
        notes=(
            "Downloads official GECCO 2022 SRBench Competition Zenodo 6842176 archive (Stage 0: 20 PMLB x 5 seeds, "
            "Stage 1: 170 synthetic datasets across 5 properties, Stage 2: 3 NY COVID-19 tasks x 10 seeds), scores "
            "with official zenodo/postprocessing/evaluation.py, merges target JSON results with all 2022 competitors, "
            "and executes official stage0.ipynb, stage1.ipynb, and stage2_final_ratings.ipynb with minimal "
            "Pandas 2 / Windows SIGALRM compatibility shims."
        ),
    ),
    "openml_ctr23": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Study 353 Datasets with Uniform 10-Fold CV (Matched In-Run Baselines)",
        upstream_submodule=None,
        upstream_url="https://www.openml.org/s/353",
        notes=(
            "All 35 official OpenML Study 353 datasets with leakage-free in-fold preprocessing (median imputation + "
            "ordinal encoding) and matched in-run Ridge/RF/HistGB baselines. Marked Tier B because this runner uses "
            "uniform 10-fold CV (random_state=42) rather than OpenML Study 353's heterogeneous task-specific "
            "resampling procedures (10x10-fold CV / 10-fold CV / holdout)."
        ),
    ),
    "digen": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (Official EpistasisLab/digen Code, 8-Method Baselines & GT Check)",
        upstream_submodule="upstream/digen",
        upstream_url="https://github.com/EpistasisLab/digen",
        notes=(
            "Executes official upstream/digen digen.Benchmark.evaluate() directly on all 40 DIGEN datasets "
            "using each dataset's official random_state stratified 80/20 split, compares head-to-head against "
            "all 8 official 200-trial tuned ML classifiers from upstream/digen/digen/chartsdata.pkl, configures "
            "hroch2 with the matching 12-operator DIGEN instruction set (add,sub,mul,div,min,max,lt,gt,lte,gte,"
            "f_xor,f_nxor), and evaluates unblended ground-truth agreement/AUROC (10k unseen N(0,I_10) draws), "
            "active feature recovery, and strict pure-SymPy symbolic boundary equivalence."
        ),
    ),
    "pmlb_clf": SuiteAuditMeta(
        tier="A",
        tier_label="Tier A — Verified Faithful (PMLB v1.0 Classification)",
        upstream_submodule=None,
        upstream_url="https://github.com/EpistasisLab/pmlb",
        notes=(
            "Curated PMLB v1.0 binary & multiclass datasets (p<=100, classes<=10), stratified 75/25 splits, "
            "imbalance-aware class weights, in-run LogReg/RF/HistGB baselines, untruncated equations, contract-tested."
        ),
    ),
    "papers": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Verified Real-World Paper Splits (Train-Only Screening for P>64)",
        upstream_submodule=None,
        upstream_url=None,
        notes=(
            "9 peer-reviewed real-world datasets with documented OOD/published splits; train-only top-32 "
            "screening for wide omics (P>64) is documented transparently. In-run Ridge/LogReg/RF baselines, "
            "untruncated equations, contract-tested."
        ),
    ),
    "survival": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Verified Clinical Survival (Log-Time Surrogate Baselines)",
        upstream_submodule=None,
        upstream_url="https://github.com/vincentarelbundock/Rdatasets",
        notes=(
            "6 clinical Rdatasets + 2 synthetic nonlinear Cox datasets, leakage-free in-fold median imputation, "
            "Harrell's C-index. Marked Tier B because in-run Ridge/RF baselines use -log(time) surrogate rather "
            "than lifelines CoxPH. Untruncated equations, contract-tested."
        ),
    ),
    "boolean": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Official UCI MONK + Synthetic Logic Circuits",
        upstream_submodule=None,
        upstream_url="https://archive.ics.uci.edu/dataset/70/monk+s+problems",
        notes=(
            "Official UCI MONK 1-3 (leakage-free train-fit OneHotEncoder) + 4 synthetic boolean circuits, "
            "in-run DecisionTree/RF baselines, untruncated equations, contract-tested."
        ),
    ),
    "approx": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Internal Minimax Hardware Approximation Suite",
        upstream_submodule=None,
        upstream_url=None,
        notes=(
            "Internal benchmark of 10 elementary functions x 2 hardware op-weight profiles under L_inf max_error; "
            "untruncated equations, contract-tested."
        ),
    ),
    "dependence": SuiteAuditMeta(
        tier="B",
        tier_label="Tier B — Internal Nonlinear Dependence & Screening Suite",
        upstream_submodule=None,
        upstream_url="https://doi.org/10.1080/01621459.2020.1758115",
        notes=(
            "Internal deterministic benchmark of hroch2 psi_W & xicor vs Pearson, Spearman, and Mutual Info "
            "across 8 patterns + high-dim variable screening; contract-tested."
        ),
    ),
}


def get_suite_audit(suite_name: str) -> SuiteAuditMeta:
    return BENCHMARK_AUDIT.get(
        suite_name,
        SuiteAuditMeta(
            tier="C",
            tier_label="Tier C — Draft / Unaudited",
            upstream_submodule=None,
            upstream_url=None,
            notes="Suite not registered in BENCHMARK_AUDIT.",
        ),
    )


def _git_output(args: list[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=str(cwd), stderr=subprocess.DEVNULL, text=True, timeout=10
        )
        return out.strip()
    except Exception:
        return "unknown"


def _submodule_shas(repo_root: Path) -> dict[str, str]:
    raw = _git_output(["submodule", "status"], repo_root)
    if raw == "unknown" or not raw:
        return {}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            sha = parts[0].lstrip("-+U")
            out[parts[1]] = sha
    return out


# Minimum expected full-run scope per suite (used for dynamic completeness verification
# so partial / smoke / missing-shard runs never receive an unqualified "Tier A Complete" badge).
EXPECTED_SUITE_SPEC: dict[str, dict[str, int]] = {
    "srbench2025": {"datasets": 24, "target_rows": 720},
    "pisr": {"datasets": 1330, "target_rows": 3990},
    "odebench": {"datasets": 63, "target_rows": 252},
    "srsd": {"datasets": 120, "target_rows": 120},
    "llmsrbench": {"datasets": 239, "target_rows": 239},
    "classic_sr": {"datasets": 57, "target_rows": 570},
    "gecco": {"datasets": 180, "target_rows": 270},
    "apo": {"datasets": 20, "target_rows": 20},
    "openml_ctr23": {"datasets": 35, "target_rows": 350},
    "digen": {"datasets": 40, "target_rows": 40},
    "pmlb_clf": {"datasets": 20, "target_rows": 20},
    "papers": {"datasets": 9, "target_rows": 9},
    "survival": {"datasets": 8, "target_rows": 40},
    "boolean": {"datasets": 7, "target_rows": 7},
    "approx": {"datasets": 10, "target_rows": 20},
    "dependence": {"datasets": 8, "target_rows": 8},
}


def _evaluate_suite_runtime_audit(name: str, df: pd.DataFrame, inrun_baselines: frozenset[str]) -> dict[str, Any]:
    """Compute dynamic completeness, baseline seed/fold parity, target SHA, and stability checks."""
    id_col = next((c for c in ("law_id", "dataset", "problem", "function", "case") if c in df.columns), None)
    r2_col = next((c for c in ("r2_test", "r2", "id_r2", "traj_r2") if c in df.columns), None)

    alg_counts: dict[str, int] = {}
    target_rows = int(len(df))
    target_ds = int(df[id_col].nunique()) if id_col else int(len(df))
    parity_ok = True
    parity_note = ""

    if "algorithm" in df.columns and len(df):
        vc = df["algorithm"].dropna().astype(str).value_counts()
        alg_counts = {str(k): int(v) for k, v in vc.items()}
        target_mask = ~df["algorithm"].astype(str).str.strip().str.lower().isin(inrun_baselines)
        if target_mask.any():
            target_df = df[target_mask]
            target_rows = int(len(target_df))
            if id_col:
                target_ds = int(target_df[id_col].nunique())
        # Parity check across algorithms evaluated within the same run (skip dependence/papers mixed tasks)
        if len(alg_counts) >= 2 and name not in ("dependence", "papers"):
            counts_set = set(alg_counts.values())
            if len(counts_set) > 1:
                parity_ok = False
                min_a = min(alg_counts.items(), key=lambda kv: kv[1])
                max_a = max(alg_counts.items(), key=lambda kv: kv[1])
                parity_note = f"{min_a[0]}={min_a[1]} vs {max_a[0]}={max_a[1]} rows"

    spec = EXPECTED_SUITE_SPEC.get(name, {})
    exp_ds = int(spec.get("datasets", 0))
    exp_rows = int(spec.get("target_rows", 0))
    is_complete = True
    completeness_note = "complete"
    if exp_ds > 0 and target_ds < exp_ds:
        is_complete = False
        completeness_note = f"partial ({target_ds}/{exp_ds} datasets, {target_rows}/{exp_rows or target_rows} target rows)"
    elif exp_rows > 0 and target_rows < exp_rows:
        is_complete = False
        completeness_note = f"partial ({target_rows}/{exp_rows} target rows)"

    # Stability & non-finite prediction visibility
    catastrophic_count = 0
    min_r2: float | None = None
    if r2_col is not None and len(df):
        r2_vals = pd.to_numeric(df[r2_col], errors="coerce")
        if "algorithm" in df.columns:
            t_mask = ~df["algorithm"].astype(str).str.strip().str.lower().isin(inrun_baselines)
            if t_mask.any():
                r2_vals = r2_vals[t_mask]
        finite_r2 = r2_vals[np.isfinite(r2_vals)]
        if len(finite_r2):
            min_r2 = float(finite_r2.min())
            catastrophic_count = int((finite_r2 < -1.0).sum())

    nonfinite_rows = 0
    if "nonfinite_preds" in df.columns and len(df):
        nf = pd.to_numeric(df["nonfinite_preds"], errors="coerce").fillna(0)
        nonfinite_rows = int((nf > 0).sum())

    commits: list[str] = []
    if "target_commit" in df.columns:
        commits = sorted({str(v).strip() for v in df["target_commit"].dropna() if str(v).strip()})

    return {
        "target_datasets": target_ds,
        "target_rows": target_rows,
        "expected_datasets": exp_ds or None,
        "expected_target_rows": exp_rows or None,
        "complete": is_complete,
        "completeness_note": completeness_note,
        "parity_ok": parity_ok,
        "parity_note": parity_note,
        "algorithm_row_counts": alg_counts,
        "catastrophic_r2_lt_neg1": catastrophic_count,
        "min_r2": min_r2,
        "nonfinite_pred_rows": nonfinite_rows,
        "target_commits": commits,
    }


def collect_provenance(
    suites: dict[str, pd.DataFrame],
    label: str = "",
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """Build a JSON-serializable provenance and integrity manifest for a benchmark report."""
    hroch2_ver = ""
    _inrun_baselines = frozenset(
        {"logreg", "ridgecv", "ridge", "randomforest", "histgb", "decisiontree", "sindy_poly3", "spearman", "mutualinfo", "pearson"}
    )
    try:
        import hroch2

        native_fn = getattr(hroch2, "native_version", None)
        native_v = f" (native {native_fn()})" if callable(native_fn) else ""
        hroch2_ver = f"{getattr(hroch2, '__version__', 'installed')}{native_v}"
    except Exception:
        # In CI, the report job restores the public venv without installing the target regressor;
        # surface the evaluated target algorithm label(s) from shard CSVs dynamically.
        alg_names: set[str] = set()
        for df in suites.values():
            if "hroch2_version" in df.columns:
                vals = [str(v).strip() for v in df["hroch2_version"].dropna().unique() if str(v).strip()]
                if vals:
                    hroch2_ver = vals[0]
                    break
            if "algorithm" in df.columns:
                for a in df["algorithm"].dropna().astype(str).unique():
                    if a.strip().lower() not in _inrun_baselines:
                        alg_names.add(a)
        if not hroch2_ver:
            if alg_names:
                hroch2_ver = f"evaluated in worker shards ({', '.join(sorted(alg_names))})"
            else:
                hroch2_ver = "not-installed in report runner"

    sympy_ver = "not-installed"
    try:
        import sympy

        sympy_ver = str(sympy.__version__)
    except Exception:
        pass

    all_target_commits: set[str] = set()
    suite_stats: dict[str, Any] = {}
    for name, df in sorted(suites.items()):
        meta = get_suite_audit(name)
        err_count = int((df["error"].fillna("").astype(str).str.len() > 0).sum()) if "error" in df.columns else 0
        mean_time = float(df["fit_time_s"].mean()) if "fit_time_s" in df.columns and len(df) else None
        med_time = float(df["fit_time_s"].median()) if "fit_time_s" in df.columns and len(df) else None
        max_time = float(df["fit_time_s"].max()) if "fit_time_s" in df.columns and len(df) else None
        rt = _evaluate_suite_runtime_audit(name, df, _inrun_baselines)
        all_target_commits.update(rt["target_commits"])

        status_flags: list[str] = []
        if not rt["complete"]:
            status_flags.append(rt["completeness_note"].upper())
        if not rt["parity_ok"]:
            status_flags.append(f"PARITY MISMATCH ({rt['parity_note']})")
        if err_count > 0:
            status_flags.append(f"{err_count} ERRORS")
        if len(rt["target_commits"]) > 1:
            status_flags.append("MIXED TARGET SHAs")
        run_status = "COMPLETE" if not status_flags else "; ".join(status_flags)

        suite_stats[name] = {
            "tier": meta.tier,
            "tier_label": meta.tier_label,
            "run_status": run_status,
            "upstream_submodule": meta.upstream_submodule,
            "upstream_url": meta.upstream_url,
            "rows": int(len(df)),
            "errors": err_count,
            "mean_fit_time_s": mean_time,
            "median_fit_time_s": med_time,
            "max_fit_time_s": max_time,
            **rt,
        }

    sorted_commits = sorted(all_target_commits)
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "runsrb_commit": _git_output(["rev-parse", "HEAD"], repo_root),
        "runsrb_branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "runsrb_dirty": bool(_git_output(["status", "--porcelain"], repo_root)),
        "target_commits": sorted_commits,
        "mixed_target_commits": len(sorted_commits) > 1,
        "upstream_submodules": _submodule_shas(repo_root),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "sympy": sympy_ver,
            "hroch2": hroch2_ver,
        },
        "suites": suite_stats,
    }


def write_manifest(manifest: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def render_provenance_markdown(manifest: dict[str, Any]) -> str:
    """Render compact provenance + dynamic Audit Tier / completeness banner for BENCHMARK_REPORT.md."""
    lines = [
        "## Audit & Provenance",
        "",
        f"- **RunSRBench**: `{manifest['runsrb_branch']}@{str(manifest['runsrb_commit'])[:12]}`"
        + (" *(dirty working tree)*" if manifest.get("runsrb_dirty") else ""),
    ]
    t_commits = manifest.get("target_commits") or []
    if t_commits:
        c_str = ", ".join(f"`{c[:12]}`" for c in t_commits)
        lines.append(f"- **Target Regressor Commit SHA(s)**: {c_str}")
    subs = manifest.get("upstream_submodules") or {}
    if subs:
        sub_str = ", ".join(f"`{k}@{v[:12]}`" for k, v in sorted(subs.items()))
        lines.append(f"- **Pinned Upstream Submodules**: {sub_str}")
    env = manifest.get("environment", {})
    lines.append(
        f"- **Runtime**: Python `{env.get('python')}`, NumPy `{env.get('numpy')}`, "
        f"SymPy `{env.get('sympy')}`, Target `{env.get('hroch2')}`"
    )
    lines.append("")
    lines.append("| Suite | Design Tier | Run Status | Rows | Errors | Catastrophic ($R^2<-1$) | Mean Fit (s) | Upstream |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    has_tier_c = False
    has_incomplete = False
    has_parity_issue = False
    for name, st in sorted((manifest.get("suites") or {}).items()):
        if st["tier"] == "C":
            has_tier_c = True
        if not st.get("complete", True):
            has_incomplete = True
        if not st.get("parity_ok", True):
            has_parity_issue = True
        mean_val = st.get("mean_fit_time_s", st.get("median_fit_time_s"))
        mean_s = f"{mean_val:.2f}" if mean_val is not None else "-"
        up = st["upstream_submodule"] or st["upstream_url"] or "-"
        cat_cnt = int(st.get("catastrophic_r2_lt_neg1", 0))
        min_r2 = st.get("min_r2")
        cat_s = f"{cat_cnt} (min {min_r2:.2g})" if cat_cnt > 0 and min_r2 is not None else str(cat_cnt)
        status_s = st.get("run_status", "COMPLETE")
        lines.append(
            f"| `{name}` | **{st['tier_label']}** | `{status_s}` | {st['rows']} | {st['errors']} | {cat_s} | {mean_s} | `{up}` |"
        )
    lines.append("")
    if manifest.get("mixed_target_commits"):
        lines.append(
            f"> **CRITICAL PROVENANCE WARNING**: Results in this report come from **multiple distinct target commit SHAs** "
            f"({', '.join(f'`{c[:12]}`' for c in t_commits)}). Do NOT compare runs across different commits as an isolated time-budget sweep!"
        )
        lines.append("")
    if has_parity_issue:
        lines.append(
            "> **PARITY WARNING**: One or more suites have unequal `(dataset, seed/fold)` counts across evaluated algorithms. "
            "Do not draw head-to-head ranking conclusions until seed/fold parity is restored."
        )
        lines.append("")
    if has_incomplete:
        lines.append(
            "> **COMPLETENESS NOTICE**: One or more suites ran on a partial/smoke subset (see `Run Status`). "
            "Tier A/B publishability applies only to **COMPLETE** runs."
        )
        lines.append("")
    if has_tier_c:
        lines.append(
            "> **WARNING**: One or more suites in this report are **Tier C (Draft / Unaudited)**. "
            "Do not present Tier C numbers as verified publication results; see `BENCHMARK_AUDIT.md`."
        )
        lines.append("")
    lines.append(
        "> Full provenance (`manifest.json`), untruncated equations (`data/*.csv`), and human-reviewable "
        "PASS / borderline-FAIL / error examples (`audit_samples.md`) are bundled with this report."
    )
    lines.append("")
    return "\n".join(lines)


def _escape_md_code(text: object) -> str:
    s = str(text if text is not None else "").replace("\n", " ").replace("|", "\\|").strip()
    return f"`{s}`" if s else "-"


def write_audit_samples(suites: dict[str, pd.DataFrame], out_path: Path, sample_n: int = 10) -> None:
    """Write audit_samples.md showing random PASS, borderline high-accuracy FAIL, and all error rows."""
    lines = [
        "# Benchmark Audit Samples",
        "",
        "Human-verifiable inspection of raw discovered equations (untruncated) against ground truth.",
        "Inspect these 3 buckets per suite to spot false positives, false negatives, or runner errors immediately.",
        "",
    ]

    for suite_name, df in sorted(suites.items()):
        meta = get_suite_audit(suite_name)
        lines.append(f"## Suite: `{suite_name}` ({meta.tier_label})")
        lines.append("")
        if "equation" not in df.columns:
            lines.append("_No symbolic equation column present in this suite._")
            lines.append("")
            continue

        id_col = next((c for c in ("law_id", "dataset", "problem", "case") if c in df.columns), None)
        pass_col = next((c for c in ("symbolic_exact", "sym_exact", "sym_acc", "exact_match") if c in df.columns), None)
        nmse_col = next((c for c in ("nmse_score", "id_nmse", "nmse") if c in df.columns), None)
        gt_col = next((c for c in ("gt_equation", "source_expression") if c in df.columns), None)

        # 1. Errors
        if "error" in df.columns:
            errs = df[df["error"].fillna("").astype(str).str.len() > 0]
            lines.append(f"### Errors ({len(errs)} / {len(df)} rows)")
            lines.append("")
            if errs.empty:
                lines.append("None.")
            else:
                lines.append("| Task | Error |")
                lines.append("|---|---|")
                for _, r in errs.head(25).iterrows():
                    tid = r[id_col] if id_col else r.name
                    lines.append(f"| `{tid}` | {_escape_md_code(r['error'])} |")
            lines.append("")

        # 2. Sample PASS rows
        if pass_col is not None:
            passed = df[df[pass_col].fillna(0).astype(int) == 1]
            lines.append(f"### Sample PASS (`{pass_col} == 1`: {len(passed)} / {len(df)} total)")
            lines.append("")
            if passed.empty:
                lines.append("None.")
            else:
                samp = passed.sample(n=min(sample_n, len(passed)), random_state=42)
                header = "| Task | NMSE | AST | Predicted Equation |" + (" Ground Truth |" if gt_col else "")
                sep = "|---|---:|---:|---|" + ("---|" if gt_col else "")
                lines.extend([header, sep])
                for _, r in samp.iterrows():
                    tid = r[id_col] if id_col else r.name
                    nmse_v = f"{float(r[nmse_col]):.2e}" if nmse_col and pd.notna(r[nmse_col]) else "-"
                    ast_v = str(int(r["ast_length"])) if "ast_length" in df.columns and pd.notna(r["ast_length"]) else "-"
                    row_s = f"| `{tid}` | {nmse_v} | {ast_v} | {_escape_md_code(r['equation'])} |"
                    if gt_col:
                        row_s += f" {_escape_md_code(r[gt_col])} |"
                    lines.append(row_s)
            lines.append("")

            # 3. Borderline high-accuracy FAIL rows (NMSE < 1e-6 but pass_col == 0)
            if nmse_col is not None:
                nmse_vals = pd.to_numeric(df[nmse_col], errors="coerce")
                border = df[(df[pass_col].fillna(0).astype(int) == 0) & (nmse_vals < 1e-6)]
                lines.append(
                    f"### Borderline High-Accuracy FAIL (`{nmse_col} < 1e-6` but `{pass_col} == 0`: "
                    f"{len(border)} rows)"
                )
                lines.append("")
                if border.empty:
                    lines.append("None.")
                else:
                    border = border.assign(_nmse=nmse_vals[border.index]).sort_values("_nmse").head(sample_n)
                    header = "| Task | NMSE | AST | Predicted Equation |" + (" Ground Truth |" if gt_col else "")
                    sep = "|---|---:|---:|---|" + ("---|" if gt_col else "")
                    lines.extend([header, sep])
                    for _, r in border.iterrows():
                        tid = r[id_col] if id_col else r.name
                        nmse_v = f"{float(r['_nmse']):.2e}"
                        ast_v = str(int(r["ast_length"])) if "ast_length" in df.columns and pd.notna(r["ast_length"]) else "-"
                        row_s = f"| `{tid}` | {nmse_v} | {ast_v} | {_escape_md_code(r['equation'])} |"
                        if gt_col:
                            row_s += f" {_escape_md_code(r[gt_col])} |"
                        lines.append(row_s)
                lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
