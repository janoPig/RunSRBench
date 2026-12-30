"""Contract tests for provenance manifest, audit_samples.md, and Tier badges in generate_report.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_generate_report_writes_audit_bundle_and_tier_badges(tmp_path: Path):
    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "report"
    in_dir.mkdir(parents=True)

    # Minimal synthetic PISR (Tier A) + classic_sr (Tier C) rows.
    long_eq = " + ".join(f"x0*{i}" for i in range(1, 40))  # > 200 chars to verify no truncation.
    pd.DataFrame(
        [
            {
                "suite": "pisr",
                "algorithm": "HROCH2_1s",
                "law_id": "law_pass",
                "subset": "physics797",
                "source_cohort": "phys",
                "collection": "physical_978",
                "seed": 11,
                "n_vars": 2,
                "fit_time_s": 0.4,
                "r2_rank": 1.0,
                "nmse_score": 1e-31,
                "numerical_recovery": 1,
                "exact_numeric": 1,
                "symbolic_exact": 1,
                "structural_recovery": 1,
                "joint_recovery": 1,
                "ast_length": 5,
                "source_expression": "y = 2*x0",
                "equation": "2*x0",
                "error": "",
                "r2": 1.0,
                "r2_zero": 1.0,
                "rmse": 0.0,
                "mae": 0.0,
                "nmse": 0.0,
            },
            {
                "suite": "pisr",
                "algorithm": "HROCH2_1s",
                "law_id": "law_borderline",
                "subset": "physics797",
                "source_cohort": "phys",
                "collection": "physical_978",
                "seed": 11,
                "n_vars": 2,
                "fit_time_s": 0.5,
                "r2_rank": 0.99999999,
                "nmse_score": 1e-11,
                "numerical_recovery": 1,
                "exact_numeric": 1,
                "symbolic_exact": 0,
                "structural_recovery": 0,
                "joint_recovery": 0,
                "ast_length": 75,
                "source_expression": "y = exp(x0)",
                "equation": long_eq,
                "error": "",
                "r2": 0.99999999,
                "r2_zero": 0.99999999,
                "rmse": 1e-5,
                "mae": 1e-5,
                "nmse": 1e-11,
            },
            {
                "suite": "pisr",
                "algorithm": "HROCH2_1s",
                "law_id": "law_const_fail",
                "subset": "physics797",
                "source_cohort": "phys",
                "collection": "physical_978",
                "seed": 11,
                "n_vars": 2,
                "fit_time_s": 0.1,
                "r2_rank": -0.001,
                "nmse_score": 1.001,
                "numerical_recovery": 0,
                "exact_numeric": 0,
                "symbolic_exact": 0,
                "structural_recovery": 0,
                "joint_recovery": 0,
                "ast_length": 1,
                "source_expression": "y = sin(x0)",
                "equation": "1.795473",
                "error": "",
                "r2": -0.0013,
                "r2_zero": 0.0,
                "rmse": 1.0,
                "mae": 1.0,
                "nmse": 1.001,
            },
        ]
    ).to_csv(in_dir / "pisr.csv", index=False)

    pd.DataFrame(
        [
            {
                "suite": "classic_sr",
                "family": "Nguyen",
                "dataset": "Nguyen-1",
                "algorithm": "HROCH2_1s",
                "seed": 0,
                "fit_time_s": 0.2,
                "exact_recovery": 1,
                "nmse_1e10": 1,
                "r2": 1.0,
                "r2_zero": 1.0,
                "nmse": 0.0,
                "ast_length": 7,
                "equation": "x0**3 + x0**2 + x0",
                "error": "",
            }
        ]
    ).to_csv(in_dir / "classic.csv", index=False)

    rc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "generate_report.py"),
            "--input-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--label",
            "contract_test",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 0, rc.stderr

    report_md = (out_dir / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "Tier A" in report_md
    assert "Measured Results — **HROCH2_1s** (This Run)" in report_md
    assert "Mean Fit (s)" in report_md
    assert "Mean Time (s)" in report_md
    assert "Exact Numeric (NMSE<1e-10)" in report_md
    assert "Structural (SymPy Exact)" in report_md
    # Sample equations must showcase high-performing law_pass (not AST=1 failed constant law_const_fail).
    sample_sec = report_md.split("## Sample Discovered Symbolic Equations", 1)[1]
    assert "`law_pass`" in sample_sec
    assert "law_const_fail" not in sample_sec
    assert "1.795473" not in sample_sec

    # Verify non-HROCH2 algorithm names (e.g. original HROCH or PySR) render dynamically too.
    from benchmarks.generate_report import section_pisr, render_sample_equations

    pisr_df = pd.read_csv(in_dir / "pisr.csv")
    pisr_df["algorithm"] = "HROCH_orig_1s"
    sec_md, _ = section_pisr(pisr_df, out_dir / "figs_alt")
    assert "Measured Results — **HROCH_orig_1s** (This Run)" in sec_md
    assert "`law_pass`" in render_sample_equations({"pisr": pisr_df})

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["suites"]["pisr"]["tier"] == "A"
    assert manifest["suites"]["classic_sr"]["tier"] == "A"
    assert manifest["suites"]["pisr"]["rows"] == 3
    assert "upstream/pisr" in manifest["upstream_submodules"]

    audit_md = (out_dir / "audit_samples.md").read_text(encoding="utf-8")
    assert "law_pass" in audit_md
    assert "law_borderline" in audit_md
    assert long_eq in audit_md  # Untruncated!

    # Verify any unregistered suite still triggers Tier C unaudited warning.
    from benchmarks.audit import get_suite_audit, render_provenance_markdown

    assert get_suite_audit("unregistered_experimental_suite").tier == "C"
    fake_manifest = dict(manifest)
    fake_manifest["suites"] = {
        "unregistered_experimental_suite": {
            "tier": "C",
            "tier_label": "Tier C — Draft / Unaudited",
            "upstream_submodule": None,
            "upstream_url": None,
            "rows": 1,
            "errors": 0,
            "median_fit_time_s": 0.1,
            "max_fit_time_s": 0.1,
        }
    }
    assert "UNAUDITED" in render_provenance_markdown(fake_manifest).upper()


def test_regression_metrics_zero_test_mean_leakage():
    import math
    import numpy as np
    from benchmarks.common import regression_metrics

    y_te = np.array([10.0, 20.0, 30.0])
    yp_bad = np.array([np.nan, np.inf, -np.inf])

    # Without y_train_mean, non-finite predictions must NOT fall back to mean(y_te)!
    m_none = regression_metrics(y_te, yp_bad)
    assert m_none["nonfinite_preds"] == 3
    assert math.isnan(m_none["r2"])
    assert math.isinf(m_none["rmse"])

    # With y_train_mean=-100.0, must substitute -100.0 (not mean(y_te)=20.0), giving negative R^2!
    m_tr = regression_metrics(y_te, yp_bad, y_train_mean=-100.0)
    assert m_tr["nonfinite_preds"] == 3
    assert m_tr["r2"] < -100.0


def test_dynamic_audit_completeness_parity_sha_and_catastrophic():
    from benchmarks.audit import collect_provenance, render_provenance_markdown

    # Unequal baseline counts (parity mismatch), mixed target SHAs, partial scope, and catastrophic R^2
    df_bad = pd.DataFrame(
        [
            {"dataset": "diamonds", "algorithm": "HROCH2_10s", "fold": 0, "r2": 0.95, "r2_zero": 0.95, "fit_time_s": 1.0, "target_commit": "aaaa1111bbbb2222cccc3333dddd4444eeee5555"},
            {"dataset": "diamonds", "algorithm": "HROCH2_10s", "fold": 1, "r2": -2.29e19, "r2_zero": 0.0, "fit_time_s": 1.0, "target_commit": "ffff9999eeee8888dddd7777cccc6666bbbb5555"},
            {"dataset": "diamonds", "algorithm": "RandomForest", "fold": 0, "r2": 0.97, "r2_zero": 0.97, "fit_time_s": 0.5, "target_commit": "aaaa1111bbbb2222cccc3333dddd4444eeee5555"},
        ]
    )
    manifest = collect_provenance({"openml_ctr23": df_bad}, label="audit_test")
    st = manifest["suites"]["openml_ctr23"]
    assert st["complete"] is False
    assert st["parity_ok"] is False
    assert st["catastrophic_r2_lt_neg1"] == 1
    assert st["min_r2"] < -1e19
    assert manifest["mixed_target_commits"] is True

    md = render_provenance_markdown(manifest)
    assert "CRITICAL PROVENANCE WARNING" in md
    assert "PARITY WARNING" in md
    assert "COMPLETENESS NOTICE" in md
    assert "aaaa1111bbbb" in md and "ffff9999eeee" in md
