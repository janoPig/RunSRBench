"""Contract tests for SRBench 2025, APO, GECCO, OpenML-CTR23, DIGEN, PMLB Clf, Papers, Survival, Boolean, Approx, Dependence."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_apo import APO_PAT, LENGTH_THRESHOLDS
from benchmarks.bench_approx import FUNCTIONS, PROFILES
from benchmarks.bench_boolean import make_synthetic_boolean_cases
from benchmarks.bench_dependence import generate_pattern
from benchmarks.bench_digen import _is_lfs_pointer, load_digen_table
from benchmarks.bench_gecco import make_gecco_diagnostic_cases
from benchmarks.bench_openml_ctr23 import _preprocess_fold
from benchmarks.bench_papers import PAPER_SPECS
from benchmarks.bench_pmlb_clf import discover_pmlb_classification
from benchmarks.bench_srbench2025 import (
    SRBENCH2025_BLACKBOX,
    SRBENCH2025_FIRST_PRINCIPLES,
    SRBENCH_SEEDS_30,
)
from benchmarks.bench_survival import make_synthetic_survival
from benchmarks.common import classification_metrics, harrell_c_index


def test_srbench2025_roster_and_seeds():
    assert len(SRBENCH2025_BLACKBOX) == 12
    assert len(SRBENCH2025_FIRST_PRINCIPLES) == 12
    assert len(set(SRBENCH2025_BLACKBOX) | set(SRBENCH2025_FIRST_PRINCIPLES)) == 24
    assert len(SRBENCH_SEEDS_30) == 30 and len(set(SRBENCH_SEEDS_30)) == 30


def test_apo_pattern_and_thresholds():
    m = APO_PAT.match("192_vineyard_L-BFGS-B_9_0_final.csv")
    assert m is not None and m.group(1) == "192_vineyard"
    assert LENGTH_THRESHOLDS == (1, 3, 5, 7, 9, 15, 21, 31)


def test_gecco_5_property_diagnostics():
    cases = make_gecco_diagnostic_cases()
    assert len(cases) == 5
    names = {c[1] for c in cases}
    assert "gecco_extrapolation_ood" in names
    for _trk, name, Xtr, ytr, Xte, yte in cases:
        assert np.all(np.isfinite(Xtr)) and np.all(np.isfinite(ytr))
        assert np.all(np.isfinite(Xte)) and np.all(np.isfinite(yte))
        if name == "gecco_extrapolation_ood":
            # Strictly disjoint OOD domain check
            assert float(np.max(Xtr)) <= 2.5 + 1e-9 and float(np.min(Xte)) >= 2.5 - 1e-9


def test_openml_ctr23_leakage_free_fold_preprocessing():
    X_tr_df = pd.DataFrame({"num": [1.0, 3.0, np.nan, 5.0], "cat": ["a", "b", "a", None]})
    X_te_df = pd.DataFrame({"num": [np.nan, 100.0], "cat": ["unseen_cat", "b"]})
    X_tr, X_te = _preprocess_fold(X_tr_df, X_te_df)
    assert X_tr.shape == (4, 2) and X_te.shape == (2, 2)
    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_te))
    # Test NaN must be imputed with TRAIN median (3.0), not test value 100.0!
    assert abs(X_te[0, 0] - 3.0) < 1e-9
    # Unseen category must map cleanly to -1.
    assert abs(X_te[0, 1] - (-1.0)) < 1e-9


def test_digen_lfs_guard_and_classification_oracle(tmp_path: Path):
    lfs = tmp_path / "digen1_ptr.tsv"
    lfs.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1234\n", encoding="utf-8")
    assert _is_lfs_pointer(lfs)

    real = tmp_path / "digen1.csv"
    pd.DataFrame({"f0": [0.1, 0.2, 0.8, 0.9], "target": [0, 0, 1, 1]}).to_csv(real, index=False)
    assert not _is_lfs_pointer(real)
    X, y = load_digen_table(real)
    assert X.shape == (4, 1) and list(y) == [0, 0, 1, 1]

    # Oracle vs dummy classification metrics
    classes = np.array([0, 1])
    m_oracle = classification_metrics(y, y, np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float), classes)
    assert m_oracle["accuracy"] == 1.0 and m_oracle["auroc"] == 1.0
    m_dummy = classification_metrics(y, np.zeros_like(y), np.full((4, 2), 0.5), classes)
    assert m_dummy["auroc"] == 0.5 and m_dummy["balanced_accuracy"] == 0.5


def test_pmlb_clf_discovery(tmp_path: Path):
    ds_dir = tmp_path / "datasets" / "toy_clf"
    ds_dir.mkdir(parents=True)
    (ds_dir / "metadata.yaml").write_text("task: classification\nn_observations: 100\nn_features: 4\nn_classes: 2\n", encoding="utf-8")
    pd.DataFrame({"x0": [0, 1], "target": [0, 1]}).to_csv(ds_dir / "toy_clf.tsv.gz", sep="\t", index=False, compression="gzip")
    found = discover_pmlb_classification(tmp_path)
    assert len(found) == 1 and found[0][0] == "toy_clf" and found[0][2] == 2


def test_papers_survival_boolean_approx_dependence_contracts():
    # Papers
    assert len(PAPER_SPECS) == 9
    assert all(s["url"].startswith("https://") for s in PAPER_SPECS)

    # Survival C-index oracle / dummy / inverted + synthetic data
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    e = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    assert harrell_c_index(t, e, np.array([5.0, 4.0, 3.0, 2.0, 1.0])) == 1.0
    assert harrell_c_index(t, e, np.ones(5)) == 0.5
    assert harrell_c_index(t, e, np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == 0.0
    surv_cases = make_synthetic_survival()
    assert len(surv_cases) == 2
    for _cid, X, t_obs, ev, _names in surv_cases:
        assert np.all(np.isfinite(X)) and np.all(t_obs > 0) and 0.0 < float(np.mean(ev)) < 1.0

    # Boolean
    bool_cases = make_synthetic_boolean_cases()
    assert len(bool_cases) == 4
    for _cid, Xtr, ytr, Xte, yte in bool_cases:
        assert set(np.unique(ytr)).issubset({0, 1}) and set(np.unique(yte)).issubset({0, 1})

    # Approx
    assert len(FUNCTIONS) == 10 and len(PROFILES) == 2
    for _name, lo, hi, fn in FUNCTIONS:
        vals = np.asarray(fn(np.linspace(lo, hi, 32)), dtype=np.float64)
        assert np.all(np.isfinite(vals))

    # Dependence
    rng = np.random.default_rng(123)
    for pat in ("linear", "quadratic", "cubic", "sine_highfreq", "circle", "cross", "checkerboard", "pure_noise"):
        x, y = generate_pattern(pat, 128, 0.1, rng)
        assert len(x) == 128 and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
