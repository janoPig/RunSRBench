"""Contract tests for the faithful DIGEN benchmark pipeline (`upstream/digen`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.audit import EXPECTED_SUITE_SPEC, get_suite_audit
from benchmarks.bench_digen import (
    DEFAULT_UPSTREAM_DIR,
    DIGEN_FEATURE_NAMES,
    DIGEN_OPERATIONS,
    check_digen_symbolic_exact,
    compute_digen_gt_spec,
    eval_digen_gt_raw,
    extract_pred_features,
    load_official_digen_module,
)
from scripts.eval_digen_official import evaluate_official_digen


def test_digen_upstream_submodule_integrity():
    """Verify pinned upstream/digen has official code, 40 datasets, 8 tuned classifiers, and 40 GT formulas."""
    assert (DEFAULT_UPSTREAM_DIR / "digen" / "benchmark.py").exists()
    assert (DEFAULT_UPSTREAM_DIR / "digen" / "dataset.py").exists()
    assert (DEFAULT_UPSTREAM_DIR / "digen" / "stats.csv").exists()
    assert (DEFAULT_UPSTREAM_DIR / "digen" / "chartsdata.pkl").exists()

    digen_mod = load_official_digen_module(DEFAULT_UPSTREAM_DIR)
    bench = digen_mod.Benchmark()
    datasets = bench.list_datasets()
    methods = bench.list_methods()
    models = bench.get_models()

    assert len(datasets) == 40
    assert len(models) == 40
    assert len(methods) == 8
    assert set(methods) == {
        "DecisionTreeClassifier",
        "GradientBoostingClassifier",
        "KNeighborsClassifier",
        "LGBMClassifier",
        "LogisticRegression",
        "RandomForestClassifier",
        "SVC",
        "XGBClassifier",
    }

    # Verify all 40 local TSV files exist and are real gzipped datasets (not LFS pointers)
    for ds in datasets:
        p = DEFAULT_UPSTREAM_DIR / "datasets" / ds / f"{ds}.tsv"
        assert p.exists(), f"Missing DIGEN dataset file: {p}"
        assert p.read_bytes()[:2] == b"\x1f\x8b", f"Not gzipped TSV: {p}"

    # Verify audit metadata and completeness spec
    meta = get_suite_audit("digen")
    assert meta.tier == "A"
    assert meta.upstream_submodule == "upstream/digen"
    assert EXPECTED_SUITE_SPEC["digen"] == {"datasets": 40, "target_rows": 40}

    # Verify DIGEN operator string matches all 12 DIGEN primitives
    ops = [tok.strip() for tok in DIGEN_OPERATIONS.split(",") if tok.strip()]
    assert set(ops) == {"add", "sub", "mul", "div", "min", "max", "lt", "gt", "lte", "gte", "f_xor", "f_nxor"}


class _OracleDIGENClassifier(BaseEstimator, ClassifierMixin):
    """Exact noiseless DIGEN ground-truth classifier for official Benchmark.evaluate() oracle test."""

    def __init__(self, gt_indiv: str = "X0", tau: float = 0.0) -> None:
        self.gt_indiv = gt_indiv
        self.tau = float(tau)

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        v = eval_digen_gt_raw(self.gt_indiv, np.asarray(X, dtype=np.float64)) - self.tau
        p1 = 1.0 / (1.0 + np.exp(-np.clip(20.0 * v, -50.0, 50.0)))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _DummyConstantClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5, dtype=np.float64)

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_official_digen_evaluate_oracle_and_dummy():
    """Verify unmodified official digen.Benchmark.evaluate() on Oracle vs Dummy classifier."""
    digen_mod = load_official_digen_module(DEFAULT_UPSTREAM_DIR)
    bench = digen_mod.Benchmark()
    ds = "digen8_4426"
    ds_obj = digen_mod.Dataset(ds)
    ds_dir = str((DEFAULT_UPSTREAM_DIR / "datasets" / ds).resolve())
    X, _y = ds_obj.load_dataset(separate_target=True, local_cache_dir=ds_dir)
    gt_indiv = str(ds_obj.get_model())
    spec = compute_digen_gt_spec(gt_indiv, X, int(ds_obj.get_random_state()), n_mc=1000)

    res_oracle = bench.evaluate(
        est=_OracleDIGENClassifier(gt_indiv=gt_indiv, tau=spec["tau_data"]),
        datasets=ds,
        local_cache_dir=ds_dir,
    )
    assert res_oracle[ds]["auroc"] == 1.0
    assert res_oracle[ds]["f1_score"] == 1.0
    assert res_oracle[ds]["auprc"] >= 0.9999

    res_dummy = bench.evaluate(
        est=_DummyConstantClassifier(),
        datasets=ds,
        local_cache_dir=ds_dir,
    )
    assert res_dummy[ds]["auroc"] == 0.5
    assert res_dummy[ds]["f1_score"] == 0.0


def test_digen_gt_oracle_all_40_and_anti_bloat_traps():
    """Verify 40/40 Oracle symbolic_exact PASS, algebraic equivalents PASS, and Anti-Bloat / Dummy FAIL."""
    digen_mod = load_official_digen_module(DEFAULT_UPSTREAM_DIR)
    bench = digen_mod.Benchmark()

    for ds in bench.list_datasets():
        ds_obj = digen_mod.Dataset(ds)
        seed = int(ds_obj.get_random_state())
        gt_indiv = str(ds_obj.get_model())
        X, _y = ds_obj.load_dataset(
            separate_target=True,
            local_cache_dir=str((DEFAULT_UPSTREAM_DIR / "datasets" / ds).resolve()),
        )
        spec = compute_digen_gt_spec(gt_indiv, X, seed, n_mc=1000)
        oracle_eq = f"sigmoid(10.0 * (({gt_indiv}) - ({spec['tau_data']})))"
        assert check_digen_symbolic_exact(
            oracle_eq,
            gt_indiv,
            spec["active_features"],
            spec["tau_data"],
            spec["tau_pop"],
            spec["is_binary_gt"],
        ), f"Oracle symbolic_exact failed on {ds}: {gt_indiv}"

    # Algebraic equivalents that MUST pass pure SymPy boundary equivalence
    pos_cases = [
        ("digen39_5578", "sigmoid((-7.231210534957476) + (14.462421069915 * lt((X7 * X9), (X0 * X4))))"),
        ("digen20_5191", "sigmoid(((14.462421069915003 * lt((X2 * X8), (X8 * (X2 * X8)))) - 7.2312105349574765))"),
        ("digen8_4426", "sigmoid(5.0 * X0 * X2 * X5)"),
        ("digen10_8322", "sigmoid(8.0 * (X0 - X5) * (X2 - X9))"),
        ("digen36_466", "sigmoid(4.0 * f_xor(lt(X5, X3), gt(X6, X8)) - 2.0)"),
        ("digen25_2433", "sigmoid((-7.368323297549721) + (12.547807974562636 * gt((X8 * (X5 * X6)), 0)))"),
        ("digen22_2433", "sigmoid((-(11.598348399910735 * (gt(0, (X3 * X4)) * gt(0, (X3 * X4))))) + 4.16120095886906)"),
        ("digen18_5578", "sigmoid((-(13.818782785898183 * (X1 * X2))) + (32.05582681675225 * ((X1 * X2) * lt(X6, X3))))"),
    ]
    for ds, pred in pos_cases:
        ds_obj = digen_mod.Dataset(ds)
        gt_indiv = str(ds_obj.get_model())
        X, _y = ds_obj.load_dataset(
            separate_target=True,
            local_cache_dir=str((DEFAULT_UPSTREAM_DIR / "datasets" / ds).resolve()),
        )
        spec = compute_digen_gt_spec(gt_indiv, X, int(ds_obj.get_random_state()), n_mc=1000)
        assert check_digen_symbolic_exact(
            pred, gt_indiv, spec["active_features"], spec["tau_data"], spec["tau_pop"], spec["is_binary_gt"]
        ), f"Valid algebraic equivalent rejected for {ds}: {pred}"

    # Anti-bloat & Dummy traps that MUST strictly fail (zero numeric fallback)
    bloated = " + ".join(f"(0.0001 * X0 * X2 * X5 + {i} * 1e-6 * X0)" for i in range(25))
    neg_cases = [
        ("digen8_4426", "sigmoid(5.0 * atan(X0 * X2 * X5))"),  # non-DIGEN transcendental approximation
        ("digen8_4426", "sigmoid(5.0 * cbrt(X0 * X2 * X5))"),  # non-DIGEN fractional power
        ("digen8_4426", "sigmoid(5.0 * X0 * X2 * X5 + 0.001 * X1)"),  # spurious distractor feature
        ("digen8_4426", "sigmoid(5.0 * X0 * X2 * X5 + 1e-5 * X0**3)"),  # non-equivalent polynomial term
        ("digen8_4426", "sigmoid(5.0 * (X0 / (X5 * X2) - 5.0))"),  # wrong decision threshold
        ("digen8_4426", f"sigmoid({bloated})"),  # count_ops > 60 bloat trap
        ("digen36_466", "sigmoid(0.0)"),  # dummy constant
        ("digen36_466", "sigmoid(-4.0 * f_xor(lt(X5, X3), gt(X6, X8)) + 2.0)"),  # inverted sign!
    ]
    for ds, pred in neg_cases:
        ds_obj = digen_mod.Dataset(ds)
        gt_indiv = str(ds_obj.get_model())
        X, _y = ds_obj.load_dataset(
            separate_target=True,
            local_cache_dir=str((DEFAULT_UPSTREAM_DIR / "datasets" / ds).resolve()),
        )
        spec = compute_digen_gt_spec(gt_indiv, X, int(ds_obj.get_random_state()), n_mc=1000)
        assert not check_digen_symbolic_exact(
            pred, gt_indiv, spec["active_features"], spec["tau_data"], spec["tau_pop"], spec["is_binary_gt"]
        ), f"Trap falsely accepted as symbolic_exact for {ds}: {pred}"

    # Active feature extraction check (both X0..X9 and 1-indexed x1..x10)
    assert extract_pred_features("sigmoid(2.0 * X0 * X5 - X2)", DIGEN_FEATURE_NAMES) == {"X0", "X2", "X5"}
    assert extract_pred_features("sigmoid(2.0 * x1 * x6 - x3)", DIGEN_FEATURE_NAMES) == {"X0", "X2", "X5"}


def test_eval_digen_official_collation_and_plots(tmp_path: Path):
    """Verify official 9-method collation and official DIGEN plotting methods via eval_digen_official.py."""
    json_dir = tmp_path / "digen_json"
    json_dir.mkdir(parents=True)
    for ds in ("digen8_4426", "digen10_8322", "digen18_5578"):
        (json_dir / f"{ds}.json").write_text(
            json.dumps(
                {
                    "dataset": ds,
                    "algorithm": "MockTarget_1s",
                    "random_state": int(ds.split("_")[-1]),
                    "operations": DIGEN_OPERATIONS,
                    "auroc": 0.9999,
                    "auprc": 0.9999,
                    "f1_score": 0.9950,
                    "fpr": [0.0, 0.0, 1.0],
                    "tpr": [0.0, 1.0, 1.0],
                    "prec": [1.0, 1.0, 0.5],
                    "rec": [0.0, 1.0, 1.0],
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "report"
    summary = evaluate_official_digen(DEFAULT_UPSTREAM_DIR, [tmp_path], out_dir)
    assert summary["algorithm"] == "MockTarget_1s"
    assert summary["n_datasets"] == 3
    assert (out_dir / "digen_official" / "digen_official_leaderboard.csv").exists()
    assert (out_dir / "digen_official" / "digen_official_per_dataset.csv").exists()
    assert (out_dir / "digen_official" / "digen_official_summary.json").exists()

    lb = pd.read_csv(out_dir / "digen_official" / "digen_official_leaderboard.csv")
    assert len(lb) == 9  # 8 official DIGEN classifiers + MockTarget_1s
    assert lb.iloc[0]["classifier"] == "MockTarget_1s"
    assert lb.iloc[0]["wins_rank1"] == 3

    for fig_name in (
        "digen_official_heatmap.png",
        "digen_official_parallel_coordinates.png",
        "digen_official_roc.png",
        "digen_official_prc.png",
    ):
        fig_p = out_dir / "figs" / fig_name
        assert fig_p.exists() and fig_p.stat().st_size > 1000, f"Missing official DIGEN plot: {fig_name}"


def test_bench_digen_cloudpickle_fresh_worker_safe():
    """Verify eval_digen_dataset unpickles cleanly in a fresh loky worker after load_official_digen_module()."""
    import os
    import subprocess
    import types
    from joblib.externals.loky.cloudpickle_wrapper import dumps

    src = (ROOT / "benchmarks" / "bench_digen.py").read_text(encoding="utf-8")
    src = src.split('if __name__ == "__main__":')[0]
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(ROOT / "benchmarks" / "bench_digen.py")
    prev_main = sys.modules["__main__"]
    sys.modules["__main__"] = fake_main
    try:
        exec(compile(src, fake_main.__file__, "exec"), fake_main.__dict__)
        # Simulate main() loading official upstream/digen BEFORE Parallel(n_jobs>1)
        fake_main.load_official_digen_module(DEFAULT_UPSTREAM_DIR)
        payload = dumps(fake_main.eval_digen_dataset)
    finally:
        sys.modules["__main__"] = prev_main

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    worker_code = (
        "import sys; from joblib.externals.loky.cloudpickle_wrapper import loads; "
        "fn = loads(sys.stdin.buffer.read()); assert callable(fn); print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", worker_code], input=payload, capture_output=True, env=env, timeout=30)
    assert res.returncode == 0, f"Fresh worker cloudpickle load failed:\n{res.stderr.decode('utf-8', 'replace')}"
    assert b"OK" in res.stdout
