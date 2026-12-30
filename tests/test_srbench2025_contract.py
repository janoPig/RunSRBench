"""Contract tests for the faithful SRBench 2.0 (2025) pipeline (upstream/srbench2025)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.audit import get_suite_audit
from benchmarks.bench_srbench2025 import (
    DEFAULT_UPSTREAM_DIR,
    SRBENCH2025_BLACKBOX,
    SRBENCH2025_FIRST_PRINCIPLES,
    SRBENCH_SEEDS_30,
    _SRBench2025TargetAdapter,
    _is_valid_gzip_file,
    _make_algorithm_adapter_module,
    load_official_evaluate_model,
    load_upstream_seeds,
)
from scripts.eval_srbench2025_notebooks import (
    _is_valid_feather,
    collate_and_merge_track,
    load_target_jsons_for_track,
)


def test_srbench2025_upstream_submodule_integrity():
    """Verify pinned upstream/srbench2025 has official scripts, 24 datasets, 30 seeds, and 4 notebooks."""
    assert (DEFAULT_UPSTREAM_DIR / "experiment" / "evaluate_model.py").exists()
    assert (DEFAULT_UPSTREAM_DIR / "experiment" / "seeds.py").exists()
    assert (DEFAULT_UPSTREAM_DIR / "datasets" / "download_data.py").exists()
    assert (DEFAULT_UPSTREAM_DIR / "postprocessing" / "scripts" / "collate_experiments_results.py").exists()

    nb_dir = DEFAULT_UPSTREAM_DIR / "postprocessing" / "notebooks"
    for nb in (
        "perfprof_plots.ipynb",
        "firstprinciples_results.ipynb",
        "blackbox_results.ipynb",
        "statistical_comparisons.ipynb",
    ):
        assert (nb_dir / nb).exists(), f"Missing official notebook: {nb}"

    # Seeds must match upstream experiment/seeds.py verbatim
    assert load_upstream_seeds(DEFAULT_UPSTREAM_DIR) == SRBENCH_SEEDS_30

    # Dataset roster must match upstream datasets/download_data.py verbatim
    dl_src = (DEFAULT_UPSTREAM_DIR / "datasets" / "download_data.py").read_text(encoding="utf-8")
    for ds in SRBENCH2025_BLACKBOX + SRBENCH2025_FIRST_PRINCIPLES:
        assert f"'{ds}'" in dl_src, f"Dataset {ds} missing from upstream download_data.py"

    # Audit metadata must point to upstream/srbench2025
    meta = get_suite_audit("srbench2025")
    assert meta.tier == "A"
    assert meta.upstream_submodule == "upstream/srbench2025"


class _OracleLinear(BaseEstimator, RegressorMixin):
    def __init__(self) -> None:
        self._lr = LinearRegression()
        self.equation_ = "0"

    def fit(self, X, y):
        self._lr.fit(X, y)
        c0, c1 = self._lr.coef_
        b = self._lr.intercept_
        self.equation_ = f"{c0:.6f}*x0 + {c1:.6f}*x1 + {b:.6f}"
        return self

    def predict(self, X):
        return self._lr.predict(X)


class _DummyMean(BaseEstimator, RegressorMixin):
    def __init__(self) -> None:
        self.mean_ = 0.0
        self.equation_ = "0.0"

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        self.equation_ = f"{self.mean_:.6f}"
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=np.float64)


def test_official_evaluate_model_oracle_and_dummy(tmp_path: Path):
    """Verify official evaluate_model.py (scale_x=True, scale_y=True) on Oracle and Dummy models."""
    rng = np.random.default_rng(7)
    n = 120
    a = rng.uniform(-5.0, 5.0, size=n)
    b = rng.uniform(1.0, 10.0, size=n)
    y = 2.5 * a - 1.5 * b + 3.0
    tsv_path = tmp_path / "toy_lin.tsv.gz"
    pd.DataFrame({"alpha_var": a, "beta_var": b, "target": y}).to_csv(
        tsv_path, sep="\t", index=False, compression="gzip"
    )
    assert _is_valid_gzip_file(tsv_path)

    eval_mod = load_official_evaluate_model(DEFAULT_UPSTREAM_DIR)
    alg_mod: ModuleType = _make_algorithm_adapter_module(DEFAULT_UPSTREAM_DIR)

    # 1. Oracle linear model -> R^2 == 1.0, exact SymPy complexity > 1, official JSON written
    oracle = _SRBench2025TargetAdapter(_OracleLinear(), time_limit=1.0, random_state=23654)
    out_oracle = tmp_path / "res_oracle"
    saved_oracle = eval_mod.evaluate_model(
        dataset=tsv_path.resolve().as_posix(),
        results_path=out_oracle.resolve().as_posix(),
        random_state=23654,
        est_name="OracleTest",
        est=oracle,
        model=alg_mod.model,
        algorithm=alg_mod,
        ecotracker=False,
        fit_time_limit=1.0,
        max_train_samples=40000,
        scale_x=True,
        scale_y=True,
        use_dataframe=False,
    )
    j_oracle = json.loads(Path(saved_oracle).read_text(encoding="utf-8"))
    assert j_oracle["dataset"] == "toy_lin"
    assert j_oracle["algorithm"] == "OracleTest"
    assert j_oracle["random_state"] == 23654
    assert j_oracle["r2_test"] > 0.999999
    assert j_oracle["mse_test"] < 1e-10
    assert j_oracle["complexity_function"] == "sympy"
    assert j_oracle["model_size"] > 1
    assert "alpha_var" in j_oracle["symbolic_model"] and "beta_var" in j_oracle["symbolic_model"]

    # 2. Dummy constant model -> R^2 <= 0, model_size == 1
    dummy = _SRBench2025TargetAdapter(_DummyMean(), time_limit=1.0, random_state=23654)
    out_dummy = tmp_path / "res_dummy"
    saved_dummy = eval_mod.evaluate_model(
        dataset=tsv_path.resolve().as_posix(),
        results_path=out_dummy.resolve().as_posix(),
        random_state=23654,
        est_name="DummyTest",
        est=dummy,
        model=alg_mod.model,
        algorithm=alg_mod,
        ecotracker=False,
        fit_time_limit=1.0,
        max_train_samples=40000,
        scale_x=True,
        scale_y=True,
        use_dataframe=False,
    )
    j_dummy = json.loads(Path(saved_dummy).read_text(encoding="utf-8"))
    assert j_dummy["r2_test"] <= 0.05
    assert j_dummy["model_size"] == 1


def test_feather_guard_and_official_collation_merge(tmp_path: Path):
    """Verify Git LFS pointer guard and exact collate_experiments_results.py merge math."""
    lfs_ptr = tmp_path / "ptr.feather"
    lfs_ptr.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 5596634\n",
        encoding="utf-8",
    )
    assert not _is_valid_feather(lfs_ptr)

    # Create mock official feather with 2 competitors across 2 datasets x 2 seeds
    official_rows = []
    for ds in ("1028_SWD", "192_vineyard"):
        for rs in (23654, 15795):
            official_rows.append(
                {
                    "algorithm": "Operon",
                    "dataset": ds,
                    "random_state": rs,
                    "training time (s)": 120.0,
                    "symbolic_model": "x0 + x1",
                    "mse_test": 0.2,
                    "mae_test": 0.3,
                    "r2_test": 0.70,
                    "model_size": 15,
                    "params_str": "{}",
                    "training time (hr)": 120.0 / 3600.0,
                    "symbolic_alg": True,
                    "pre_trained": False,
                    "gp_alg": False,
                    "r2_zero_test": 0.70,
                    "friedman_dataset": False,
                }
            )
            official_rows.append(
                {
                    "algorithm": "Rils-Rols",
                    "dataset": ds,
                    "random_state": rs,
                    "training time (s)": 60.0,
                    "symbolic_model": "x0",
                    "mse_test": 0.3,
                    "mae_test": 0.4,
                    "r2_test": 0.60,
                    "model_size": 10,
                    "params_str": "{}",
                    "training time (hr)": 60.0 / 3600.0,
                    "symbolic_alg": True,
                    "pre_trained": False,
                    "gp_alg": False,
                    "r2_zero_test": 0.60,
                    "friedman_dataset": False,
                }
            )
    off_path = tmp_path / "official.feather"
    pd.DataFrame.from_records(official_rows).to_feather(off_path)
    assert _is_valid_feather(off_path)

    # Create target JSONs that strictly beat both competitors
    j_root = tmp_path / "target_json" / "blackbox" / "1028_SWD"
    j_root.mkdir(parents=True)
    for rs in (23654, 15795):
        (j_root / f"1028_SWD_HROCH2_1s_{rs}.json").write_text(
            json.dumps(
                {
                    "dataset": "1028_SWD",
                    "algorithm": "HROCH2_1s",
                    "random_state": rs,
                    "time_time": 1.0,
                    "model_size": 5,
                    "symbolic_model": "0.5*x0",
                    "r2_test": 0.90,
                    "mse_test": 0.05,
                    "mae_test": 0.10,
                    "params": {"time_limit": 1.0},
                }
            ),
            encoding="utf-8",
        )

    tdf = load_target_jsons_for_track([tmp_path / "target_json"], "blackbox")
    assert len(tdf) == 2
    assert set(tdf["algorithm"]) == {"HROCH2_1s"}

    out_track = tmp_path / "merged"
    merged, df_sum = collate_and_merge_track(off_path, tdf, out_track)
    assert (out_track / "results.feather").exists()
    assert (out_track / "results-summary.csv.gz").exists()
    assert len(merged) == 10
    # HROCH2_1s must rank #1 on 1028_SWD for both r2_test and model_size
    h_row = df_sum[(df_sum["algorithm"] == "HROCH2_1s") & (df_sum["dataset"] == "1028_SWD")].iloc[0]
    assert h_row["r2_test_rank"] == 1.0
    assert h_row["model_size_rank"] == 1.0
    assert h_row["*algorithm*"] == "*HROCH2_1s"
