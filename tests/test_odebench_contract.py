"""Contract tests for ODEBench pinned upstream dataset, LSODA integration, oracle, and blow-up guards."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_odebench import (
    UPSTREAM_ODEBENCH_JSON,
    _estimate_derivatives,
    _integrate_rhs,
    _trajectory_r2,
    load_odebench_systems,
)


def test_odebench_pinned_upstream_63_systems():
    assert UPSTREAM_ODEBENCH_JSON.is_file(), "Expected upstream/odeformer/odeformer/odebench/strogatz_extended.json"
    systems = load_odebench_systems()
    assert len(systems) == 63
    dims = {int(s["dim"]) for s in systems}
    assert dims.issubset({1, 2, 3, 4}) and 1 in dims and 2 in dims


def test_odebench_oracle_and_dummy_and_blowup_guard():
    t = np.linspace(0.0, 4.0, 200)
    # 2D Harmonic oscillator: dx0/dt = x1, dx1/dt = -x0 with x0=[1, 0] -> [cos(t), -sin(t)]
    x_true = np.column_stack([np.cos(t), -np.sin(t)])

    # Oracle exact RHS
    traj_ok, ok = _integrate_rhs(lambda s: np.array([s[1], -s[0]]), t, np.array([1.0, 0.0]))
    assert ok and traj_ok is not None
    r2_oracle = _trajectory_r2(x_true, traj_ok)
    assert r2_oracle > 0.99999

    # Dummy zero RHS (constant trajectory)
    traj_zero, ok_z = _integrate_rhs(lambda s: np.zeros_like(s), t, np.array([1.0, 0.0]))
    assert ok_z and traj_zero is not None
    r2_dummy = _trajectory_r2(x_true, traj_zero)
    assert r2_dummy <= 0.0

    # Divergent blow-up RHS must be safely caught without hanging.
    traj_bad, ok_bad = _integrate_rhs(lambda s: 1e12 * s, t, np.array([1.0, 0.0]), max_wall_s=1.0)
    assert not ok_bad and traj_bad is None
    assert not np.isfinite(_trajectory_r2(x_true, traj_bad))


def test_odebench_derivative_estimation_clean_and_noisy():
    t = np.linspace(0.0, 2.0 * np.pi, 150)
    X = np.sin(t).reshape(-1, 1)
    dX_true = np.cos(t).reshape(-1, 1)

    _, dX_clean = _estimate_derivatives(t, X, noise=0.0)
    assert float(np.max(np.abs(dX_clean - dX_true))) < 0.02

    rng = np.random.default_rng(7)
    X_noisy = X * (1.0 + rng.normal(0.0, 0.05, size=X.shape))
    _, dX_noisy = _estimate_derivatives(t, X_noisy, noise=0.05)
    assert np.all(np.isfinite(dX_noisy))
    assert float(np.corrcoef(dX_noisy.ravel(), dX_true.ravel())[0, 1]) > 0.95
