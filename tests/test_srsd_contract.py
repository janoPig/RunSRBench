"""Contract tests for SRSD-Feynman pinned upstream NED evaluator, oracle, anti-bloat, and dummy vars."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_srsd import (
    UPSTREAM_SRSD_DIR,
    compute_srsd_ned_and_exact,
    extract_var_names,
)


def test_upstream_srsd_submodule_present():
    assert (UPSTREAM_SRSD_DIR / "eq" / "eval.py").is_file()
    assert (UPSTREAM_SRSD_DIR / "eq" / "conversion.py").is_file()


def test_srsd_oracle_exact_and_ned_zero():
    # Exact Coulomb law with float constants
    ned, exact = compute_srsd_ned_and_exact(
        "8.98755e9 * x0 * x1 / square(x2)",
        "8.98755e9 * x0 * x1 / x2**2",
        n_features=3,
        nmse=1e-14,
    )
    assert ned == 0.0 and exact == 1

    # Symbolic pi vs numeric 2*pi
    ned2, exact2 = compute_srsd_ned_and_exact(
        "6.283185307179586 * x0 / x1",
        "2 * pi * x0 / x1",
        n_features=2,
        nmse=1e-15,
    )
    assert ned2 == 0.0 and exact2 == 1


def test_srsd_anti_bloat_missing_gt_and_dummy_reject():
    # Bloated Taylor polynomial with NMSE = 1e-14 must NOT pass exact_solution.
    bloat = " + ".join(f"{0.01 * k}*x0**{k}" for k in range(1, 25))
    ned, exact = compute_srsd_ned_and_exact(bloat, "exp(x0)", n_features=1, nmse=1e-14)
    assert exact == 0 and ned > 0.5

    # Missing GT string must NEVER fall back to numeric NMSE < 1e-10!
    ned_m, exact_m = compute_srsd_ned_and_exact("2*x0", "", n_features=1, nmse=1e-15)
    assert not np.isfinite(ned_m) and exact_m == 0

    # Dummy constant prediction
    ned_d, exact_d = compute_srsd_ned_and_exact("1.5", "x0*x1 + x2", n_features=3, nmse=1.0)
    assert exact_d == 0 and ned_d > 0.5


def test_srsd_dummy_variable_extraction():
    used = extract_var_names("8.98e9 * x0 * x1 / square(x2) + 0.01 * x4", n_features=5)
    assert used == {"x0", "x1", "x2", "x4"}
    assert "x3" not in used
