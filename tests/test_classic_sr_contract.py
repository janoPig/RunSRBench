"""Contract tests for Classic SR benchmark: sampling integrity, oracle, and anti-bloat (no nmse shortcut)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_classic_sr import (
    CLASSIC_PROBLEMS,
    check_symbolic_exact,
    sample_problem,
)


def test_classic_sr_all_problems_sample_cleanly():
    assert len(CLASSIC_PROBLEMS) == 57
    for prob in CLASSIC_PROBLEMS:
        X_tr, y_tr, X_te, y_te = sample_problem(prob, seed=42)
        assert X_tr.shape == (prob.n_train, prob.n_vars)
        assert X_te.shape == (prob.n_test, prob.n_vars)
        assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(y_tr))
        assert np.all(np.isfinite(X_te)) and np.all(np.isfinite(y_te))
        assert float(np.var(y_tr)) > 0.0


def test_classic_sr_oracle_passes():
    assert check_symbolic_exact("x0*(x0**2 + x0 + 1)", "x0**3 + x0**2 + x0", n_vars=1, nmse=1e-14)
    assert check_symbolic_exact("2.00001*sin(x0)*cos(x1)", "2*sin(x0)*cos(x1)", n_vars=2, nmse=1e-12)
    # Exact rational powers and positive-domain identities must not be false negatives.
    assert check_symbolic_exact("pow(x0, 0.2)", "x0**(1/5)", n_vars=1, nmse=1e-14, positive_vars={0})
    assert check_symbolic_exact("pow(x0, 0.4)", "x0**(2/5)", n_vars=1, nmse=1e-14, positive_vars={0})
    assert check_symbolic_exact("exp(x1*log(x0))", "x0**x1", n_vars=2, nmse=1e-14, positive_vars={0, 1})


def test_classic_sr_anti_bloat_and_dummy_reject():
    # Regression guard: nmse < 1e-10 must NOT bypass SymPy equivalence!
    bloat = " + ".join(f"{0.01 * k}*x0**{k}" for k in range(1, 25))
    assert not check_symbolic_exact(bloat, "exp(-x0**2)", n_vars=1, nmse=1e-14)
    assert not check_symbolic_exact("1 - x0**2 + 0.5*x0**4", "exp(-x0**2)", n_vars=1, nmse=1e-12)
    assert not check_symbolic_exact("0.5", "x0**3 + x0**2 + x0", n_vars=1, nmse=1.0)
    # Regression guard: small non-zero perturbation terms must NEVER be rounded away to 0!
    assert not check_symbolic_exact("x0 + 1e-5*sin(x0)", "x0", n_vars=1, nmse=1e-12)
    assert not check_symbolic_exact("x0 + 5e-5*sin(x0)", "x0", n_vars=1, nmse=1e-10)
    # exp(x1*log(x0)) must NOT pass when x0 is not guaranteed positive.
    assert not check_symbolic_exact("exp(x1*log(x0))", "x0**x1", n_vars=2, nmse=1e-14, positive_vars=set())
