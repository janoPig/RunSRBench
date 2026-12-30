"""Contract tests for PISR-1330 pinned upstream data, zero-predictor safety, oracle, and anti-bloat."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_pisr import (
    UPSTREAM_PISR_DATA_DIR,
    _check_pisr_structural,
    _dict_to_xy,
    load_pisr_tasks,
)


def test_pisr_pinned_dataset_integrity_and_zero_predictors():
    assert (UPSTREAM_PISR_DATA_DIR / "inputs" / "fit_rank.jsonl.gz").is_file()
    tasks = load_pisr_tasks()
    assert len(tasks) == 1330
    phys978 = [t for t in tasks if t["collection"] == "physical_978"]
    phys797 = [t for t in tasks if t["subset"] == "physics797"]
    nonphys352 = [t for t in tasks if t["collection"] == "cross_domain_352"]
    assert len(phys978) == 978
    assert len(phys797) == 797
    assert len(nonphys352) == 352

    zero_pred = [t for t in tasks if not t["predictors"]]
    assert len(zero_pred) == 4
    for t in zero_pred:
        X_fit, y_fit = _dict_to_xy(t["fit"], t["predictors"], t["target"])
        assert X_fit.shape == (len(y_fit), 0)
        assert len(y_fit) > 0


def test_pisr_oracle_exact_equations_pass():
    # 1. Symbolic pi constant (2*pi)
    assert _check_pisr_structural(
        "6.283185307179586 * ((energy_stored * nu0) / power_loss)",
        "Q",
        ["energy_stored", "nu0", "power_loss"],
        {},
        {"Q", "energy_stored", "nu0", "power_loss"},
        ["Q - 2*pi*energy_stored*nu0/power_loss"],
        nmse_score=1e-31,
    )
    # 2. Symbolic pi**2/240 (Casimir force)
    assert _check_pisr_structural(
        "0.04112335167120565 * ((c * hbar) / square(square(d)))",
        "F",
        ["c", "hbar", "d"],
        {},
        {"F", "c", "hbar", "d"},
        ["F - pi**2*c*hbar/(240*d**4)"],
        nmse_score=1e-31,
    )
    # 3. Positive-domain cube root inversion (A = 512000 / E_GMR^3 vs E_GMR - 80/A**(1/3))
    assert _check_pisr_structural(
        "512000 / cube(E_GMR)",
        "A",
        ["E_GMR"],
        {},
        {"A", "E_GMR"},
        ["E_GMR - 80/A**(1/3)"],
        nmse_score=1e-31,
    )
    # 4. Log/exp power law (exp(2.35*log(M) + log(dN_dM)) vs -A/M**2.35 + dN_dM)
    assert _check_pisr_structural(
        "exp(2.35 * log(M) + 1.0 * log(dN_dM))",
        "A",
        ["M", "dN_dM"],
        {},
        {"A", "M", "dN_dM"},
        ["-A/M**2.35 + dN_dM"],
        nmse_score=1e-31,
    )


def test_pisr_anti_bloat_and_dummy_reject():
    # Bloated polynomial with tiny NMSE must NEVER pass symbolic_exact (no numeric fallback!).
    bloat = " + ".join(f"{0.01 * k}*x**{k}" for k in range(1, 25))
    assert not _check_pisr_structural(
        bloat,
        "y",
        ["x"],
        {},
        {"x", "y"},
        ["y - exp(x)"],
        nmse_score=1e-13,
    )
    # Wrong symbolic form with tiny NMSE must fail.
    assert not _check_pisr_structural(
        "1 + x + 0.5*x**2 + 0.1667*x**3",
        "y",
        ["x"],
        {},
        {"x", "y"},
        ["y - exp(x)"],
        nmse_score=1e-12,
    )
    # Dummy constant prediction on non-constant equation must fail.
    assert not _check_pisr_structural(
        "1.2345",
        "y",
        ["x"],
        {},
        {"x", "y"},
        ["y - 2*x"],
        nmse_score=1.0,
    )
    # Small non-zero perturbation terms must NEVER be rounded away to 0!
    assert not _check_pisr_structural(
        "x + 1e-5*sin(x)",
        "y",
        ["x"],
        {},
        {"x", "y"},
        ["y - x"],
        nmse_score=1e-11,
    )
    # Exact fractional power (0.2 == 1/5) must pass, and pure symbolic check must be decoupled from nmse_score.
    assert _check_pisr_structural(
        "pow(x, 0.2)",
        "y",
        ["x"],
        {},
        {"x", "y"},
        ["y - x**(1/5)"],
        nmse_score=0.5,
    )
