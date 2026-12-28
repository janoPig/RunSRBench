"""Contract tests for LLM-SRBench upstream metrics, Acc_tau, oracle, and anti-bloat."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_llmsrbench import (
    _UPSTREAM_METRICS_FN,
    _acc_tau,
    check_llmsr_symbolic,
    compute_llmsr_base_metrics,
)


def test_upstream_llmsrbench_metrics_imported_and_exact():
    assert _UPSTREAM_METRICS_FN is not None, "Expected upstream/llm-srbench/bench/pipelines.py to be imported"
    y = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    m_exact = compute_llmsr_base_metrics(y, y)
    assert abs(m_exact["nmse"]) < 1e-15
    assert abs(m_exact["r2"] - 1.0) < 1e-15
    assert _acc_tau(y, y, 0.1) == 1
    assert _acc_tau(y, y, 0.001) == 1

    # Dummy constant mean baseline must give NMSE=1, R^2=0, Acc_0.1=0.
    y_mean = np.full_like(y, float(np.mean(y)))
    m_dummy = compute_llmsr_base_metrics(y_mean, y)
    assert abs(m_dummy["nmse"] - 1.0) < 1e-12
    assert abs(m_dummy["r2"]) < 1e-12
    assert _acc_tau(y, y_mean, 0.1) == 0


def test_llmsrbench_oracle_exact_and_proxy_sa():
    # 1. lsr_transform with symbolic pi
    ex, sa = check_llmsr_symbolic(
        "d * omega * sqrt(1 / (d**2 * k**2 + 9.8696044))",
        "d*omega*sqrt(1/(d**2*k**2 + pi**2))",
        ["d", "omega", "k"],
        id_nmse=1e-14,
        ood_nmse=float("nan"),
    )
    assert ex == 1 and sa == 1

    # 2. phys_osc with 1/exp(abs(x)), abs(cbrt(v)), and P(t)/v(t) GT syntax
    ex2, sa2 = check_llmsr_symbolic(
        "-3.049*(x / exp(abs(x))) - 0.1948*(v - v*x**2) - 0.5*sin(v)",
        "-beta*sin(v(t)) - mu*(1 - x(t)**2)*v(t) - omega0**2*x(t)*exp(-Abs(x(t)))",
        ["x", "v"],
        id_nmse=1e-15,
        ood_nmse=1e-15,
    )
    assert sa2 == 1

    # 3. chem_react with 0.1749_t tag and -sin(log(A/(A+A^2))) == +sin(log(A+1))
    ex3, sa3 = check_llmsr_symbolic(
        "-0.174956*square(A) - 0.591324*sin(log(A / (A + square(A))))",
        "-0.17495597007573369*A(t)**2 + 0.17495597007573369_t*sin(log(A(t) + 1))",
        ["A"],
        id_nmse=2e-13,
        ood_nmse=2e-8,
    )
    assert sa3 == 1

    # 4. matsci multi-parameter expanded expression (duplicate linear basis + symbolic exponent M)
    # GT: E_0*epsilon*(-alpha_T*(T - T_0) + 1) - beta*(T - T_0) + epsilon**M*eta*(T - T_0)
    # Expanding GT yields two epsilon terms (E_0*epsilon and E_0*alpha_T*T_0*epsilon) plus epsilon**M;
    # a numeric SR solver combines the linear terms and fits M=3.
    ex4, sa4 = check_llmsr_symbolic(
        "12.4*epsilon - 0.85*T + 3.1 - 0.042*epsilon*T + 0.77*epsilon**3*T - 2.31*epsilon**3",
        "E_0*epsilon*(-alpha_T*(T - T_0) + 1) - beta*(T - T_0) + epsilon**M*eta*(T - T_0)",
        ["epsilon", "T"],
        id_nmse=1e-13,
        ood_nmse=1e-11,
    )
    assert sa4 == 1

    # 5. Global positive-domain algebraic & trigonometric identities in lsr_transform
    ex5, sa5 = check_llmsr_symbolic(
        "-(c * sin(atan(p / (c * m_0))))",
        "-c*p*sqrt(1/(c**2*m_0**2 + p**2))",
        ["c", "p", "m_0"],
        id_nmse=5.7e-15,
        ood_nmse=float("nan"),
        positive_vars={"c", "p", "m_0"},
    )
    assert ex5 == 1 and sa5 == 1

    ex6, sa6 = check_llmsr_symbolic(
        "sqrt((-square(omega_0)) + (4.0000000174 * (E_n / (m * square(x)))))",
        "sqrt(4*E_n/m - omega_0**2*x**2)/x",
        ["E_n", "m", "omega_0", "x"],
        id_nmse=1.0e-14,
        ood_nmse=float("nan"),
        positive_vars={"E_n", "m", "omega_0", "x"},
    )
    assert ex6 == 1 and sa6 == 1

    # Without positive_vars (signed domain where x can be negative), sqrt(a/x^2 - b) != sqrt(a - b*x^2)/x.
    ex6_signed, sa6_signed = check_llmsr_symbolic(
        "sqrt((-square(omega_0)) + (4.0 * (E_n / (m * square(x)))))",
        "sqrt(4*E_n/m - omega_0**2*x**2)/x",
        ["E_n", "m", "omega_0", "x"],
        id_nmse=1.0e-14,
        ood_nmse=float("nan"),
        positive_vars=set(),
    )
    assert ex6_signed == 0 and sa6_signed == 0

    # Strict comparability rule: collinear T=273+500*epsilon elimination in MatSci6 must NOT be credited in SA.
    ex_col, sa_col = check_llmsr_symbolic(
        "27455.345*epsilon - 393691.324*square(epsilon) + 1412430.781*cube(epsilon)",
        "21.698090453033654*epsilon*(-0.05460334940892902*(T - 342.5784399345082) + 1) + epsilon*5.6497230214391285*(T - 342.5784399345082)**2",
        ["epsilon", "T"],
        id_nmse=1.6e-14,
        ood_nmse=1.0e-12,
        positive_vars={"epsilon", "T"},
    )
    assert ex_col == 0 and sa_col == 0


def test_llmsrbench_anti_bloat_and_dummy_reject():
    # Bloated polynomial with NMSE = 1e-14 must NEVER pass exact or SA.
    bloat = " + ".join(f"{0.01 * k}*x**{k}" for k in range(1, 25))
    assert check_llmsr_symbolic(bloat, "exp(x)", ["x"], id_nmse=1e-14, ood_nmse=1e-14) == (0, 0)

    # Compact wrong functional form (Taylor cubic for exp(x)) with tiny ID NMSE must FAIL.
    assert check_llmsr_symbolic("1 + x + 0.5*x**2 + 0.1667*x**3", "exp(x)", ["x"], id_nmse=1e-12, ood_nmse=1e-10) == (0, 0)

    # Fixed numeric exponents in GT must remain strict: x**2 must NOT match x**3.
    assert check_llmsr_symbolic("2.0*x**3", "2.0*x**2", ["x"], id_nmse=1e-12, ood_nmse=1e-12) == (0, 0)

    # Symbolic exponent M in GT must NOT match a variable exponent x**y.
    assert check_llmsr_symbolic("2.0*x**y", "c0*x**M", ["x", "y"], id_nmse=1e-12, ood_nmse=1e-12) == (0, 0)

    # Dummy constant must fail.
    assert check_llmsr_symbolic("0.5", "2*x + 1", ["x"], id_nmse=1.0, ood_nmse=1.0) == (0, 0)
