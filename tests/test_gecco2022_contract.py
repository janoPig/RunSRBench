"""Contract and integrity tests for GECCO 2022 SRBench Competition (Zenodo 6842176)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.audit import BENCHMARK_AUDIT
from benchmarks.bench_gecco import (
    GECCO2022_ZENODO_URL,
    STAGE0_SEEDS,
    STAGE1_EXACT_FORMULAS,
    STAGE1_SEED,
    STAGE2_DATASETS,
    STAGE2_SEEDS,
    discover_stage0_tasks,
    discover_stage1_tasks,
    discover_stage2_tasks,
    extract_sympy_model_str,
    load_official_evaluation_module,
    load_stage0_dataset,
    load_stage1_dataset,
    load_stage2_dataset,
)
from scripts.eval_gecco2022_notebooks import (
    _patch_cell_for_pandas2,
    _prepare_working_zenodo,
    execute_official_notebook,
    rescore_featureselection_json_dir,
)


# Minimal faithful subset of Zenodo 6842176 `zenodo/postprocessing/evaluation.py` for offline unit tests
_MINIMAL_EVAL_PY = """
import signal
import numpy as np
import sympy as sp
from sklearn.metrics import mean_squared_error

MAXTIME = 10
class SimplifyTimeOutException(Exception):
    pass
def sym_alarm_handler(signum, frame):
    raise SimplifyTimeOutException

def accuracy(est, X, y):
    pred = est.predict(X)
    mse = mean_squared_error(y, pred)
    y_var = np.var(y) or 1e-9
    return np.round(1 - mse / y_var, 3)

def round_floats(ex1, dec=3):
    ex2 = ex1
    for a in sp.preorder_traversal(ex1):
        if isinstance(a, sp.Float):
            ex2 = ex2.subs(a, sp.Integer(0) if abs(a) < 10**(-dec) else round(a, dec))
    return ex2

def get_symbolic_model(pred_model, local_dict=None, simplify=True):
    sp_model = sp.parse_expr(pred_model, local_dict=local_dict)
    if simplify:
        signal.signal(signal.SIGALRM, sym_alarm_handler)
        signal.alarm(MAXTIME)
        try:
            sp_model = sp.simplify(sp_model)
        except Exception:
            pass
        signal.alarm(0)
    return sp_model

def simplicity(pred_model, feature_names=None, simplify=True):
    local_dict = {f: sp.Symbol(f) for f in feature_names}
    sp_model = get_symbolic_model(pred_model, local_dict, simplify)
    num_components = sum(1 for _ in sp.preorder_traversal(sp_model))
    return -np.round(np.log(num_components) / np.log(5), 1)

def symbolic_equivalence(true_model, pred_model, local_dict):
    sp_model = get_symbolic_model(pred_model, local_dict)
    sym_diff = round_floats(true_model - sp_model)
    sym_frac = round_floats(sp_model / true_model)
    diff_const = sym_diff.is_constant(simplify=False)
    frac_const = sym_frac.is_constant(simplify=False)
    if not diff_const and not frac_const:
        sym_diff = sp.simplify(sym_diff)
        diff_const = sym_diff.is_constant()
        sym_frac = sp.simplify(sym_frac)
        frac_const = sym_frac.is_constant()
    return dict(
        equivalent=(str(sp_model) != '0' and (str(sym_diff) == '0' or diff_const or frac_const)),
        sym_diff=str(sym_diff),
        sym_frac=str(sym_frac),
        true_model=str(true_model),
        pred_model=str(sp_model),
    )

def feature_absence_score(pred_model, shouldnt_use, local_dict):
    sp_model = get_symbolic_model(pred_model, local_dict)
    misused = {a for a in sp.preorder_traversal(sp_model) if isinstance(a, sp.Symbol) and a in shouldnt_use}
    return (len(shouldnt_use) - len(misused)) / len(shouldnt_use)

EF_VARS = {f'x{i}': sp.Symbol(f'x{i}') for i in range(5)}
exact_formula_synthetic = {
    'easier': get_symbolic_model('0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1', EF_VARS),
    'easy': get_symbolic_model('0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1 + log(30 * x3**2)', EF_VARS),
    'medium': get_symbolic_model('(0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1) / (1 + 0.2 * (x1**2 + x2**2))', EF_VARS),
    'hard': get_symbolic_model('(5.5 * sin(x1 + x2) + 0.4 * x1 * x2 - 1.5 * x1 + 2.5 * x2 + 1) / (1 + 0.2 * (x1**2 + x2**2))', EF_VARS),
}

def problem_specific_score(problem_name, est, X_test, y_test=None, pred_model=None):
    if 'exact_formula' in problem_name:
        for k in ('easier', 'easy', 'medium', 'hard'):
            if k in problem_name:
                return ('symbolic_equivalence', symbolic_equivalence(exact_formula_synthetic[k], pred_model, EF_VARS))
    if 'featureselection' in problem_name:
        features = [f'x{i+1}' for i in range(X_test.shape[1])]
        irrel = [f for i, f in enumerate(features) if i % 2 != 0]
        return ('feature_absence_score', feature_absence_score(pred_model, sp.symbols(irrel), {f: sp.Symbol(f) for f in features}))
    if 'localopt' in problem_name:
        features = [f'x{i+1}' for i in range(X_test.shape[1])]
        bad = features[5:]
        return ('feature_absence_score', feature_absence_score(pred_model, sp.symbols(bad), {f: sp.Symbol(f) for f in features}))
    if 'extrapolation' in problem_name or 'noise' in problem_name:
        return ('accuracy', accuracy(est, X_test, y_test))
    return None, None
"""


def test_gecco2022_constants_and_audit_tier():
    assert "6842176" in GECCO2022_ZENODO_URL
    assert STAGE0_SEEDS == (24305, 8356, 16130, 24399, 2804)
    assert STAGE1_SEED == 24305
    assert len(STAGE2_SEEDS) == 10 and STAGE2_SEEDS[:5] == STAGE0_SEEDS
    assert len(STAGE2_DATASETS) == 3
    assert BENCHMARK_AUDIT["gecco"].tier == "A"
    assert "6842176" in (BENCHMARK_AUDIT["gecco"].upstream_url or "")


def test_gecco2022_official_evaluator_oracle_anti_bloat_and_dummy(tmp_path: Path):
    zroot = tmp_path / "zenodo"
    (zroot / "postprocessing").mkdir(parents=True)
    (zroot / "postprocessing" / "evaluation.py").write_text(_MINIMAL_EVAL_PY, encoding="utf-8")

    ev = load_official_evaluation_module(zroot)

    # 1. Oracle test: exact Stage 1 GT formulas must score equivalent=True
    for diff, gt_expr in STAGE1_EXACT_FORMULAS.items():
        metric, res = ev.problem_specific_score(
            f"2082_exact_formula_{diff}_data", None, np.zeros((4, 10)), pred_model=gt_expr
        )
        assert metric == "symbolic_equivalence"
        assert res["equivalent"] is True, f"Oracle failed for {diff}: {res}"

    # 2. Anti-bloat trap: Taylor/polynomial approximation with different structure must fail equivalence
    metric, res = ev.problem_specific_score(
        "2082_exact_formula_hard_data",
        None,
        np.zeros((4, 10)),
        pred_model="5.5*(x1 + x2) - 0.9166*(x1 + x2)**3 + 0.4*x1*x2 - 1.5*x1 + 2.5*x2 + 1",
    )
    assert metric == "symbolic_equivalence"
    assert res["equivalent"] is False

    # 3. Dummy baseline: constant mean(y) and exact zero must fail symbolic_equivalence and score R2=0
    for dummy_expr in ("0", "2.5"):
        metric, res = ev.problem_specific_score(
            "2082_exact_formula_easier_data", None, np.zeros((4, 10)), pred_model=dummy_expr
        )
        assert res["equivalent"] is False

    class _DummyMean:
        def predict(self, X):
            return np.full(len(X), 2.5)

    y_te = np.array([1.0, 2.0, 3.0, 4.0])
    m_acc, v_acc = ev.problem_specific_score("2082_extrapolation_easy_data", _DummyMean(), np.zeros((4, 1)), y_test=y_te)
    assert m_acc == "accuracy" and abs(v_acc) < 1e-9

    # 4. Feature selection & localopt absence scores
    m_fs, v_fs_good = ev.problem_specific_score(
        "2082_featureselection_easy_data", None, np.zeros((4, 6)), pred_model="x1 + 2*x3 - x5"
    )
    assert m_fs == "feature_absence_score" and v_fs_good == 1.0
    _, v_fs_bad = ev.problem_specific_score(
        "2082_featureselection_easy_data", None, np.zeros((4, 6)), pred_model="x1 + x2 + x4 + x6"
    )
    assert v_fs_bad == 0.0

    _, v_lo_good = ev.problem_specific_score(
        "2082_localopt_easy_data", None, np.zeros((4, 8)), pred_model="x1*x2 + x5"
    )
    assert v_lo_good == 1.0
    _, v_lo_bad = ev.problem_specific_score(
        "2082_localopt_easy_data", None, np.zeros((4, 8)), pred_model="x1 + x6 + x7 + x8"
    )
    assert v_lo_bad == 0.0


def test_gecco2022_loaders_and_feature_mapping(tmp_path: Path):
    zroot = tmp_path / "zenodo"
    (zroot / "data" / "stage0").mkdir(parents=True)
    (zroot / "data" / "stage1" / "data").mkdir(parents=True)
    (zroot / "data" / "stage2" / "data").mkdir(parents=True)

    # Stage 0 fixture
    df0 = pd.DataFrame({"a.1": np.arange(20, dtype=float), "b": np.arange(20, dtype=float) * 2, "target": np.arange(20, dtype=float)})
    df0.to_csv(zroot / "data" / "stage0" / "mock_pmlb.tsv.gz", sep="\t", index=False, compression="gzip")
    t0 = discover_stage0_tasks(zroot, smoke=False)
    assert len(t0) == 5
    Xtr, Xte, ytr, yte, fnames = load_stage0_dataset(t0[0]["path"], t0[0]["seed"])
    assert fnames == ["a_1", "b"] and len(Xtr) == 15 and len(Xte) == 5

    # Stage 1 fixture (including a seir file that must be excluded to match official stage1.ipynb)
    df1 = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0], "y": [5.0, 6.0]})
    df1.to_csv(zroot / "data" / "stage1" / "data" / "2082_exact_formula_easier_data_train.csv", index=False)
    df1.to_csv(zroot / "data" / "stage1" / "data" / "2082_exact_formula_easier_data_test.csv", index=False)
    df1.to_csv(zroot / "data" / "stage1" / "data" / "1235_seirdS_easy_data_train.csv", index=False)
    t1 = discover_stage1_tasks(zroot, smoke=False)
    assert len(t1) == 1 and t1[0]["dataset"] == "2082_exact_formula_easier_data"
    Xtr1, Xte1, ytr1, yte1, fn1 = load_stage1_dataset(t1[0]["path"])
    assert fn1 == ["x1", "x2"] and Xtr1.shape == (2, 2)

    # Stage 2 fixture
    df2 = pd.DataFrame({"date": ["2021-01-01", "2021-01-02"], "feat.1": [1.0, 2.0], "value_cases": [10.0, 20.0]})
    df2.to_csv(zroot / "data" / "stage2" / "data" / "135_NY_value_cases_14_14_train.csv", index=False)
    df2.to_csv(zroot / "data" / "stage2" / "data" / "135_NY_value_cases_14_14_test.csv", index=False)
    t2 = discover_stage2_tasks(zroot, smoke=False)
    assert len(t2) == 10
    Xtr2, Xte2, ytr2, yte2, fn2, idx_tr, idx_te = load_stage2_dataset(t2[0]["path"])
    assert fn2 == ["feat_1"] and idx_tr == ["2021-01-01", "2021-01-02"]

    # SymPy feature mapping preserves exact dataset names (including SymPy reserved names like I, S, E)
    class _MockModel:
        def format_equation(self, names):
            return f"square({names[0]}) + {names[1]}"

    class _MockEst:
        best_model_ = _MockModel()

    expr_str = extract_sympy_model_str(_MockEst(), ["I", "E"])
    assert expr_str == "E + I**2"


def test_notebook_pandas2_patch_preserves_math():
    s0 = _patch_cell_for_pandas2("stage0.ipynb", 8, "df = df.append(df_missing).reset_index()")
    assert "pd.concat([df, df_missing], ignore_index=True)" in s0
    s0_ipdb = _patch_cell_for_pandas2("stage0.ipynb", 20, "import ipdb\nx = 1")
    assert s0_ipdb.strip().startswith("#") and "import ipdb" not in s0_ipdb
    s1 = _patch_cell_for_pandas2(
        "stage1.ipynb", 12, "display(df_sum.groupby(['task','difficulty','algorithm']).median())"
    )
    assert "numeric_only=True" in s1
    s2 = _patch_cell_for_pandas2("stage2_final_ratings.ipynb", 25, "df_sum.groupby('algorithm').mean()")
    assert "numeric_only=True" in s2


def test_prepare_working_zenodo_excludes_withdrawn_2022_hroch(tmp_path: Path):
    zroot = tmp_path / "zenodo"
    (zroot / "postprocessing").mkdir(parents=True)
    (zroot / "data").mkdir(parents=True)
    (zroot / "results_stage0" / "197_cpu_act" / "HROCH").mkdir(parents=True)
    (zroot / "results_stage0" / "197_cpu_act" / "operon").mkdir(parents=True)
    (zroot / "results_stage0" / "197_cpu_act" / "HROCH" / "197_cpu_act_HROCH_24305.json").write_text("{}", encoding="utf-8")
    (zroot / "results_stage0" / "197_cpu_act" / "operon" / "197_cpu_act_operon_24305.json").write_text("{}", encoding="utf-8")

    # Fresh target results (e.g. HROCH2_1s) must be preserved
    rdir = tmp_path / "target_out"
    (rdir / "results_stage0" / "197_cpu_act" / "HROCH2_1s").mkdir(parents=True)
    (rdir / "results_stage0" / "197_cpu_act" / "HROCH2_1s" / "197_cpu_act_HROCH2_1s_24305.json").write_text("{}", encoding="utf-8")

    zwork = _prepare_working_zenodo(zroot, [rdir], tmp_path / "work")
    jsons = sorted(p.name for p in (zwork / "results_stage0").rglob("*.json"))
    assert "197_cpu_act_HROCH_24305.json" not in jsons
    assert "197_cpu_act_operon_24305.json" in jsons
    assert "197_cpu_act_HROCH2_1s_24305.json" in jsons


def test_rescore_featureselection_json_dir_uses_true_noise_x11_to_x20(tmp_path: Path):
    s1 = tmp_path / "results_stage1"
    (s1 / "2082_featureselection_easy_data" / "perfect").mkdir(parents=True)
    (s1 / "2082_featureselection_easy_data" / "noisy").mkdir(parents=True)
    (s1 / "2082_localopt_easy_data" / "other").mkdir(parents=True)

    p_perf = s1 / "2082_featureselection_easy_data" / "perfect" / "2082_featureselection_easy_data_perfect_24305.json"
    p_noisy = s1 / "2082_featureselection_easy_data" / "noisy" / "2082_featureselection_easy_data_noisy_24305.json"
    p_other = s1 / "2082_localopt_easy_data" / "other" / "2082_localopt_easy_data_other_24305.json"

    p_perf.write_text(
        json.dumps({"symbolic_model": "0.11*x1**3 + 0.91*x2*x3 + 0.68*x4*x5 + 0.26*x6**2*x7 + 0.13*x8*x9*x10", "feature_absence_score": 0.5}),
        encoding="utf-8",
    )
    p_noisy.write_text(
        json.dumps({"symbolic_model": "x1 + x11 + x15 + x20", "feature_absence_score": 0.9}),
        encoding="utf-8",
    )
    p_other.write_text(
        json.dumps({"symbolic_model": "x1 + x6", "feature_absence_score": 0.67}),
        encoding="utf-8",
    )

    n = rescore_featureselection_json_dir(s1)
    assert n == 2
    d_perf = json.loads(p_perf.read_text(encoding="utf-8"))
    d_noisy = json.loads(p_noisy.read_text(encoding="utf-8"))
    d_other = json.loads(p_other.read_text(encoding="utf-8"))
    assert d_perf["feature_absence_score"] == 1.0
    assert d_perf["feature_absence_score_official_buggy"] == 0.5
    assert d_noisy["feature_absence_score"] == 0.7
    assert d_other["feature_absence_score"] == 0.67  # untouched


def test_execute_official_notebook_captures_trailing_expr_execute_result(tmp_path: Path):
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["import pandas as pd\n", "df = pd.DataFrame({'a': [1, 2]})\n", "df\n"],
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_in = tmp_path / "mini.ipynb"
    nb_out = tmp_path / "mini_executed.ipynb"
    nb_in.write_text(json.dumps(nb), encoding="utf-8")

    ns, figs = execute_official_notebook(nb_in, tmp_path, tmp_path / "figs", "mini", nb_out)
    assert figs == [] and "df" in ns
    out_nb = json.loads(nb_out.read_text(encoding="utf-8"))
    outs = out_nb["cells"][0]["outputs"]
    assert any(o.get("output_type") == "execute_result" for o in outs)
    er = next(o for o in outs if o.get("output_type") == "execute_result")
    assert "text/plain" in er["data"] and "text/html" in er["data"]


