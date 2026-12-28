# Benchmark Audit & Transparency Ledger

This document is the **single source of truth** for the verification status, upstream provenance, and every single documented adaptation/patch of each benchmark suite in `RunSRBench`.

> **Core Principle**: Run original upstream benchmark code and datasets from pinned git submodules under `upstream/`. Any modification — limited strictly to bugfixes, parallel CI sharding, or estimator integration — must be explicitly documented below with rationale and covered by automated contract tests in `tests/`.

---

## Verification Tier Summary

| Suite | Audit Tier | Upstream Repository (Pinned Submodule) | Official Code / Data Used | Contract Tests |
|---|---|---|---|---|
| **SRBench 2021** | **Tier A** (Verified Faithful) | [`upstream/srbench`](upstream/srbench) (`janoPig/srbench@git_workflow`, fork of `cavalab/srbench`) | Original `analyze.py`, `evaluate_model.py`, `assess_symbolic_model.py`, `collate_*.py` | `tests/test_srbench_contract.py` |
| **PISR-1330** | **Tier A** (Verified Faithful) | [`upstream/pisr`](upstream/pisr) (`ChenxiHeCam/Physics_Informed_Symbolic_Regression`) | Pinned `benchmarks/pisr-1330/{inputs,assessment}/*.jsonl.gz`, blind `fit`/`rank`/`score` protocol, strict SymPy `F(y,x)=0` | `tests/test_pisr_contract.py` |
| **LLM-SRBench** | **Tier B** (Verified Numeric + Proxy Symbolic) | [`upstream/llm-srbench`](upstream/llm-srbench) (`deep-symbolic-mathematics/llm-srbench`) | Official `compute_output_base_metrics` (`bench/pipelines.py`) + official HDF5/parquet splits + official `Acc_tau`; deterministic `SymPy-SA (proxy)` + upstream-format `results.jsonl` export | `tests/test_llmsrbench_contract.py` |
| **SRBench 2.0 (2025)** | **Tier C** (Draft / Unaudited) | — *(not yet pinned)* | Custom runner (`bench_srbench2025.py`) | Pending |
| **ODEBench** | **Tier C** (Draft / Unaudited) | — *(not yet pinned)* | Custom runner (`bench_odebench.py`) | Pending |
| **SRSD-Feynman** | **Tier C** (Draft / Unaudited) | — *(not yet pinned)* | Custom runner (`bench_srsd.py`) | Pending |
| **APOFront** | **Tier C** (Draft / Unaudited) | — *(not yet pinned)* | Custom runner (`bench_apo.py`) | Pending |
| **Classic SR** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_classic_sr.py`) | Pending |
| **SRBench++ / GECCO** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_gecco.py`) | Pending |
| **OpenML-CTR23** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_openml_ctr23.py`) | Pending |
| **DIGEN** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_digen.py`) | Pending |
| **PMLB Classification** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_pmlb_clf.py`) | Pending |
| **Scientific Papers** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_papers.py`) | Pending |
| **Clinical Survival** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_survival.py`) | Pending |
| **Boolean & Fuzzy** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_boolean.py`) | Pending |
| **Function Approx** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_approx.py`) | Pending |
| **Nonlinear Dependence** | **Tier C** (Draft / Unaudited) | — | Custom runner (`bench_dependence.py`) | Pending |

---

## Detailed Audit Records

### 1. SRBench 2021 — **Tier A (Verified Faithful)**

- **Pinned Submodule**: `upstream/srbench` (`https://github.com/janoPig/srbench.git`, branch `git_workflow`, fork of `cavalab/srbench`).
- **Workflow**: `.github/workflows/sr_bench.yml`
- **What runs untouched from upstream**:
  - `experiment/analyze.py`, `experiment/evaluate_model.py`, `experiment/assess_symbolic_model.py` (exact official SymPy symbolic equivalence & 75/25 splits & SRBench seeds & noise levels `{0, 0.001, 0.01, 0.1}`).
  - `postprocessing/collate_blackbox_results.py`, `postprocessing/collate_groundtruth_results.py`, and official notebooks.
- **Documented necessary patches** (applied programmatically by `scripts/prepare_srbench.py` and verified by `tests/test_srbench_contract.py`):
  1. **Estimator registration (`install_methods`, `patch_collate_blackbox`)**: Installs `methods/HROCH2.py` parameterized by `time_limit` into `experiment/methods/` and appends the method name to `collate_blackbox_results.py`'s symbolic-method list. Does not alter any baseline or metric.
  2. **Target-noise JSON filename bugfix (`patch_analyze_noise_check`)**: Upstream `analyze.py` checked for `<dataset>_<ml>_<seed>.json` even when `--target_noise > 0`, missing `_target-noise<v>.json` during `assess_symbolic_model` re-runs. Fixed to include `_target-noise` / `_feature-noise` suffixes consistently with `evaluate_model.py`.
  3. **Python interpreter & exit-code propagation (`patch_analyze_local_runner`)**: Replaces hardcoded `python` with `sys.executable` (so the CI venv is always used) and logs/propagates non-zero subprocess failures instead of silently ignoring them.
  4. **SIGALRM cleanup bugfix (`patch_assess_alarm_cleanup`)**: Upstream `assess_symbolic_model.py` did not cancel `signal.alarm(...)` in a `finally:` block after SymPy checks, causing occasional `SIGALRM` crashes during JSON save/shutdown.
  5. **Parallel GitHub Actions matrix sharding** (`.github/workflows/sr_bench.yml`): Splits seeds and dataset shards across parallel runners; each run executes identically with 1 CPU thread per estimator and merges the exact per-task JSON files before upstream collation.

---

### 2. PISR-1330 — **Tier A (Verified Faithful)**

- **Pinned Submodule**: `upstream/pisr` (`https://github.com/ChenxiHeCam/Physics_Informed_Symbolic_Regression.git`, `main`).
- **Official Data Used Directly**: `upstream/pisr/benchmarks/pisr-1330/inputs/fit_rank.jsonl.gz`, `assessment/score.jsonl.gz`, `assessment/reference_register.jsonl.gz` (1,330 tasks: 978 physical-source including 797 `physics797`, + 352 `cross_domain_352`).
- **Runner & Workflow**: `benchmarks/bench_pisr.py`, `.github/workflows/bench_pisr.yml`.
- **Protocol & Strict Metric Separation**:
  - Blind splits strictly enforced: fit on `fit` (128 rows), select candidate on `rank` (32 rows), score once on held-out `score` (160 rows), official seeds `[11, 23, 37]`.
  - **No blended metrics**: reports four strictly separate columns:
    - `numerical_recovery`: held-out `score` $R^2 > 0.99$ (constant targets: exact match within $10^{-6}$, matching the PISR manuscript).
    - `exact_numeric`: held-out `score` $\mathrm{NMSE} < 10^{-10}$ (pure numeric exactness).
    - `symbolic_exact`: pure SymPy algebraic residual $F(y=\hat{f}(x), x) \equiv 0$ against `evaluation_reference_variants` with **zero numeric fallback**.
    - `joint_recovery`: `numerical_recovery AND symbolic_exact`.
  - Full untruncated `equation` and `source_expression` are stored in CSV outputs for independent auditing.
- **Documented necessary fixes & adaptations**:
  1. **Zero-predictor constant laws bugfix (`_dict_to_xy`)**: 4 official PISR-1330 tasks (`projectile__maximum_range`, `ideal_gas__stp_molar_volume`, `gps_time_correction_ext2`, `binomial_expansion_first_order`) have `predictors = []`. Handled cleanly as `(n, 0)` arrays without crashing `np.column_stack`.
  2. **Blind `rank` split precision tie-breaking**: Among Pareto-front models already numerically exact on `rank` ($\mathrm{MSE} \le 10^{-12}\cdot\mathrm{Var}(y_{\text{rank}})$), ties prefer the simpler equation (since `pareto_front_` is ordered by ascending complexity). Does not affect any non-exact model.
  3. **SymPy constant/domain normalization (`_eval_symbolic_constants`, `positive_vars`)**: Evaluates symbolic numeric constants (`pi`, `E`, constant irrational powers) without converting variable exponents (`1/2`, `1/3`), snaps floats within $10^{-4}$ of small integers/halves, and assigns `positive=True` only to variables strictly positive on observed data so valid identities like `(512000/E_GMR**3)**(1/3) == 80/E_GMR` and `exp(2.35*log(M)) == M**2.35` simplify cleanly. Verified against anti-bloat contract tests (zero false positives).
  4. **Parallel CI sharding**: `--shard` / `--num-shards` partitions `(task, seed)` pairs deterministically across GitHub runners without altering any task computation.

---

### 3. LLM-SRBench — **Tier B (Verified Official Numeric Metrics + Deterministic SymPy-SA Proxy)**

- **Pinned Submodule**: `upstream/llm-srbench` (`https://github.com/deep-symbolic-mathematics/llm-srbench.git`, `main`).
- **Official Data**: Gated Hugging Face dataset `nnheui/llm-srbench` (`lsr_bench_data.hdf5` + 5 split parquets, 239 total problems across `lsr_transform` and `lsr_synth_*`).
- **Runner & Workflow**: `benchmarks/bench_llmsrbench.py`, `.github/workflows/bench_llmsrbench.yml`.
- **What runs directly from upstream**:
  - Imports and executes `compute_output_base_metrics(y_pred, y)` directly from `upstream/llm-srbench/bench/pipelines.py` (`mse`, `nmse`, `r2`, `kdt`, `mape`, `num_valid_points`).
  - Computes official pointwise $\mathrm{Acc}_\tau$ ($\max_i |(\hat{y}_i - y_i)/y_i| \le \tau$) for $\tau \in \{0.1, 0.01, 0.001\}$.
  - Exports full untruncated equations in CSV **and** a sibling `.jsonl` file matching `upstream/llm-srbench`'s `EvaluationPipeline` schema so any external auditor can run the original paper's GPT-4o LLM-as-a-Judge directly on our artifact.
- **Why Tier B (and NOT Tier A)**:
  - The original LLM-SRBench paper (Shojaee et al., ICML 2025) evaluates Symbolic Accuracy (SA) using a paid **GPT-4o LLM-as-a-Judge** (not included as an offline script in `upstream/llm-srbench`).
  - Our offline `sym_exact` and `sym_acc` (`SymPy-SA (proxy)`) are deterministic SymPy verifiers:
    - `sym_exact`: strict SymPy algebraic equivalence (`simplify(pred - gt) == 0` or ratio $\approx 1$) after 4-sig-digit float rounding under `id_nmse < 1e-6`.
    - `sym_acc` (`SymPy-SA (proxy)`): `sym_exact` or exact constant-skeletonized SymPy AST match (treating non-feature parameter symbols like `beta`, `omega0`, `c0` as free constants) under `id_nmse < 1e-4` and consistent OOD (`ood_nmse < 1e-2`), rejecting bloated formulas (`count_ops > 60`). **Never credits numeric approximations with wrong symbolic form.**
- **Documented necessary fixes & adaptations**:
  1. **Direct HDF5 + Parquet loader**: Upstream `bench/datamodules.py` instantiates `Problem` instead of `SynProblem` in `BaseSynthDataModule` and requires the full `datasets` library. Our loader reads the exact same `lsr_bench_data.hdf5` groups (`/lsr_transform/{name}`, `/lsr_synth/{domain}/{name}`) and parquets directly.
  2. **GT syntax normalization (`_clean_llmsr_gt`)**: Strips `(t)` from state variables (`P(t)`, `A(t)`, `x(t)`, `v(t)`) while preserving math calls (`sin(t)`), strips parameter tags glued to numeric literals in `chem_react` (`0.911238_s -> 0.911238`), and binds all non-math identifiers as SymPy `Symbol`s (preventing built-in collisions with `beta`, `gamma`, `S`, `N`, `I`, `Q`, `E`).
  3. **Exact algebraic normalizations (`_normalize_for_equiv`)**: Normalizes `1/exp(u) -> exp(-u)`, `Abs(u**r) -> Abs(u)**r`, `log`/`pow` identities, and rounds floats before expansion so cancelling terms vanish cleanly. Verified by Oracle + Anti-Bloat tests in `tests/test_llmsrbench_contract.py`.
  4. **Known dataset property (`lsr_synth_matsci`)**: In `nnheui/llm-srbench`'s `matsci` split, `T` and `epsilon` are collinear along tensile test trajectories, so non-equivalent functional forms can achieve `ID/OOD NMSE ~ 1e-14`. Our strict SymPy checker honestly scores these as `SA = 0%` (consistent with published literature).
  5. **Parallel CI sharding**: `--shard` / `--num-shards` partitions the 239 problems deterministically across parallel GitHub Actions runners.
