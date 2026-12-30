# Benchmark Audit & Transparency Ledger

This document is the **single source of truth** for the verification status, upstream provenance, and every single documented adaptation/patch of all 17 benchmark suites in `RunSRBench`.

> **Core Principle**: Run original upstream benchmark code and datasets from pinned git submodules under `upstream/` wherever available. Any modification — limited strictly to bugfixes, leakage removal, parallel CI sharding, or estimator integration — is documented below with rationale and enforced by automated contract tests in `tests/`.

---

## Verification Tier Summary (All 17 Suites)

| Suite | Audit Tier | Upstream Source / Pinned Submodule | Official Code / Data Used | Contract Tests |
|---|---|---|---|---|
| **SRBench 2021** | **Tier A** | [`upstream/srbench`](upstream/srbench) (`janoPig/srbench@git_workflow`) | Original `analyze.py`, `evaluate_model.py`, `assess_symbolic_model.py`, `collate_*.py` | `tests/test_srbench_contract.py` |
| **PISR-1330** | **Tier A** | [`upstream/pisr`](upstream/pisr) (`ChenxiHeCam/Physics_Informed_Symbolic_Regression`) | Pinned `benchmarks/pisr-1330/*.jsonl.gz`, blind `fit`/`rank`/`score`, unblended SymPy exact | `tests/test_pisr_contract.py` |
| **ODEBench** | **Tier A** | [`upstream/odeformer`](upstream/odeformer) (`sdascoli/odeformer`) | Pinned `odebench/strogatz_extended.json` (63 ODEs), LSODA re-integration, SINDy baseline | `tests/test_odebench_contract.py` |
| **SRSD-Feynman** | **Tier A** | [`upstream/srsd-benchmark`](upstream/srsd-benchmark) (`omron-sinicx/srsd-benchmark`) | Official `sympy2zss_module` + `compute_distance` (NED), HF splits, unblended SymPy exact | `tests/test_srsd_contract.py` |
| **SRBench 2.0 (2025)** | **Tier A** | [`upstream/srbench2025`](upstream/srbench2025) (`cavalab/srbench@srbench_2025`) | Official `evaluate_model.py`, 25-method Git LFS `.feather` results, & 4 official notebooks | `tests/test_srbench2025_contract.py` |
| **Classic SR** | **Tier A** | Canonical DSR / uDSR / GP suite | 57 equations, 10 seeds, strict unblended SymPy exact (`nmse<1e-10` shortcut removed) | `tests/test_classic_sr_contract.py` |
| **APOFront** | **Tier A** | `fongks/APOFront` (`APO_MoreMetricsWithCode.zip`) | Official APO-8 ceilings at `L=1..31` + 75/25 OOS split (seed 11284) | `tests/test_tabular_and_domain_contracts.py` |
| **OpenML-CTR23** | **Tier B** | OpenML Study 353 | Official 35 datasets, uniform 10-fold CV (note: Study 353 uses heterogeneous task splits), matched in-run Ridge/RF/HistGB | `tests/test_tabular_and_domain_contracts.py` |
| **DIGEN** | **Tier A** | [`upstream/digen`](upstream/digen) (`EpistasisLab/digen`) | Official `digen.Benchmark.evaluate()`, 40 datasets, 8 tuned `chartsdata.pkl` baselines, official plots, matching DIGEN ops, unblended GT evaluation | `tests/test_digen_contract.py` |
| **PMLB Classification** | **Tier A** | `EpistasisLab/pmlb` v1.0 | Curated binary & multiclass PMLB, stratified 75/25 splits, in-run LogReg/RF/HistGB | `tests/test_tabular_and_domain_contracts.py` |
| **LLM-SRBench** | **Tier B** | [`upstream/llm-srbench`](upstream/llm-srbench) (`deep-symbolic-mathematics/llm-srbench`) | Official `compute_output_base_metrics` + `Acc_tau` + deterministic `SymPy-SA (proxy)` + upstream JSONL export | `tests/test_llmsrbench_contract.py` |
| **GECCO 2022 Comp.** | **Tier A** | Zenodo `6842176` (`srbench_competition_results.zip`) | Official Stage 0/1/2 datasets, `evaluation.py`, 2022 competitor JSONs, `stage0/1/2` notebooks | `tests/test_gecco2022_contract.py` |
| **Scientific Papers** | **Tier B** | 9 peer-reviewed dataset repos | Published/OOD splits + documented train-only top-32 screening for wide omics (`P>64`) | `tests/test_tabular_and_domain_contracts.py` |
| **Clinical Survival** | **Tier B** | Rdatasets `survival` + synthetic Cox | Leakage-free in-fold imputation, Harrell's C-index; baselines use `-log(time)` surrogate | `tests/test_tabular_and_domain_contracts.py` |
| **Boolean & Fuzzy** | **Tier B** | UCI MONK 1–3 + synthetic logic | Official MONK splits (leakage-free train-fit OHE) + 4 synthetic boolean circuits | `tests/test_tabular_and_domain_contracts.py` |
| **Function Approx** | **Tier B** | Internal hardware benchmark | 10 elementary functions × 2 op-weight profiles under $L_\infty$ `max_error` | `tests/test_tabular_and_domain_contracts.py` |
| **Nonlinear Dependence** | **Tier B** | Internal screening benchmark | 8 patterns + high-dim screening (`psi_W`, `xicor` vs Pearson/Spearman/MI) | `tests/test_tabular_and_domain_contracts.py` |

*(Any unregistered suite automatically defaults to **Tier C — Draft / Unaudited** with a warning banner in `BENCHMARK_REPORT.md`.)*

---

## Global Audit Fixes Applied Across All Suites

1. **Zero equation truncation**: Removed all `[:200]` / `[:240]` slices across every benchmark runner so `data/*.csv` and `audit_samples.md` always preserve full equations for independent verification.
2. **Zero blended symbolic/numeric metrics**:
   - `bench_pisr.py`: Removed `nmse_score < 1e-10` fallback from `structural_recovery`; strictly reports `numerical_recovery`, `exact_numeric`, `symbolic_exact`, and `joint_recovery = numerical_recovery & symbolic_exact`.
   - `bench_classic_sr.py`: Removed `if nmse < 1e-10: return True` shortcut from `check_symbolic_exact`; `nmse_1e10` is reported separately and `exact_recovery` requires pure SymPy equivalence (`count_ops <= 60`).
   - `bench_srsd.py`: Removed `nmse < 1e-10` fallback when `gt_str` is missing; requires pure SymPy equivalence or NED == 0 (`count_ops <= 60`).
   - `bench_llmsrbench.py`: Removed `tight_num` bloat inflation; explicitly labels `SymPy-SA (proxy)` and exports upstream-compatible `results.jsonl`.
3. **Zero train/test preprocessing or metric leakage**:
   - `benchmarks/common.py`: Removed `np.nanmean(yt)` (test-target mean!) fallback from `regression_metrics`; non-finite predictions fall back strictly to `y_train_mean` when provided (while recording `nonfinite_preds > 0`), or yield `r2=nan` / `inf` errors when no train mean is given.
   - `bench_survival.py`: Moved median imputation from full-table load to strictly inside `X_tr` -> `X_te` after `train_test_split`.
   - `bench_boolean.py`: Replaced train+test `pd.concat` + `get_dummies` on UCI MONK with `OneHotEncoder(handle_unknown="ignore")` fitted strictly on `X_tr_df`.
   - `bench_openml_ctr23.py`: Verified in-fold `ColumnTransformer` imputation + ordinal encoding (`tests/test_tabular_and_domain_contracts.py`).
4. **Strict, balanced SymPy evaluators (`bench_classic_sr.py`, `bench_pisr.py`)**:
   - Fixed false positive where `nearest == 0` snapped small non-zero coefficients (`1e-5*sin(x)`) to `0`: only floats `< 1e-12` are zeroed, and integer/rational snapping applies strictly to non-zero targets (`p != 0`).
   - Fixed false negatives for exact fractional powers (`pow(x, 0.2) == x**(1/5)`, `pow(x, 0.4) == x**(2/5)`) and positive-domain identities (`exp(y*log(x)) == x**y` when domain `x > 0`).
   - Decoupled PISR `structural_recovery` from `nmse <= 1e-3` so `structural_recovery` and `joint_recovery` are genuinely independent; transparently labeled PISR `Numerical (R²>0.99)` as 1:1 comparable and `SymPy Exact` as a stricter deterministic proxy.
5. **Dynamic runtime audit & exact target SHA provenance (`audit.py`, `install_target_repo.sh`)**:
   - Every worker shard automatically stamps the exact 40-char `target_commit` SHA (from `<venv>/target_meta.json`).
   - `audit.py` dynamically verifies run completeness (`COMPLETE` vs `PARTIAL / SMOKE`), baseline seed/fold parity (`PARITY MISMATCH` warning), target SHA consistency (`MIXED TARGET SHAs` warning), and catastrophic prediction instability (`Catastrophic (R²<-1)` and `Min Raw R²`).
6. **Parallel GitHub Actions CI sharding**: Every suite supports `--shard` / `--num-shards` for deterministic parallel execution across runners with 1 CPU thread per estimator (`OMP_NUM_THREADS=1`, `num_threads=1`).

---

## Detailed Per-Suite Audit Notes (Pinned Upstream Submodules & Adaptations)

### 1. SRBench 2021 (`upstream/srbench`) — **Tier A**
- Runs unmodified `experiment/analyze.py`, `evaluate_model.py`, `assess_symbolic_model.py`, and `postprocessing/collate_*.py` from `janoPig/srbench@git_workflow` (fork of `cavalab/srbench`).
- **4 documented patches** in `scripts/prepare_srbench.py` (contract-tested in `tests/test_srbench_contract.py`):
  1. `install_methods` + `patch_collate_blackbox`: registers `HROCH2_<time_limit>.py`.
  2. `patch_analyze_noise_check`: fixes target/feature noise JSON filename check in `analyze.py`.
  3. `patch_analyze_local_runner`: uses `sys.executable` and propagates non-zero exit codes.
  4. `patch_assess_alarm_cleanup`: cancels `signal.alarm(0)` in `finally:` so SymPy timeouts don't kill JSON save.

### 2. PISR-1330 (`upstream/pisr`) — **Tier A**
- Reads pinned `upstream/pisr/benchmarks/pisr-1330/{inputs,assessment}/*.jsonl.gz` (1,330 tasks: 978 physical incl. 797 `physics797`, + 352 cross-domain).
- **Documented adaptations**:
  1. Zero-predictor bugfix in `_dict_to_xy` for the 4 official constant-law tasks (`predictors == []`).
  2. Blind `rank`-split tie-break (`1e-12 * var_rank`) preferring simpler AST among numerically exact Pareto models.
  3. Domain-aware SymPy checker (`pi`/`E` numeric constant evaluation, `positive=True` on strictly positive variables, `count_ops <= 60`, zero numeric fallback).

### 3. ODEBench (`upstream/odeformer`) — **Tier A**
- Reads pinned `upstream/odeformer/odeformer/odebench/strogatz_extended.json` (63 ODEs, 1D–4D, 2 ICs, $\sigma \in \{0.0, 0.05\}$).
- **Documented adaptations**: LSODA integration wall-clock (`2s`) and blow-up (`1e4 * scale`) safety guards preventing hung workers; Savitzky-Golay derivative smoothing on noisy trajectories; in-run `SINDy_Poly3` baseline.

### 4. SRSD-Feynman (`upstream/srsd-benchmark`) — **Tier A**
- Imports official `sympy2zss_module` and `compute_distance` from `upstream/srsd-benchmark/eq/{conversion,eval}.py` for Normalized Edit Distance (NED) when `zss` is installed (with matching pure-Python Zhang-Shasha fallback).
- **Documented adaptations**: Subsampling `max_train = 2000` (from 8,000 train rows) for fast CI budgets (configurable via `--max-train`); strict SymPy exactness (`count_ops <= 60`, no numeric fallback).

### 5. LLM-SRBench (`upstream/llm-srbench`) — **Tier B**
- Imports and executes official `compute_output_base_metrics` from `upstream/llm-srbench/bench/pipelines.py`, computes exact pointwise $\mathrm{Acc}_\tau$ ($\tau \in \{0.1, 0.01, 0.001\}$), and exports upstream-compatible `results.jsonl`.
- **Why Tier B**: Original paper uses a paid GPT-4o LLM-as-a-Judge for SA; our offline `SymPy-SA (proxy)` is a deterministic constant-skeletonized SymPy proxy (`count_ops <= 60`, OOD-consistent).
- **Documented adaptations**: Direct HDF5+Parquet loader (avoids upstream `BaseSynthDataModule` `Problem`/`SynProblem` bug and `datasets` dependency); GT cleaning (`P(t)`, `0.911_s`, built-in symbol collision guard); domain-consistent `positive=True` assumptions for features strictly `> 0` across train/ID/OOD (enabling exact positive-domain identities such as `sqrt(a/x^2 - b) == sqrt(a - b*x^2)/x` and `sin(atan(p/(c*m_0))) == p/sqrt(c^2*m_0^2 + p^2)`); algebraic normalizations (`1/exp(u) -> exp(-u)`, `Abs(u**r) -> Abs(u)**r`, `log`/`pow`, collapsing duplicate linear basis terms after parameter-symbol skeletonization, and matching concrete numeric exponents against symbolic GT exponent parameters `eps**M` while keeping fixed GT exponents strict).
- **Dataset identifiability note (`lsr_synth_matsci`)**: In official `nnheui/llm-srbench`, `lsr_synth_matsci` features satisfy exact affine collinearity `T = 273 + 500*epsilon` across train, ID test, and OOD test. Purely numerical SR without text priors eliminates `T` into simpler exact expressions in `epsilon` (achieving 100% OOD `Acc_0.1`); headline `SymPy-SA (proxy)` intentionally does **not** substitute `T = 273 + 500*epsilon` so scores remain strictly comparable to the official GPT-4o judge and published non-LLM baselines.

### 6. GECCO 2022 SRBench Competition (Zenodo `6842176`) — **Tier A**
- Downloads official `srbench_competition_results.zip` from `https://zenodo.org/records/6842176` (DOI: `10.5281/zenodo.6842176`), which bundles all Stage 0 (20 PMLB × 5 seeds), Stage 1 (170 non-SEIR synthetic tasks across `exact_formula`, `extrapolation`, `featureselection`, `localopt`, `noise`), and Stage 2 (3 NY COVID-19 14-day forecasting tasks × 10 seeds) datasets, official `postprocessing/evaluation.py`, all 2022 competitors' JSON results, and the official evaluation notebooks (`stage0.ipynb`, `stage1.ipynb`, `stage2_final_ratings.ipynb`).
- `benchmarks/bench_gecco.py` fits the target estimator on the exact official splits and seeds, evaluates models via `zenodo/postprocessing/evaluation.py`, and writes official Zenodo-compatible JSON result trees (`results_stage{0,1,2}/<dataset>/<alg>/<dataset>_<alg>_<seed>.json`).
- `scripts/eval_gecco2022_notebooks.py` merges target JSONs with all 2022 competitors into an isolated working copy and executes the official Zenodo notebooks (`stage0.ipynb`, `stage1.ipynb`, `stage2_final_ratings.ipynb`), archiving the executed `.ipynb` files, figures, and extracted leaderboards.
- **Documented compatibility shims** (strictly non-mathematical; zero changes to metrics or ranking formulas):
  1. **Pandas 2.0 compatibility** in `stage0.ipynb`, `stage1.ipynb`, `stage2_final_ratings.ipynb`: `numeric_only=True` on `.mean()`/`.median()` over mixed-type frames, `.transform()` instead of `.apply()` on per-group `rank()`/normalization (avoiding MultiIndex insertion error), `pd.concat` instead of removed `DataFrame.append`, and skipping unused interactive `import ipdb` cell 20 in `stage0.ipynb`.
  2. **Windows `SIGALRM` guard**: no-op on Linux CI; avoids `AttributeError` on Windows where POSIX `signal.SIGALRM` is absent in `evaluation.py`.
  3. **Stage 2 optional (default `stages: "0,1"`)**: Because Dr. Majumder's 2022 subjective human expert ratings exist only for the 9 original 2022 entries (never fabricated for new methods), default CI runs evaluate objective Stages 0 and 1; Stage 2 remains optionally selectable via `--stages 0,1,2`.
  4. **Withdrawn 2022 `HROCH` baseline**: Legacy `HROCH` entries in Zenodo `results_stage0/` are excluded when assembling the Stage 0 comparison directory because `HROCH` officially withdrew from GECCO 2022 due to an organizer evaluation bug (and is already absent from Zenodo `results_stage1/` and `results_stage2/`).
  5. **Verified `featureselection` evaluator bugfix (uniform re-scoring of ALL competitors)**: In Zenodo `6842176`, all `*_featureselection_*` CSVs were generated from `y = 0.11*x1^3 + 0.91*x2*x3 + 0.68*x4*x5 + 0.26*x6^2*x7 + 0.13*x8*x9*x10 + noise` (contiguous `x1..x10` true, test $R^2 = 0.9732$; `x11..x20` noise), whereas original `evaluation.py` erroneously marked odd-indexed `x2, x4, x6, x8, x10, ...` as irrelevant (which has $R^2 = -0.7480$ and caps any exact model at `feature_absence_score = 0.50`). `eval_gecco2022_notebooks.py` executes and reports **both** the unmodified official `stage1.ipynb` (`stage1_executed.ipynb`) and a bug-fixed pass (`stage1_bugfixed_executed.ipynb`) in which **every** competitor's Zenodo JSON (`symbolic_model`) is uniformly re-scored against the verified noise features `x11..x20`.

### 7. SRBench 2.0 (2025, `upstream/srbench2025`) — **Tier A**
- Pinned official git submodule `upstream/srbench2025` (`cavalab/srbench@srbench_2025`, SHA `dc3f6daa93bf10955df8775256a6f8644f38fd93`), cloned with `GIT_LFS_SKIP_SMUDGE=1`; the two official competitor result files (`results/black-box-tuning/results.feather` and `results/first-principles-tuning/results.feather`, covering 25 SR methods × 30 seeds) are fetched by exact pinned commit SHA from GitHub LFS and verified to be valid Arrow Feather files (never LFS pointers).
- `benchmarks/bench_srbench2025.py` invokes **official `upstream/srbench2025/experiment/evaluate_model.py`** directly on the exact 24 PMLB datasets (12 Black-Box + 12 First-Principles) and official `SEEDS[:30]` with the exact published flags from `upstream/srbench2025/docs/user_guide.md`: `75/25` split, `max_train_samples=40000`, `scale_x=True`, `scale_y=True`, official SymPy `model_size` (`symbolic_utils.complexity`) and `simplicity` (`metrics/evaluation.py`), writing official JSON result trees.
- `scripts/eval_srbench2025_notebooks.py` collates target JSONs with the exact schema and ranking logic of `postprocessing/scripts/collate_experiments_results.py`, merges them with the official 25-method `.feather` files, and headlessly executes all 4 official SRBench 2.0 postprocessing notebooks (`perfprof_plots.ipynb`, `firstprinciples_results.ipynb`, `blackbox_results.ipynb`, `statistical_comparisons.ipynb`), archiving executed `.ipynb` files, PNG figures, and extracted AUC / Pareto / Friedman / Wilcoxon leaderboards.
- **Documented compatibility shims** (strictly non-mathematical; zero changes to any split, metric, AUC, Pareto, or statistical formula):
  1. **Optional `eco2ai` stub**: `evaluate_model.py` imports `eco2ai` at top level even when `ecotracker=False`; a no-op stub is injected only when `eco2ai` is absent.
  2. **`SIGALRM` safety & leak fix**: casts `int(math.ceil(MAXTIME)) + 600` for fractional budgets (`0.5s`), adds missing `finally: signal.alarm(0)` after `sp.simplify` in `metrics/evaluation.py` (preventing leaked alarms), and guards `SIGALRM` on Windows/non-main threads.
  3. **POSIX path formatting for `dataset`**: passes `tsv_path.as_posix()` so upstream `dataset.split('/')[-1].split('.')[0]` parses clean dataset names on Windows as well as Linux.
  4. **Pandas 2.x / Seaborn 0.13 / Matplotlib 3.9 notebook shims** in `scripts/eval_srbench2025_notebooks.py`: `numeric_only=True` on `.median()`/`.agg()`, `.transform()` instead of `.apply()` on per-group rank/norm, `pd.concat` instead of removed `DataFrame.append`, `pivot(index=...)`, Seaborn 0.13 `palette=`/`linestyle='none'`/`errorbar=`/`marker='o'`, Matplotlib 3.9 `legend_handles`, optional `textalloc`/`scikit_posthocs` guards, pointing `blackbox_results.ipynb` to committed `black-box-tuning/`, and skipping the unfinished upstream draft cell 12 in `statistical_comparisons.ipynb` (which references undefined `criteria`/`args.agg`).

### 8. DIGEN (`upstream/digen`) — **Tier A**
- Pinned official git submodule `upstream/digen` (`EpistasisLab/digen@main`, SHA `ce69e7eb5b8bb2d7403b123dd96c974568003001`), bundling all 40 official `.tsv` datasets (`datasets/digen*/digen*.tsv`), ground-truth HIBACHI formulas (`digen/stats.csv`), official 8-method tuned results (`digen/chartsdata.pkl`), and official evaluation/visualization code (`digen/benchmark.py`, `digen/dataset.py`).
- `benchmarks/bench_digen.py` executes **official `digen.Benchmark.evaluate()`** directly on all 40 datasets using each dataset's official `random_state` (`Dataset(name).get_random_state()`) stratified 80/20 split, preserving exact official `auroc`, `auprc`, `f1_score`, and ROC/PRC curves (`digen_json/*.json`).
- **Matching DIGEN operator set for `hroch2`**: DIGEN generates formulas (`docker/generate.py`) using `{add, sub, mul, safeDiv, min, max, lt, gt, le, ge, ne, eq}`. `bench_digen.py` configures `SymbolicClassifier` with the exact corresponding 12 native `hroch2` instructions `add,sub,mul,div,min,max,lt,gt,lte,gte,f_xor,f_nxor` (`div` matches `safeDiv` a.e. on continuous $\mathcal{N}(0,1)$ while preserving denominator sign; `f_xor`/`f_nxor` match `ne`/`eq` identically on `{0, 1}` relational outputs).
- **Unblended Ground-Truth Evaluation** (against official `digen/stats.csv` `indiv`):
  - `gt_agreement` & `gt_auroc`: evaluated on 10,000 unseen $\mathcal{N}(0, I_{10})$ Monte Carlo draws against the noiseless GT formula (free of finite-sample `reclassify` tie-breaking noise).
  - `feature_exact` & `feature_f1`: exact recovery of active GT variables (stripping dead GP introns such as `mul(X4, 0.0)` and `lt(X3, X3)`).
  - `symbolic_exact`: strict pure-SymPy decision-boundary equivalence (`count_ops <= 60`, DIGEN-native operators only, exact active feature match, algebraic even-power sign proof or positive-scale identity; zero numeric fallback).
- `scripts/eval_digen_official.py` collates sharded JSON curve files with all 8 official tuned DIGEN classifiers (`chartsdata.pkl`), computes exact 9-method per-dataset ranks and head-to-head records, and executes official `Benchmark.plot_heatmap`, `plot_parallel_coordinates`, `plot_roc`, and `plot_prc`.
- **Documented compatibility shims** (strictly non-mathematical; zero changes to `Dataset.load_dataset()`, `Benchmark.evaluate()`, splits, or metrics):
  1. **Python 3.13 `importlib.resources` polyfill**: maps removed `read_binary`/`read_text` to `importlib.resources.files(...)`.
  2. **Optional `optuna` stub**: `digen/benchmark.py` imports `optuna` at top level even when only `evaluate()` and plotting are used; stubbed only when `optuna` is absent.
  3. **Pandas 2.x plotting shims**: replaces removed `DataFrame.append` with `pd.concat`, positional `df.pivot('classifier', ...)` with `df.pivot(index='classifier', ...)`, and string-safe classifier label lookup in `plot_prc`.

### 9. Other Audited Suites (`classic_sr`, `apo`, `openml_ctr23`, `pmlb_clf`, `papers`, `survival`, `boolean`, `approx`, `dependence`)
- **Classic SR (Tier A)**: 57 canonical equations, 10 seeds, strict SymPy exactness (`nmse<1e-10` shortcut removed).
- **APOFront (Tier A)**: Official `APO_MoreMetricsWithCode.zip` APO-8 ceilings at `L=1..31` + 75/25 OOS split (seed 11284).
- **OpenML-CTR23 (Tier B)**: Official OpenML Study 353 (35 datasets), leakage-free in-fold preprocessing, uniform 10-fold CV (`random_state=42`) with matched in-run Ridge/RF/HistGB baselines (marked Tier B because Study 353 uses heterogeneous task-specific resampling procedures; raw `Min R²` and `Catastrophic (R²<-1)` are surfaced explicitly).
- **PMLB Clf (Tier A)**: Curated PMLB v1.0 (`p<=100`, `classes<=10`), stratified 75/25 splits, imbalance-aware class weights, in-run LogReg/RF/HistGB.
- **Papers (Tier B)**: 9 peer-reviewed real-world datasets with documented OOD/published splits; train-only top-32 screening applied for wide omics (`P>64`).
- **Survival (Tier B)**: 6 clinical Rdatasets + 2 synthetic nonlinear Cox datasets; leakage-free in-fold median imputation; Harrell's C-index (in-run Ridge/RF baselines use `-log(time)` surrogate rather than lifelines CoxPH).
- **Boolean (Tier B)**: Official UCI MONK 1–3 (leakage-free train-fit OHE) + 4 synthetic boolean circuits; in-run DT/RF baselines.
- **Approx & Dependence (Tier B)**: Internal hardware $L_\infty$ minimax and nonlinear dependence screening suites with contract tests.
