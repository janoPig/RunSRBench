# RunSRBench

A reproducible, paper-faithful **Symbolic Regression & Tabular ML Benchmark Suite** built for parallel execution on GitHub Actions.

Every benchmark suite runs as its own **standalone reusable workflow** (and can also be launched selectively or all at once via checkboxes in the master orchestrator). All suites follow the **official datasets, random seeds, cross-validation folds, noise regimes, and evaluation metrics** of their original publications, with a single configurable **`time_limit`** per fit task, automated comparison against **in-run baselines** and **published literature tables**, clickable **DOIs / arXiv links**, rendered figures, and GitHub Job Summaries.

---

## Benchmark Suites (17 Workflows)

Each suite can be triggered individually from the **Actions** tab or selected via checkboxes in **Actions → Run All Benchmarks (Orchestrator)** ([`benchmarks.yml`](.github/workflows/benchmarks.yml)).

| Suite | Workflow | Domain & Scope | Official Protocol (Seeds / Folds / Splits) | Primary Metrics | Reference |
|---|---|---|---|---|---|
| **SRBench 2021** | [`sr_bench.yml`](.github/workflows/sr_bench.yml) | 122 PMLB Black-Box + 130 Feynman/Strogatz Ground-Truth | 10 SRBench seeds (`SEEDS[:10]`), 4 noise levels `{0, 0.001, 0.01, 0.1}`, 75/25 split (max 10k train) | $R^2$, SymPy exact recovery, model size | [La Cava et al., NeurIPS 2021](https://arxiv.org/abs/2107.14351) |
| **SRBench 2.0 (2025)** | [`bench_srbench2025.yml`](.github/workflows/bench_srbench2025.yml) | 24 curated PMLB datasets (12 Black-Box + 12 empirical First-Principles) | 30 official SRBench seeds (`SEEDS[:30]`), 75/25 split | Test $R^2$, RMSE, NMSE, AST size | [Aldeia et al., GECCO 2025](https://arxiv.org/abs/2505.03977) |
| **PISR-1330** | [`bench_pisr.yml`](.github/workflows/bench_pisr.yml) | 1,330 tasks: 978 physical-source (797 core physics) + 352 cross-domain | Official blind `fit` (128) / `rank` (32) / `score` (160) splits, official seeds `[11, 23, 37]` (3,990 runs) | Numerical ($R^2 > 0.99$), Structural & Joint recovery | [He & Chen, 2026 (PISR)](https://github.com/ChenxiHeCam/Physics_Informed_Symbolic_Regression) |
| **ODEBench** | [`bench_odebench.yml`](.github/workflows/bench_odebench.yml) | 63 curated ODE dynamical systems (1D–4D) | 2 official initial conditions × clean ($\sigma=0$) & 5% multiplicative noise ($\sigma=0.05$), LSODA re-integration | Trajectory $R^2 > 0.9$ accuracy, $R^2$, LSODA success | [d'Ascoli et al., ICLR 2024](https://arxiv.org/abs/2310.05573) |
| **SRSD-Feynman** | [`bench_srsd.yml`](.github/workflows/bench_srsd.yml) | 120 + 120 (dummy variables) realistic physics equations (Easy / Medium / Hard) | Official fixed train / val / test splits from Hugging Face | **Normalized Edit Distance (NED)**, Exact Solution Rate, $R^2 \ge 0.999$, Zero-Dummy %, Var F1 | [Matsubara et al., DMLR 2024](https://arxiv.org/abs/2206.10540) |
| **LLM-SRBench** | [`bench_llmsrbench.yml`](.github/workflows/bench_llmsrbench.yml) | 239 scientific equation discovery problems (`lsr_transform` + `lsr_synth_*`) | Official fixed train / ID test / OOD test splits | **Acc@0.1** (NMSE < 0.1), ID & OOD NMSE, $R^2$ | [Shojaee et al., ICML 2025](https://arxiv.org/abs/2504.10415) |
| **APOFront** | [`bench_apo.yml`](.github/workflows/bench_apo.yml) | 34 SRBench datasets vs Absolute Pareto-Optimal (`APO-8`) ceiling | `L = 1..31` Pareto front + 75/25 OOS split (SRBench seed `11284`), `apo` & `default` op sets | Pareto $R^2$ gap vs APO-8 ceiling, OOS $R^2$ | [Fong & Motani, ICML 2025](https://proceedings.mlr.press/v267/fong25b.html) |
| **Classic SR** | [`bench_classic_sr.yml`](.github/workflows/bench_classic_sr.yml) | 55 canonical equations (Nguyen, Nguyen-c, Livermore, Constant, Keijzer, Pagie, Vladislavleva, Korns, Jin) | 10 independent seeds (`0..9`), standard literature domains | Strict symbolic exact recovery, `NMSE < 1e-10`, $R^2$ | [Petersen et al., ICLR 2021](https://arxiv.org/abs/1912.04871); [Landajuela et al., NeurIPS 2022](https://arxiv.org/abs/2206.00455) |
| **SRBench++ / GECCO** | [`bench_gecco.yml`](.github/workflows/bench_gecco.yml) | GECCO 2022/2023 Competition Zenodo datasets + 5 diagnostic properties | 5 official SRBench seeds (`SEEDS[:5]`) | Test $R^2$, RMSE, AST size | [de Franca et al., IEEE TEVC 2024](https://doi.org/10.1109/TEVC.2024.3385681) |
| **OpenML-CTR23** | [`bench_openml_ctr23.yml`](.github/workflows/bench_openml_ctr23.yml) | 35 curated tabular regression datasets (OpenML Study 353) | Official **10-fold CV** (`random_state=42`), leakage-free in-fold preprocessing | RMSE, NRMSE, $R^2$, MAE | [Fischer et al., AutoML 2023](https://openreview.net/forum?id=HebAOoMm94) |
| **DIGEN** | [`bench_digen.yml`](.github/workflows/bench_digen.yml) | 40 synthetic nonlinear binary classification datasets | Official **10-fold Stratified CV** (`random_state=42`) | **AUROC**, AUPRC, Balanced Acc, Log-Loss | [Orzechowski & Moore, Sci. Adv. 2022](https://doi.org/10.1126/sciadv.abl4747) |
| **PMLB Classification** | [`bench_pmlb_clf.yml`](.github/workflows/bench_pmlb_clf.yml) | Curated PMLB binary & multiclass tabular datasets | 5 random stratified 75/25 splits (`seeds 0..4`), imbalance-aware | AUROC, Balanced Acc, Macro-F1, Log-Loss | [Romano et al., Bioinformatics 2022](https://doi.org/10.1093/bioinformatics/btab727) |
| **Scientific Papers** | [`bench_papers.yml`](.github/workflows/bench_papers.yml) | 9 real-world datasets (fluid drag, climate NPP, perovskites, ESOL, omics, concrete) | Exact official paper splits (OOD DNSLC, RCP4.5, TableS1, 80/20 seed 42) | Domain-specific ($R^2$, RMSE, MARE, Acc, AUC) | [Cheng 2026](https://doi.org/10.1115/1.4070838); [Le Roux 2026](https://doi.org/10.5194/esd-17-1867-2026); [Bartel 2019](https://doi.org/10.1126/sciadv.aav0693); [Christensen 2022](https://doi.org/10.1093/bioinformatics/btac405); [Delaney 2004](https://doi.org/10.1021/ci034243x); [Yeh 1998](https://doi.org/10.1016/S0008-8846(98)00165-3) |
| **Clinical Survival** | [`bench_survival.yml`](.github/workflows/bench_survival.yml) | 6 clinical Rdatasets (`veteran`, `gbsg`, `pbc`, `flchain`, `lung`, `rotterdam`) + nonlinear Cox | 5 stratified splits (`seeds 0..4`) | **Harrell's C-index** vs Linear Cox PH | [Cox, JRSS-B 1972](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) |
| **Boolean & Fuzzy Logic** | [`bench_boolean.yml`](.github/workflows/bench_boolean.yml) | UCI MONK 1–3 + Parity, MUX, Majority, DNF | Official MONK splits + synthetic truth-table splits | Accuracy, Balanced Acc, Exact Match | [Thrun et al., CMU 1991](https://archive.ics.uci.edu/dataset/70/monk+s+problems) |
| **Function Approximation** | [`bench_approx.yml`](.github/workflows/bench_approx.yml) | 10 elementary functions × 2 hardware op profiles (`poly_fast`, `rational_hw`) | 128 train / 1,024 test uniform grid | **$L_\infty$ max error**, RMSE, weighted op cost | Minimax hardware approximation |
| **Nonlinear Dependence** | [`bench_dependence.yml`](.github/workflows/bench_dependence.yml) | 8 nonlinear functional patterns + high-dim variable screening | Deterministic synthetic benchmark | Dependence score, Screening AUROC & speed | [Chatterjee, JASA 2021](https://doi.org/10.1080/01621459.2020.1758115) |

---

## How to Run

### 1. Run a single benchmark
Open **Actions**, choose any `Benchmark: ...` workflow, click **Run workflow**, and configure:
- **`repository`** / **`commit`**: Target regressor repository URL and branch, tag, or commit SHA.
- **`time_limit`**: Wall-clock budget per fit task (e.g. `0.5s`, `1s`, `10s`, `30s`, `1m`, `5m`).
- **`num_shards`**: Number of parallel GitHub runners (`1`, `2`, `4`, `8`, `16`). Each runner automatically uses all available CPU cores (`nproc --all`, 4 vCPUs on public `ubuntu-24.04` runners) with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`) and `num_threads=1` per estimator for fair CPU accounting.
- **`smoke_test`**: Enable for a fast 1–2 minute end-to-end verification on a minimal subset.

### 2. Run multiple or all benchmarks at once
Open **Actions → Run All Benchmarks (Orchestrator)** ([`benchmarks.yml`](.github/workflows/benchmarks.yml)), set `time_limit` and `num_shards` (recommended `4` when running many suites simultaneously to stay within GitHub's per-run job limits), tick the desired suite checkboxes, and launch.

All selected suites run in parallel via reusable workflows (`workflow_call`), and the final `aggregate_report` job merges every suite into a single unified report bundle.

### 3. Optional repository secrets
- If benchmarking a **private** target repository, add a read-only Fine-grained PAT (`Contents: Read-only` + `Actions: Read-only` for prebuilt CI wheel reuse) as repository secret `HROCH2_TOKEN`. Actions caches store only public datasets and Python environments; worker jobs restore caches read-only.
- **Hugging Face `HF_TOKEN`**: Required for **`bench_llmsrbench.yml`** (`nnheui/llm-srbench` is a gated dataset — accept its terms on [Hugging Face](https://huggingface.co/datasets/nnheui/llm-srbench) first, then save a read-only HF token as repository secret `HF_TOKEN`). Optional (but recommended for higher rate limits) for `bench_srsd.yml` and `bench_apo.yml`.

---

## Outputs & Transparency

Every standalone workflow and orchestrated run produces:
- **`BENCHMARK_REPORT.md`** + **GitHub Actions Job Summary** containing:
  - Executive summary across all executed suites
  - Per-suite protocol notes (splits, seeds, noise, preprocessing)
  - Side-by-side **in-run baseline tables** (`RidgeCV`, `LogisticRegression`, `RandomForest`, `HistGB`, `DecisionTree`, `SINDy_Poly3`, `Linear Cox PH`, `Spearman`, `MutualInfo`) executed on the exact same folds and hardware
  - **Published literature reference tables** citing original papers and follow-up works with explicit compute budgets and clickable links ([`benchmarks/literature_baselines.py`](benchmarks/literature_baselines.py))
  - Sample discovered symbolic equations
  - Full clickable bibliography
- **`figs/*.png`**: Distribution boxplots and recovery bar charts
- **`data/*.csv` & `data/*.feather`**: Complete per-task raw results
- **`benchmarks_report.ipynb`**: Self-contained postprocessing notebook bundled with the artifact

### Running locally
```bash
pip install -r requirements.txt
python benchmarks/bench_pisr.py --time-limit 1s --smoke --out out/pisr.csv
python benchmarks/bench_odebench.py --time-limit 1s --smoke --out out/odebench.csv
python benchmarks/generate_report.py --input-dir out --out-dir report --label "local_smoke"
```
