# RunSRBench

Run [SRBench](https://github.com/cavalab/srbench) black-box and ground-truth benchmarks directly from GitHub Actions — including against specific commits of the private `janoPig/hroch2` repository — with automatic Markdown Job Summaries and rendered figures.

## Running a Private `hroch2` Commit Safely from Public `RunSRBench`

### 1. Create a read-only Fine-grained Personal Access Token (PAT)
1. Open GitHub **Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens -> Generate new token**.
2. Set **Repository access** to **Only select repositories** -> select **`janoPig/hroch2`**.
3. Under **Repository permissions**, set:
   - **Contents: Read-only** (for resolving commits & fallback builds)
   - **Actions: Read-only** (recommended — allows workers to download the prebuilt `hroch2-wheel` artifact from `hroch2` CI in ~2 s with zero source checkout or compiler logs!)
   - Leave all other permissions as *No access*.
4. Generate and copy the token.

### 2. Add the repository secret in `RunSRBench`
1. Open **`janoPig/RunSRBench` -> Settings -> Secrets and variables -> Actions -> New repository secret**.
2. Name: `HROCH2_TOKEN`
3. Secret: paste the token from step 1.

### 3. Trigger a benchmark run on any commit
1. Go to **Actions -> SRBench -> Run workflow**.
2. Choose:
   - **repository**: `https://github.com/janoPig/hroch2.git`
   - **commit**: any branch (`constructive3`), tag, or commit SHA (full or short)
   - **regressor**: `HROCH2`, `HROCH`, `RILS-ROLS`, or `RILS-ROLS_1MOPS`
   - **time_limit**: any duration (e.g. `0.5s`, `1s`, `10s`, `30s`, `1m`, `5m` — automatically appended as `<regressor>_<time_limit>`, e.g. `HROCH2_10s`, from the single parameterized [methods/HROCH2.py](methods/HROCH2.py) template)
   - **suite**: `all`, `blackbox`, or `groundtruth`
   - **rebuild_native**: `false` (downloads prebuilt `hroch2-wheel` from `hroch2` CI; falls back to a quiet native build if no wheel exists for that commit)
   - **extra_params**: optional JSON kwargs dict forwarded to `HROCH2_*` (e.g. `{"complexity_mode": "ast"}`)
   - **run_notebooks**: `true` (executes both postprocessing notebooks and bundles PDF/PNG figures alongside the `.feather` results)
   - **smoke_test**: `true` to verify the full pipeline on seed 0 / 3 datasets quickly.

### Security guarantees
- The workflow triggers only via `workflow_dispatch` (maintainers only; PRs cannot access `HROCH2_TOKEN`).
- The Actions cache stores **only** public assets (`pmlb`, `srbench`, and base public Python packages). Worker jobs restore caches read-only (`actions/cache/restore@v4`) so private `hroch2` code or binaries are never written to cache.
- When `hroch2-wheel` is available in `hroch2` CI, workers never check out private source or invoke C++/CMake at all. In fallback mode, compiler output is redirected to an ephemeral temp log (never printed to public workflow logs) and deleted on exit.
- Uploaded artifacts contain only SRBench `.json` / `.feather` results and rendered plots.

## Postprocessing Notebooks

Postprocessing notebooks run automatically inside `bbox_postprocessing` and `gt_postprocessing`, and can also be run locally after placing `.feather` files in `results_new/`:

```bash
pip install -r requirements.txt
python scripts/run_notebook.py postprocessing/blackbox_results.ipynb
python scripts/run_notebook.py postprocessing/groundtruth_results.ipynb
```

## Multi-Domain Benchmark Suite (`benchmarks.yml`)

In addition to SRBench (`sr_bench.yml`), `RunSRBench` includes a parallel multi-domain benchmark workflow (**Actions -> Multi-Benchmark Suite (hroch2)**) accepting any `time_limit` (e.g. `0.5s`, `1s`, `10s`, `1m`, propagated into `HROCH2_<time>`) and covering **12 benchmark suites**:

| Suite ID | Domain | What it evaluates |
|---|---|---|
| `digen` | Binary classification | 40 DIGEN nonlinear datasets (Orzechowski & Moore 2022) vs LogReg / RF / HistGB (4 parallel shards) |
| `pmlb_clf` | Binary & multiclass classification | PMLB classification datasets including imbalanced & multiclass (4 parallel shards) |
| `apo` | Pareto optimality | 34 APOFront datasets (Fong & Motani, ICML 2025): `L=1..31` vs APO-8 ceiling + OOS 75/25 (`apo` & `default` modes) |
| `classic_sr` | Classic SR recovery | 55 standard GP/SR equations (Nguyen, Nguyen-c, Livermore, Constant, Keijzer, Vladislavleva, Korns, Pagie, Jin): exact symbolic recovery & NMSE |
| `srsd` | Realistic physics SR | SRSD-Feynman 120+120 equations (Matsubara et al., [arXiv:2206.10540](https://arxiv.org/abs/2206.10540)): Easy/Medium/Hard + Dummy variables, official **Normalized Edit Distance (NED)**, Exact Solution Rate, $R^2 \ge 0.999$, Zero-Dummy % & Var F1 (4 parallel shards) |
| `gecco` | SRBench Competition | GECCO 2022/2023 Competition Zenodo datasets + 5-property diagnostic suite (Rediscovery, FeatureSel, Extrap, LocalOpt, Noise) vs Ridge / RF / HistGB |
| `llmsrbench` | Scientific discovery (ID & OOD) | LLM-SRBench 239 problems (Shojaee et al., ICML 2025 Oral; `lsr_transform` + `lsr_synth_*`, 4 parallel shards; set optional `HF_TOKEN` secret if gated) |
| `papers` | Real-world science | 8 peer-reviewed regression & classification/omics papers vs published results, Ridge/LogReg & RF |
| `survival` | Survival analysis | 6 clinical Rdatasets (`veteran`, `gbsg`, `pbc`, `flchain`, `lung`, `rotterdam`) + nonlinear Cox (Harrell's C-index) |
| `dependence` | Nonlinear dependence | `psi_W` & `xicor` across 8 patterns + high-dim `dependence_screen` AUROC & speed vs Spearman / MI |
| `boolean` | Boolean & fuzzy logic | UCI MONK 1–3 + parity, MUX, majority, DNF (`operations="fuzzy_all"`) vs DecisionTree / RF |
| `approx` | Function approximation | 10 elementary functions minimizing $L_\infty$ (`max_error`) with hardware `op_weights` |

Every run automatically exports:
- **`BENCHMARK_REPORT.md`** (and **`SRBENCH_BLACKBOX_REPORT.md` / `SRBENCH_GROUNDTRUTH_REPORT.md`** in `sr_bench.yml`) + **GitHub Actions Job Summary** — featuring protocol notes, side-by-side in-run baselines, published literature reference tables (2020–2025) with compute budgets, and a clickable bibliography (`benchmarks/literature_baselines.py`)
- **`figs/*.png`** summary plots & **`data/*.csv` / `*.feather`**
- Verified **`benchmarks_report.ipynb`** bundled directly inside the artifact (and also available at `postprocessing/benchmarks_report.ipynb`).
