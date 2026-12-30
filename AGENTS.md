# RunSRBench — Agent Guidelines & Transparency Rules

This repository serves as a **publicly defensible, fully reproducible benchmark suite** for symbolic regression and tabular ML (HROCH2 and competing methods). The goal is that anyone outside can independently verify, audit, and reproduce every reported result.

---

## 1. Golden Rules of Transparency (NON-NEGOTIABLE)

1. **Original upstream code first**:
   - Whenever an official benchmark GitHub repository exists, pin it as a **git submodule** under `upstream/<name>` (pinned to a specific commit SHA).
   - Execute original upstream scripts, evaluators, and datasets directly from the submodule (not from-scratch rewrites) whenever technically feasible.
2. **Every modification to upstream code must be justified and documented**:
   - The **only legitimate, necessary modifications** are:
     - obvious bug/crash fixes (e.g., 0-predictor tasks in PISR, `SIGALRM` cleanup in SRBench, Python 3.11+ / NumPy 2 / Pandas 2 compatibility),
     - support for **parallel execution via sharded GitHub Actions jobs** (`--shard`, `--num-shards`, merging results without altering computation),
     - wiring in our estimator (`HROCH2`) with uniform `time_limit` and `num_threads=1` for fair CPU accounting.
   - **Never** silently alter official splits, metric thresholds, task rosters, or selection rules.
   - Every single patch or deviation from upstream **must be recorded in [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md)** (file, rationale, exact scope of change, and proof it does not skew results).
3. **Never blend numeric fallbacks into symbolic metrics**:
   - Symbolic accuracy (`symbolic_exact`, `sym_exact`, `sym_acc`) must never silently fall back to numeric thresholds (such as `nmse < 1e-10` or `tight_num`).
   - Numeric metrics (`R^2 > 0.99`, `Acc_0.1`, `NMSE < 1e-10`) and symbolic metrics (`SymPy Exact`, `SymPy-SA proxy`) must always live in **separate, clearly labeled columns**.
   - When the original paper uses an LLM-as-a-Judge (e.g., GPT-4o in LLM-SRBench) and we compute a deterministic SymPy proxy, the metric must be explicitly labeled `SymPy-SA (proxy)` in both the report and tables.
4. **Never truncate equations in raw outputs**:
   - In `raw_results.csv` / `results.jsonl`, always store **full, untruncated** `equation` and `gt_equation` strings (never `[:200]`), so every row can be independently re-checked or re-judged (including with GPT-4o).
5. **Audit bundle on every run**:
   - `benchmarks/generate_report.py` must automatically generate with every report:
     - `BENCHMARK_REPORT.md` with an explicit **Audit Tier** badge and Git SHA provenance,
     - `manifest.json` (RunSRBench SHA, `upstream/*` submodule SHAs, package versions, runtimes, task and error counts),
     - `audit_samples.md` (random sample of PASS equations, borderline high-accuracy FAIL equations with `NMSE < 1e-6`, and all errors/divergences).
6. **Mandatory contract tests before promoting to Tier A / Tier B**:
   - Every audited benchmark must have automated `pytest` contract tests in `tests/`:
     - **Oracle test**: exact GT equation must score `100%` (`Exact=1`, `SA=1`, `R^2=1.0`),
     - **Anti-bloat trap**: a bloated approximation with `NMSE = 1e-13` must score `Exact=0`, `SA=0`,
     - **Dummy baseline test**: constant `mean(y)` prediction must score `R^2=0`, `Exact=0`, `SA=0`,
     - **Data / patch integrity**: verify task counts and clean application of upstream patches.

---

## 2. Trustworthiness Classification (Audit Tiers)

Each benchmark's status is centrally maintained in `benchmarks/audit.py` and documented in `BENCHMARK_AUDIT.md`:

- **Tier A — Verified Faithful (Publishable)**: official dataset and official upstream code/protocol (pinned submodule where available), only necessary bugfix/sharding patches documented, all contract tests PASS, audited `audit_samples.md`.
- **Tier B — Verified Numeric + Deterministic Proxy / Custom Protocol**: official dataset, official splits, and official numeric metrics (from upstream submodule where available), with a documented deterministic proxy (e.g., SymPy-SA instead of a paid LLM judge) or clearly disclosed protocol note; all contract tests PASS.
- **Tier C — Draft / Unaudited**: has not yet passed full audit and contract tests. Reports automatically display an `UNAUDITED — DO NOT PUBLISH` warning banner.

---

## 3. Directory Structure & Commands

- `upstream/` — pinned official upstream repositories as git submodules:
  - `upstream/srbench` (`janoPig/srbench@git_workflow`, fork of `cavalab/srbench`)
  - `upstream/srbench2025` (`cavalab/srbench@srbench_2025`, official SRBench 2.0 evaluator, 25-method feathers & notebooks)
  - `upstream/llm-srbench` (`deep-symbolic-mathematics/llm-srbench`)
  - `upstream/pisr` (`ChenxiHeCam/Physics_Informed_Symbolic_Regression`)
  - `upstream/odeformer` (`sdascoli/odeformer`, official ODEBench 63-ODE dataset)
  - `upstream/srsd-benchmark` (`omron-sinicx/srsd-benchmark`, official NED tree-edit-distance evaluator)
  - `upstream/digen` (`EpistasisLab/digen`, official DIGEN 40 datasets, `Benchmark.evaluate()`, 8-method `chartsdata.pkl`, & GT formulas)
- `benchmarks/` — benchmark runners, `common.py`, `audit.py`, `literature_baselines.py`, `generate_report.py`
- `scripts/` — `prepare_srbench.py`, `install_target_repo.sh`, `summarize_results.py`, `run_notebook.py`
- `tests/` — evaluator contract and integrity `pytest` suites
- `.github/workflows/` — individual sharded GitHub Actions workflows + master orchestrator `benchmarks.yml`

### Standard Development & Testing Workflow
```bash
# 1. Initialize specific upstream submodules (fast, without fetching everything):
git submodule update --init --depth 1 upstream/pisr
git submodule update --init --depth 1 upstream/llm-srbench
git submodule update --init --depth 1 upstream/srbench
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init upstream/srbench2025
git submodule update --init --depth 1 upstream/odeformer
git submodule update --init --depth 1 upstream/srsd-benchmark
git submodule update --init --depth 1 upstream/digen

# 2. Run all evaluator contract tests (< 15 s):
python -m pytest tests -v

# 3. Local smoke test of a benchmark:
# Windows + Python 3.13 note: always pass --n-jobs 1 (known joblib/loky _posixsubprocess bug).
python benchmarks/bench_pisr.py --time-limit 0.5s --smoke --n-jobs 1 --out out/pisr.csv
python benchmarks/generate_report.py --input-dir out --out-dir report --label "local_smoke"
```

### CI & Secrets Notes
- `HROCH2_TOKEN`: Fine-grained PAT with `Contents: Read-only` + `Actions: Read-only` permissions (required to download prebuilt `hroch2` CI wheels without recompiling from source).
- `HF_TOKEN`: read-only Hugging Face token (required for gated dataset `nnheui/llm-srbench` after accepting dataset terms on HF).
- On Windows during local testing, override the native `hroch2` library path via `HROCH2_LIB_PATH`.
