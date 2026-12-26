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
   - **regressor**: `HROCH2_1s`, `HROCH2_10s`, `HROCH2_1m`, or `HROCH2_5m`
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
