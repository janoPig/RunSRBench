# RunSRBench

Run [SRBench](https://github.com/cavalab/srbench) black-box and ground-truth benchmarks directly from GitHub Actions — including against specific commits of the private `janoPig/hroch2` repository.

## Running a Private `hroch2` Commit Safely from Public `RunSRBench`

### 1. Create a read-only Fine-grained Personal Access Token (PAT)
1. Open GitHub **Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens -> Generate new token**.
2. Set **Repository access** to **Only select repositories** -> select **`janoPig/hroch2`**.
3. Under **Repository permissions**, set **Contents: Read-only** (leave all other permissions as *No access*).
4. Generate and copy the token.

### 2. Add the repository secret in `RunSRBench`
1. Open **`janoPig/RunSRBench` -> Settings -> Secrets and variables -> Actions -> New repository secret**.
2. Name: `HROCH2_TOKEN`
3. Secret: paste the token from step 1.

### 3. Trigger a benchmark run on any commit
1. Go to **Actions -> SRBench -> Run workflow**.
2. Choose:
   - **repository**: `https://github.com/janoPig/hroch2.git`
   - **commit**: any branch (`constructive3`), tag, or commit SHA (full or short, e.g. `f7fd09a`)
   - **regressor**: `HROCH2_1s`, `HROCH2_10s`, `HROCH2_1m`, or `HROCH2_5m`
   - **suite**: `all`, `blackbox`, or `groundtruth`
   - **rebuild_native**: `true` (compiles `libhroch2.so` from the exact commit C++ source)
   - **smoke_test**: set `true` first to verify the full pipeline on seed 0 / 3 datasets in ~2 minutes.

### Security guarantees
- The workflow triggers only via `workflow_dispatch` (maintainers only; PRs cannot access `HROCH2_TOKEN`).
- The Actions cache stores **only** public assets (`pmlb`, `srbench`, and base public Python packages). Worker jobs restore caches read-only (`actions/cache/restore@v4`) so private `hroch2` code or binaries are never written to cache.
- The token is passed via transient Git `http.extraheader` (never embedded in URLs or `.git/config`) and the temporary source checkout is removed immediately upon installation.
- Uploaded artifacts contain only SRBench `.json` / `.feather` result files.

## Postprocessing Notebooks

Place downloaded `.feather` artifacts into `results_new/` and run the notebooks in `postprocessing/`:
- `postprocessing/blackbox_results.ipynb`
- `postprocessing/groundtruth_results.ipynb`

```bash
pip install -r requirements.txt
```
