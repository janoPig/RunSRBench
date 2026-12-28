# RunSRBench — Pokyny pre agentov a pravidla transparentnosti

Tento repozitar sluzi ako **verejne obhajitelny a plne reprodukovatelny benchmark suite** pre symbolicku regresiu a tabulkove ML (HROCH2 a porovnavane metody). Cielom je, aby kazdy vysledok vedel nezavisle overit a zreprodukovat ktokolvek zvonku.

---

## 1. Zlate pravidla transparentnosti (NEPORUSOVAT)

1. **Originalny upstream kod na prvom mieste**:
   - Vzdy, ked existuje oficialny GitHub repozitar benchmarku, pripni ho ako **git submodul** v `upstream/<nazov>` (na konkretny commit SHA).
   - Spustaj priamo originalne upstream skripty, evaluatory a datasety zo submodulu (nie od nuly prepisane kopie), pokial je to technicky mozne.
2. **Kazda uprava originalneho kodu musi byt zdovodnena a zadokumentovana**:
   - Medzi **legitimne a nevyhnutne upravy** patria iba:
     - zjavne opravy bugov / crashov (napr. 0-prediktorove ulohy v PISR, `SIGALRM` cleanup v SRBench, Python 3.11+ / NumPy 2 / Pandas 2 kompatibilita),
     - podpora **paralelneho behu cez shardovane GitHub Actions joby** (`--shard`, `--num-shards`, spojenie vysledkov bez zmeny vypoctu),
     - pripojenie nasho estimatora (`HROCH2`) s jednotnym parametrom `time_limit` a `num_threads=1` pre ferove uctovanie CPU.
   - **Nikdy** potichu nemen oficialne splity, prahy metrik, mnozinu uloh ani vyberove pravidla.
   - Kazdy jeden patch / odklon od upstreamu **musi byt zapisany v [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md)** (subor, dovod, presny rozsah zmeny, dokaz ze neskresluje vysledky).
3. **Ziadne miesanie numerickych fallbackov do symbolickych metrik**:
   - Symbolicka presnost (`symbolic_exact`, `sym_exact`, `sym_acc`) sa nesmie potichu doplnat numerickym fallbackom (napr. `nmse < 1e-10` alebo `tight_num`).
   - Numericke metriky (`R^2 > 0.99`, `Acc_0.1`, `NMSE < 1e-10`) a symbolicke metriky (`SymPy Exact`, `SymPy-SA proxy`) musia byt vzdy v **oddelenych, jasne pomenovanych stlpcoch**.
   - Ak originalny paper pouziva LLM-as-a-Judge (napr. GPT-4o v LLM-SRBench) a my pocitame deterministicky SymPy proxy, v reporte aj tabulke musi byt metrika explicitne oznacena ako `SymPy-SA (proxy)`.
4. **Ziadne skracovanie rovnic v surovych vystupoch**:
   - V `raw_results.csv` / `results.jsonl` ukladaj **plne, neskratene** `equation` aj `gt_equation` (ziadne `[:200]`), aby mohol kazdy riadok ktokolvek nezavisle prekontrolovat alebo prehodnotit vlastnym sudcom (vratane GPT-4o).
5. **Auditny balicek pri kazdom behu**:
   - `benchmarks/generate_report.py` musi ku kazdemu reportu automaticky vygenerovat:
     - `BENCHMARK_REPORT.md` s explicitnym **Audit Tier** odznakom a Git SHA provenienciou,
     - `manifest.json` (RunSRBench SHA, `upstream/*` submodule SHAs, verzie balikov, casy behu, pocty uloh a chyb),
     - `audit_samples.md` (nahodna vzorka PASS rovnic, hranicne high-accuracy FAIL rovnice s `NMSE < 1e-6`, a vsetky chyby/divergencie).
6. **Povinne kontraktove testy pred povysenim na Tier A / Tier B**:
   - Kazdy auditovany benchmark musi mat v `tests/` automaticke `pytest` kontraktove testy:
     - **Oracle test**: presna GT rovnica musi dostat `100 %` (`Exact=1`, `SA=1`, `R^2=1.0`),
     - **Anti-bloat pasca**: nafuknuta aproximacia s `NMSE = 1e-13` musi dostat `Exact=0`, `SA=0`,
     - **Dummy baseline test**: konstantna predikcia `mean(y)` musi dostat `R^2=0`, `Exact=0`, `SA=0`,
     - **Integrita dat / patchov**: kontrola poctu uloh a cisteho aplikovania upstream patchov.

---

## 2. System urovni doveryhodnosti (Audit Tiers)

Stav kazdeho benchmarku je centralne udrziavany v `benchmarks/audit.py` a zdokumentovany v `BENCHMARK_AUDIT.md`:

- **Tier A — Verified Faithful (Publishable)**: oficialny dataset aj oficialny upstream kod/protokol (pripnuty submodul), zdokumentovane len nevyhnutne bugfix/sharding patche, vsetky kontraktove testy PASS, auditovane `audit_samples.md`.
- **Tier B — Verified Numeric + Deterministic Proxy**: oficialny dataset, oficialne splity a oficialne numericke metriky (z upstream submodulu), symbolicka metrika je zdokumentovany deterministicky SymPy proxy (napr. namiesto plateneho LLM sudcu), vsetky kontraktove testy PASS.
- **Tier C — Draft / Unaudited**: zatial nepreslo plnym auditom ani kontraktovymi testami. V reportoch je automaticky zobrazene varovanie `UNAUDITED — DO NOT PUBLISH`.

---

## 3. Adresarova struktura a prikazy

- `upstream/` — pripnute oficialne upstream repozitare ako git submoduly:
  - `upstream/srbench` (`janoPig/srbench@git_workflow`, fork `cavalab/srbench`)
  - `upstream/llm-srbench` (`deep-symbolic-mathematics/llm-srbench`)
  - `upstream/pisr` (`ChenxiHeCam/Physics_Informed_Symbolic_Regression`)
  - `upstream/odeformer` (`sdascoli/odeformer`, oficialny ODEBench 63-ODE dataset)
  - `upstream/srsd-benchmark` (`omron-sinicx/srsd-benchmark`, oficialny NED tree-edit-distance evaluator)
- `benchmarks/` — spustateli, `common.py`, `audit.py`, `literature_baselines.py`, `generate_report.py`
- `scripts/` — `prepare_srbench.py`, `install_target_repo.sh`, `summarize_results.py`, `run_notebook.py`
- `tests/` — kontraktove a integritne `pytest` testy vyhodnocovacov
- `.github/workflows/` — samostatne shardovane GitHub Actions workflowy + master orchestrator `benchmarks.yml`

### Bezny vyvojovy a testovaci postup
```bash
# 1. Inicializacia konkretneho upstream submodulu (rychle, bez stahovania vsetkeho):
git submodule update --init --depth 1 upstream/pisr
git submodule update --init --depth 1 upstream/llm-srbench
git submodule update --init --depth 1 upstream/srbench

# 2. Spustenie vsetkych kontraktovych testov vyhodnocovacov (< 15 s):
python -m pytest tests -v

# 3. Lokalny smoke test konkretneho benchmarku:
# Poznamka pre Windows + Python 3.13: vzdy pouzi --n-jobs 1 (znamena bug joblib/loky _posixsubprocess).
python benchmarks/bench_pisr.py --time-limit 0.5s --smoke --n-jobs 1 --out out/pisr.csv
python benchmarks/generate_report.py --input-dir out --out-dir report --label "local_smoke"
```

### Poznanky k CI a tajomstvam
- `HROCH2_TOKEN`: Fine-grained PAT s opravneniami `Contents: Read-only` + `Actions: Read-only` (pre stiahnutie predbuildu `hroch2` wheelu z CI bez rekompilacie).
- `HF_TOKEN`: read-only Hugging Face token (povinny pre gated dataset `nnheui/llm-srbench` po odsuhlaseni podmienok na HF).
- Na Windows pri lokalnom testovani `hroch2` mozno prebit konkretnu DLL cez `HROCH2_LIB_PATH`.
