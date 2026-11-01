# Test suite organization and migration

## Current structure

The suite has 33 pytest files: 21 unit files, nine integration files, two deterministic end-to-end files, and one root-level bridge catalogue file. Shared vendored imports are configured in `tests/conftest.py`; other fixtures remain local to the tests that need them.

Related Project 1 numeric tests are grouped into feature/portfolio, statistics/inference, and data/robustness/falsification modules. Domain schema checks are grouped together, as are research records/state and plan generation/validation. Integration and recovery workflows remain separate so their stateful setup stays visible.

## Coverage migration evidence

Before consolidation, pytest collected 620 test node IDs across 46 files. The final suite also collects 620 node IDs. `tests/TEST_MIGRATION_MATRIX.csv` maps every original node ID, including parametrized IDs, to the final node ID. The node-ID sets matched exactly. No test case was classified as redundant or removed. The source assertions, parametrization, and fixtures were carried into the grouped modules; two duplicated timezone test names were made unique while retaining their assertions.

The AST inventory found 403 declared test functions before and after migration. Of the 620 collected IDs, 247 are parametrized instances. The baseline did not run coverage instrumentation, so an original line/branch coverage percentage is unavailable. A final coverage run is reported below and must not be interpreted as a before/after equivalence comparison.

## Running levels

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit -q
.\.venv\Scripts\python.exe -m pytest tests\integration -q
.\.venv\Scripts\python.exe -m pytest tests\e2e -q
.\.venv\Scripts\python.exe -m pytest -q
```

Live Ollama integration tests remain opt-in through `RUN_OLLAMA_SMOKE=1` and are skipped by default. The root-level `tests/test_project1_bridge_catalogue.py` stays at its existing depth because its vendored Project 1 discovery logic is relative to the test root.

## Verification

Baseline: `.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=tests/.pytest-consolidation-baseline-tmp` — **614 passed, 6 skipped, 9 warnings**.

After migration, each consolidated module passed individually: `test_project1_market_features_and_portfolio.py` **16**, `test_project1_statistics_and_inference.py` **41**, `test_project1_data_robustness_and_falsification.py` **11**, `test_domain_schemas.py` **84**, `test_research_state_records.py` **11**, and `test_plan_generation_and_validation.py` **21**. The final rerun of the three modules touched by formatting/import cleanup also passed at **11**, **41**, and **84** respectively.

Suite-level checks:

- `pytest tests/unit -q`: **354 passed, 4 existing warnings**.
- `pytest tests/integration -q`: **175 passed, 6 skipped, 5 existing warnings**.
- `pytest tests/e2e -q`: **11 passed**.
- `pytest tests/test_project1_bridge_catalogue.py -q`: **74 passed**.
- Final `.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=tests/.pytest-consolidated-final2-full-tmp`: **614 passed, 6 skipped, 9 warnings**. A prior final full run also passed at the same count. The skips are three opt-in Ollama cases, two unavailable historical Project 1 data cases, and one Windows symlink-permission case.
- Final coverage run: **78% statement coverage** (4,819 statements; 1,070 missed). This was not measured before migration; no baseline comparison is available.
- The six consolidated files pass full Ruff, import-order checks, and `ruff format --check`. Repository-wide `ruff check --select F src tests` passes. Full-repository Ruff reports **352 findings** in other existing source/test paths; none are in the six consolidated modules.
- Configured mypy checks on the two schemas pass. `.venv\Scripts\python.exe -m pip check` reports no broken requirements.

No tests were classified as redundant; no assertions or behavioral scenarios were intentionally removed. The two duplicate timezone test function names were renamed to unique signal-specific names, with the same bodies and assertions. Historical documentation paths now point at the consolidated destinations; the CSV preserves each original node ID and its final destination.
