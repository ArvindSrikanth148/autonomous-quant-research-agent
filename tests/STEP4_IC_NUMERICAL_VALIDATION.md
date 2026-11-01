# Step 4 IC Numerical Validation Audit

## Changes

- Added `tests/conftest.py` to put `vendor/project1_engine/src` on `sys.path` for pytest collection. This follows the repository's configured `src` import path and makes the vendored `alpha_evaluation` package importable for tests.
- Removed the one-off import-path setup from `test_project1_ic_numerics.py`.
- Strengthened the tied-rank assertion with independently computed average ranks and a non-perfect Spearman correlation (`3 / sqrt(22.5)`).
- Expanded missing-pair coverage to include both a missing signal and a missing return.
- No production calculations or non-test files were changed.

## Inspection and numerical expectations

- Confirmed `vendor/project1_engine/src/alpha_evaluation/ic.py` exists.
- `pyproject.toml` configures `testpaths = ["tests"]` and `pythonpath = ["src"]`; it does not include the vendored Project 1 source directory. No `pytest.ini` or existing `conftest.py` was present.
- Existing bridge tests add their Project 1 root to `sys.path` locally; the new shared pytest setup adds the vendored source directory needed for `from alpha_evaluation.ic import ...`.
- The tied-rank reference uses average ranks `[1.5, 1.5, 3, 4]` and `[1, 3, 2, 4]`, whose Pearson correlation is `3 / sqrt(4.5 * 5)`.
- The missing-value case retains only `(1, 0.1)`, `(2, 0.2)`, and `(5, 0.5)`, with Pearson correlation `1`.
- Forward-return checks use two interleaved securities: `110/100 - 1 = 0.1` and `50/40 - 1 = 0.25`; each security's last observation has no forward return.
- Summary checks independently use the mean of `[0.1, 0.2, 0.3]`, sample standard deviation with `ddof=1`, and standard error `s / sqrt(3)`.

## Commands and results

- `python -m pytest .\\tests\\unit\\test_project1_ic_numerics.py -q` — **7 passed**.
- `python -m pytest .\\tests\\integration\\test_project2_executor_project1_e2e.py .\\tests\\integration\\test_project1_adapter.py .\\tests\\integration\\test_project1_configured_dataset.py -q --basetemp=tests/.pytest-step4-tmp` — **23 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step4-full-tmp` — **282 passed, 4 failed**.

The first focused integration attempt using pytest's default temporary directory failed during fixture setup because Windows denied access to the user's default temp directory. Rerunning with a repository-local basetemp completed successfully.

The four full-suite failures are in `tests/unit/test_experiment_execution_feature.py`: custom operations `custom.robustness_probe`, `custom.`, and `custom.metric` are rejected by the current plan validator because their registry entries declare nfailo output contract. These failures are unrelated to IC validation and were not changed.

## Validation limits

These tests validate the listed IC functions on deterministic synthetic inputs. They do not establish numerical correctness for all 61 bridge operations or validate every edge case, including non-finite values, duplicate timestamps/security rows, zero or negative prices, irregular trading calendars, varying horizons, minimum-observation boundaries, or statistical dependence in IC time series. The conventional t-statistic remains the source function's independent-observation approximation.

## Follow-up validation (2026-10-20)

The earlier full-suite failures and pending-fix notes above are historical and superseded by this follow-up. Two narrow production defects were confirmed independently and fixed with regression coverage:

- Constant finite IC observations now produce an undefined (NaN) t-statistic instead of a spurious huge finite value caused by floating-point roundoff.
- Positive-lag HAC autocovariances now divide by the documented full sample size T. For `[1,2,3,4]` with bandwidth 1, the independent calculation gives gamma0=1.25, gamma1=0.3125, Bartlett-weighted long-run variance 1.5625, variance of the mean 0.390625, and standard error 0.625.

The custom-operation failures were resolved in test setup by declaring the output contract required by existing plan validation; validator behavior was not relaxed.

Final observed results:

- IC and portfolio numerical tests: **26 passed**.
- Custom operation and plan-validator tests: **24 passed**.
- Relevant Project 1 / Project 2 integrations: **24 passed**.
- Full suite: **305 passed**.
- Configured 61-operation synthetic smoke audit: **61/61 PASS**, producing 746 materialized output files. This confirms handler execution and non-empty outputs, not numerical correctness for all operations.

Independent deterministic numerical references cover 16 catalogue calculation groups. Forty-five catalogue operations still lack independent numerical references, and edge-case gaps listed above remain. The earlier 282-pass/4-failure and subsequent 300-pass/2-failure results are retained as audit history, not current status. The current IC and core portfolio validation work is complete; catalogue-wide numerical certification remains open.


## Catalogue-wide final regression update (2026-10-20)

The final Project 1 numeric validation run includes the IC production corrections (constant-series t-statistic and documented HAC denominator convention) plus later risk/falsification corrections. The complete suite now reports **343 passed** with `python -m pytest -q --tb=short --basetemp=tests/.pytest-step4-complete-tmp`. The operation-by-operation results and the separate 61/61 smoke result are maintained in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`; the smoke result is not treated as numerical evidence. The catalogue inventory and callable numerical references are complete for this run, but strict Step 4 remains incomplete pending per-operation bridge parameter/default/output parity checks. The bridge-wide parametrized dispatch test uses mocked callable bodies and therefore does not close that gap. This IC report's earlier ?broader catalogue-wide validation remains open? statement is historical and is superseded by the completed matrix and changelog, subject to the specific residual limits listed in those documents.
