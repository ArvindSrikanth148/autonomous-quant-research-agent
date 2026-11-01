# Step 4 Changelog

## Custom operation output-contract test failures

### Diagnosis

The four full-suite failures came from custom handlers in
`tests/unit/test_experiment_execution_feature.py` registered without declared
output keys. During preflight, `ExperimentExecutor.execute_plan` copies
registered operations into a temporary registry, and `validate_plan` rejects
an executable operation whose `OperationDefinition.output_keys` is empty.
This is the intended contract: `tests/unit/test_plan_generation_and_validation.py` explicitly
tests rejection of an operation with no output keys, and
`OperationSpec` in `src/quant_agent/schemas/operation.py` requires at least
one output.

The affected test registrations now declare their inputs and output keys:

- `custom.robustness_probe`: optional `dataset`; outputs `rows` and `median`.
- `custom.fail`: no inputs; declares `error` as its output while testing the
  handler's exception path.
- `custom.metric`: no inputs; output `score`.
- `custom.follow_up`: no inputs; output `ran`.

The plan schema remains open to new registered operation names. No production
code was changed.

### Exact files changed

- `tests/unit/test_experiment_execution_feature.py`
- `docs/STEP4_CHANGELOG.md` (this audit record)

### Commands and observed results

- `python -m pytest .\\tests\\unit\\test_experiment_execution_feature.py::test_custom_operation_can_be_registered_without_changing_plan_schema .\\tests\\unit\\test_experiment_execution_feature.py::test_operation_exception_is_wrapped_with_step_id .\\tests\\unit\\test_experiment_execution_feature.py::test_conditional_step_runs_only_when_metric_meets_predicate .\\tests\\unit\\test_experiment_execution_feature.py::test_conditional_step_is_marked_skipped_when_predicate_is_false -q --basetemp=tests/.pytest-step4-contract-tmp` -> **4 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step4-contract-full-tmp` -> **286 passed**.

## Numerical validation continuation (2026-10-20)

### Baseline recheck

Re-read the current changelog, pytest configuration, shared test setup, IC
tests, Project 1 executor integration test, operation catalogue, and the
existing operation audit artifacts. The catalogue declares 61 operations.
The stored Step 2 summary reports 61 attempted / 61 PASS and explicitly
defines PASS as a non-empty handler result; it is smoke coverage, not numerical
validation. The artifacts were inspected but not regenerated in this iteration.

Observed baseline commands:

- `python -m pytest tests/unit/test_experiment_execution_feature.py -q --tb=short` -> **16 passed**.
- `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q` -> **7 passed**.
- `python -m pytest tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_configured_dataset.py -q --basetemp=tests/.pytest-step4-baseline-tmp` -> **23 passed**.

### Added numerical references

Created `tests/unit/test_project1_market_features_and_portfolio.py` and extended
`tests/unit/test_project1_statistics_and_inference.py`. These tests call the existing
vendored implementation directly; no bridge or calculation was mocked.

- IC references now include negative Pearson IC, constant return, minimum
  observation boundary, two-period forward returns for interleaved securities,
  nonpositive horizon rejection, fewer than two summary observations, a
  constant IC series, HAC standard error, normal confidence interval, and
  inference rejection of infinite values.
- Portfolio references check cross-sectional equal-weight long/short
  allocation, gross/net/side exposure, portfolio returns, one-way turnover,
  magnitude-weighted long/short allocation, proportional transaction costs,
  net-return reconciliation, sample annualized volatility, and maximum
  drawdown.

Independent expected values include: two-period price returns `121/100 - 1 =
0.21` and `48.4/40 - 1 = 0.21`; equal-weight long/short weights of `+/-0.25`
per side constituent; daily gross returns `0.10` and `0.075`; one-way turnover
`0.5`; costs `[0.0005, 0.001]` at rate `0.001`; annualized volatility
`2*sqrt(31/1200)` for periods-per-year 4; and maximum drawdown `-0.20` from
wealth `[1.10, 0.88, 0.924]`.

The HAC reference uses the documented `1/T` autocovariance: for `[1,2,3,4]`,
gamma0 is `1.25`, gamma1 is `0.3125`, the lag-1 Bartlett weight is `0.5`, and
the resulting standard error at bandwidth 1 is `0.625`.

### Observed failures and pending production approval

Command:

- `python -m pytest tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py -q --tb=short` -> **18 passed, 2 failed**.

The two failures reproduce concrete discrepancies:

1. `summarize_ic([0.1, 0.1, 0.1])` returns a t-statistic near `1.019e16`,
   because floating-point rounding leaves a tiny positive standard error even
   though all observations are identical. The mathematically defined t-statistic
   for a zero-variance constant series is undefined (NaN).
2. `calculate_autocovariance` documents division by the full sample size `T`,
   but the positive-lag implementation uses `mean` over `T-k` products. For the
   stated series, it returns HAC SE `0.645497...` instead of the documented
   estimator's independently derived `0.625`.

The test cases are retained as regression expectations. No vendored production
file has been changed. Approval was requested before any change to files under
`vendor/project1_engine/src/alpha_evaluation/`; the production corrections
remain pending that approval. The negative cases are therefore not hidden by
loosening their expected values.

### Additional coverage and environment checks

`tests/unit/test_project1_market_features_and_portfolio.py` now also covers zero-weight
interpretation for securities absent at a date, Sortino annualization, and the
subperiod portfolio-statistics calculations (total and annualized return,
sample volatility, Sharpe, and drawdown). `tests/conftest.py` adds the vendored
Project 1 package root alongside its `src` directory so that the existing
`src.*` import convention used by Project 1's falsification module works in
unit tests. This changes test import setup only.

Observed additional commands:

- `python -m pytest tests/unit/test_project1_market_features_and_portfolio.py -q --tb=short` -> **7 passed**.
- `python -m pytest tests/e2e/test_project1_executor.py tests/e2e/test_research_pipeline.py tests/integration/test_project1_adapter.py tests/integration/test_project1_configured_dataset.py -q --basetemp=tests/.pytest-step4-integration-tmp` -> **24 passed**.
- `python scripts/verify_project1_operations.py` -> the script stopped before running because `PROJECT1_ROOT` is not configured. Its message requested the canonical Project 1 root. No new smoke results were produced; the existing 61/61 artifact remains a prior smoke result only.

Exact test files created or modified during this numerical-validation
continuation are `tests/conftest.py`,
`tests/unit/test_project1_statistics_and_inference.py`, and
`tests/unit/test_project1_market_features_and_portfolio.py`. No production changes have
been made. The full suite has not yet been rerun against these new cases; the
last full-suite result remains the earlier **286 passed**, before these
additional tests. The current targeted IC run has the two reproduced failures
above; portfolio numerical tests and focused integrations pass.

## Final validation and audit closure (2026-10-20)

The user approved the two narrowly scoped vendored calculation fixes after requiring regression tests, an independent HAC example, changelog updates, and reruns. The implementation changes are:

- `vendor/project1_engine/src/alpha_evaluation/ic.py`: `summarize_ic` now reports an undefined t-statistic as NaN when every finite IC observation is identical, instead of exposing a huge finite value caused by floating-point roundoff in a mathematically zero standard error.
- `vendor/project1_engine/src/alpha_evaluation/inference.py`: `calculate_autocovariance` now divides positive-lag product sums by the full sample size T, matching its documented Newey-West estimator. The independent `[1,2,3,4]` bandwidth-1 example yields gamma0=1.25, gamma1=0.3125, Bartlett-weighted HAC variance-of-mean 0.390625, and SE=0.625.

No public API, plan schema, bridge protocol, or dependencies changed. The custom operation feature tests declare output contracts in their test registry setup, matching the validator's existing requirement; production plan validation was not loosened.

### Files changed or generated

- Modified: `tests/conftest.py`, `tests/unit/test_experiment_execution_feature.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/STEP4_IC_NUMERICAL_VALIDATION.md`, `docs/STEP4_CHANGELOG.md`, `vendor/project1_engine/src/alpha_evaluation/ic.py`, and `vendor/project1_engine/src/alpha_evaluation/inference.py`.
- Created: `tests/unit/test_project1_market_features_and_portfolio.py`.
- Regenerated with the user's approval: the summary, operation reports, and materialized outputs under `artifacts/step2_operation_audit/`.

### Final commands and observed results

- `python -m pytest tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_market_features_and_portfolio.py -q --tb=short` -> **26 passed**.
- `python -m pytest tests/unit/test_experiment_execution_feature.py tests/unit/test_plan_generation_and_validation.py -q --tb=short` -> **24 passed**.
- `python -m pytest tests/e2e/test_project1_executor.py tests/e2e/test_research_pipeline.py tests/integration/test_project1_adapter.py tests/integration/test_project1_configured_dataset.py -q --basetemp=tests/.pytest-step4-integration-final-tmp` -> **24 passed**.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step4-full-tmp` -> **305 passed**.
- `PROJECT1_ROOT` configured to the external Project 1 checkout; `python scripts/verify_project1_operations.py` -> **61/61 catalogue operations PASS**, with **746 materialized output files**. The first attempt without `PROJECT1_ROOT` stopped at configuration validation and did not run the audit; the configured rerun completed successfully. Audit PASS means the handler returned a non-empty output and remains smoke coverage, not numerical proof.

### Coverage classification and remaining gaps

Independent deterministic numerical references now directly exercise 16 catalogue calculations: cross-sectional IC, rank IC, future returns, IC summary and statistics, normal confidence intervals, HAC standard error, long-short construction, exposure, portfolio returns, turnover, transaction costs, net returns, annualized volatility, maximum drawdown, and Sortino ratio. Tests also verify Project 2 executor-to-adapter integration and composed portfolio statistics; the integration suite is not a substitute for independent references for every underlying operation.

All 61 catalogue entries passed the current synthetic smoke audit. The other 45 operations do not yet have independent numerical references through their calculation-specific contracts. This includes further robustness, decay, factor/state inference, corporate-action, feature, and out-of-sample calculations where applicable. Other uncovered edge cases include irregular calendars, duplicate observations in forward-return input, zero/negative prices, and several empty/degenerate portfolio and inference inputs. The summary IC t-statistic retains its iid interpretation; HAC is separately available and is not applied automatically. Step 4's implemented IC and core portfolio numerical validation is complete, while broader catalogue-wide numerical certification remains open and is not claimed.

## Conditional analysis numerical batch (2026-10-20)

### Inventory and source review

Validated the following 13 registered operations from the live catalogue: `conditional.apply_state_gate`, `conditional.scale_binary_state`, `conditional.scale_continuous_state`, `conditional.scale_clipped_state`, `conditional.winsorize_state`, `conditional.standardize_state`, `conditional.state_ic`, `conditional.date_state_ic`, `conditional.summarize_states`, `conditional.compare_states`, `conditional.interaction_coefficients`, `conditional.infer_state_difference`, and `conditional.infer_interaction`.

Inspected the routed callables in `vendor/project1_engine/src/conditional_analysis/conditional_signal.py`, `state_analysis.py`, `interaction_analysis.py`, and `conditional_inference.py`. The tests check exact transformation values, missing/inactive state behavior, per-date quantiles and standardization, Pearson IC grouping, sample summary standard deviation and positive frequency, hand-derived OLS interaction coefficients, common-date pairing, and lag-zero HAC uncertainty. A hand-specified balanced design `y = 2 + 3S + 4Z + 5SZ` recovers the four coefficients exactly. For state difference inference, paired differences `[0.2, 0.1]` have mean `0.15`, population variance `0.0025`, and lag-zero HAC SE `sqrt(0.0025/2)`. Invalid binary states, reversed clipping bounds, invalid quantiles, and missing inference output columns are also checked.

The first test run had two failures caused by incorrect assumptions in the new tests: the state-analysis contract requires numeric state columns, and the first paired-series values yielded equal differences. The fixtures were corrected to honor the source contract and the independent arithmetic; no production changes were made. The final test run was **10 passed**.

### Files and command

- Created `tests/unit/test_project1_statistics_and_inference.py`.
- Updated the 13 corresponding operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md` with exact test names and results.
- Command: `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q --tb=short` -> **10 passed**.
- No production files changed. The bridge all-operations tests continue to supply generic dispatch/smoke evidence; operation-specific bridge parameter forwarding remains to be checked in the routing batch.

The other 48 catalogue operations remain to be examined and validated or explicitly classified. This batch does not complete Step 4.

## Signal and panel-feature batch (2026-10-20)

### Operations and source functions

The six registered operations covered are `signals.reversal`, `signals.add_reversal_features`, `features.returns`, `features.volatility`, `features.liquidity`, and `features.volume`. Source review covered `src/signals/reversal.py` and `src/data/features/{returns,volatility,liquidity,volume}.py` under the vendored engine.

Independent references verify per-security return isolation with interleaved securities, one- and two-observation price returns, exact reversal negation and chronological grouping, sample rolling variance/volatility with annualization, lagged rolling z-score alignment, Turnover preference for dollar volume, Amihud absolute-return/traded-value units, prior-window ADV, shares turnover, prior-window volume ratio/z-score, log1p volume, and threshold classification. Negative/zero prices, duplicate reversal horizons, incomplete feature windows, and relevant boundaries were exercised.

One output convention remains ambiguous: `classify_volume_regime` maps a missing volume ratio (for example, an incomplete prior window) to regime 0 because `NaN >= threshold` is false. The implementation does not document whether unavailable observations should remain missing or count as normal-volume. The test records current behavior for audit visibility; that edge is marked unresolved rather than treated as established semantic correctness. No production change was made.

### Files and results

- Created `tests/unit/test_project1_market_features_and_portfolio.py`.
- Updated six operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md` with exact test names and results.
- `python -m pytest tests/unit/test_project1_market_features_and_portfolio.py -q --tb=short` -> **5 passed**.
- The initial two assertion failures (the first per-security observation is naturally missing, and missing volume-regime semantics were not assumed as a desired outcome) were traced to test expectations; fixtures/assertions now reflect the implementation's specified formula and explicitly disclose the unresolved regime convention. No production changes were made.

The matrix now has operation-specific numerical evidence for 35 of 61 entries at the principal-behavior level: the prior 16, 13 conditional, and these 6 signal/feature operations. This count does not imply full edge-case or route/parameter contract closure. Forty-two operations remain to be processed.

## Signal-decay batch (2026-10-20)

### Operations and source functions

Covered five registered operations: `decay.forward_returns`, `decay.cumulative_forward_returns`, `decay.ic`, `decay.infer_ic_decay`, and `decay.infer_non_overlapping_ic_decay`. Inspected `src/signal_decay/decay.py` and `src/signal_decay/decay_inference.py`.

The deterministic panel uses per-security daily growth factors 1.01, 1.02, and 1.03. Forward horizons are checked against `P(t+h)/P(t)-1`; the cumulative operation is verified as the documented alias. Horizon-1 Pearson and Spearman IC are 1. Horizon-2 Spearman IC is 1, while Pearson IC is independently calculated using the closed form for signal deviations [-1,0,1] and horizon returns [1.01^2-1, 1.02^2-1, 1.03^2-1] (about 0.999996), avoiding an incorrect perfect-correlation assumption. Tests cover terminal missing returns and duplicate horizon rejection.

Inference checks use hand-derived mean, HAC standard error, and normal confidence bounds for `[0.1,0.2,0.3]`. Non-overlap selection for horizon 2 on five chronological dates is Jan 1/3/5, yielding `[1,3,5]`, mean 3, gamma0=8/3, lag-1 covariance zero, and SE=sqrt(8/9). The initial test failures were incorrect perfect-correlation/exception-message expectations; the independent reference and test contract were corrected without production changes. Final targeted result: **3 passed**.

### Files and commands

- Created `tests/unit/test_project1_statistics_and_inference.py`.
- Updated five operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q --tb=short` -> **3 passed**.
- No production files changed. Twenty-one catalogue operations remain for later batches; Step 4 is incomplete.

## Transaction-cost and remaining alpha-inference batch (2026-10-20)

### Operations and source functions

Covered `costs.break_even_rate`, `costs.summarize`, `inference.effective_sample_size`, and `inference.test_ic_significance`. Source review covered `src/costs/transaction_costs.py` and `src/alpha_evaluation/inference.py`.

Hand-derived cases validate break-even rate as mean aligned incremental return divided by mean aligned one-way turnover (`0.02 / (4/3) = 0.015`), linear costs `[0.001,0.002,0.001]` and linear 95th percentile `0.0019`, and annualized mean cost approximation. For IC `[1,2,4]`, centered values `[-4/3,-1/3,5/3]` yield gamma0 `14/9`, gamma1 `-1/27`, rho1 `-1/42`, effective N at lag 1 of `63/20`, Bartlett HAC Omega `41/27`, HAC SE `sqrt(41/81)`, and independently computed normal p-values/90% CI. At max lag 2, rho2 `-10/21` makes the effective-N denominator zero, exercising the implementation's fallback to N=3. Non-overlap cost alignment, zero mean turnover, and minimum observation validation are covered.

An initial effective-N test assumed the lag-1 result would remain at a larger requested lag; direct arithmetic showed lag 2 makes the denominator zero and the source intentionally returns the raw sample count. The test now checks that documented fallback. No production change was needed. Final targeted result: **4 passed**.

### Files and command

- Created `tests/unit/test_project1_statistics_and_inference.py`.
- Updated four operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q --tb=short` -> **4 passed**.

Forty-four catalogue operations now have principal independent numerical references. Seventeen remain smoke-only and unprocessed; Step 4 is incomplete.

## Factor and market-risk batch (2026-10-20)

### Operations and source functions

Covered `risk.factor_regression`, `risk.factor_hac_inference`, `risk.market_beta`, and `risk.jensens_alpha`. Inspected `src/risk/factor_analysis.py`, `src/risk/factor_inference.py`, and `src/risk/portfolio_risk.py`.

For aligned one-factor regression, the independent model `R_p-R_f=.005+2F` recovers alpha .005, beta 2, R-squared 1, and excludes one unmatched observation. The HAC case uses x `[-2,-1,1,2]` and residuals `[1,-1,-1,1]`, with x'e=0 and sum(e)=0. Bartlett lag-1 score cross-products yield intercept meat 3 and Var(alpha)=3/16, so SE=sqrt(3)/4; confidence bounds are independently computed. The market example `R_p=.03+2R_m` yields beta 2 and annualized Jensen alpha .16 with risk-free rate .01 and four periods/year. Zero benchmark variance is checked. Targeted result: **3 passed**; no production defect found.

### Files and command

- Created `tests/unit/test_project1_statistics_and_inference.py`.
- Updated four operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q --tb=short` -> **3 passed**.

Forty-eight catalogue operations now have principal independent references; 13 remain smoke-only and require batches. Step 4 remains incomplete.

## Data preparation and corporate-actions batch (2026-10-20)

### Operations and source functions

Covered `data.clean_market_data`, `data.build_research_panel`, `data.apply_corporate_actions`, `data.build_adjusted_research_panel`, and `data.build_nifty50_panel`. Inspected `src/data/cleaner.py`, `src/data/panel.py`, `src/data/corporate_actions.py`, and `src/data/nifty50_research.py`.

References check identifier normalization, filtering of missing/invalid market rows, duplicate-key rejection, inclusive EffectiveFrom/EffectiveTo membership, requested date-window filtering, overlap rejection, and Nifty 50 point-in-time filtering. Corporate-action examples verify the factor direction: a $5 dividend against cum-event close $100 gives (100-5)/100=.95, and a 2-for-1 split gives old/new shares=.5; in each hand-worked raw series the adjusted historical close matches the post-event close. The adjusted-panel operation preserves row count and exposes an audit record with factor .5. Targeted result: **5 passed**.

The event calculations cover dividend and split. Bonus/rights formulas, parsing ambiguities, multiple same-date event composition, and real-source provenance remain unvalidated. No production changes were made.

### Files and command

- Created `tests/unit/test_project1_data_robustness_and_falsification.py`.
- Updated five operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- `python -m pytest tests/unit/test_project1_data_robustness_and_falsification.py -q --tb=short` -> **5 passed**.

Fifty-three catalogue operations now have principal independent references; eight operations remain smoke-only: the five falsification/robustness operations, factor neutralization, chronological split, and OOS evaluation. Step 4 remains incomplete.

## Chronological split and OOS batch (2026-10-20)

### Operations and source functions

Covered `validation.chronological_split` and `validation.evaluate_oos`. Inspected `src/validation/oos.py` and `src/validation/oos_engine.py`.

The split-date example verifies the documented boundary (`date < split` for development; `date >= split` for OOS), preserves all rows, and rejects non-datetime date columns. The OOS example has two OOS dates with four securities each, uses the development sample only for strict separation checks, and independently derives equal-weight daily return .10 for gross exposure 1.0 (half long, half short). Signal-weighted return is `-0.5*(1/3*0 + 2/3*.1) + 0.5*(3/7*.2 + 4/7*.3) = 2/21`. It also checks returned date bounds, observation count, exposure, and rejection of overlapping development/OOS dates.

An initial expected equal-weight return used the full long-minus-short spread .20. Source weights allocate .5 gross to each side, so portfolio NAV return is half the spread, .10. The independently derived expectation was corrected; no production change was made. Final result: **2 passed**.

### Files and command

- Created `tests/unit/test_project1_statistics_and_inference.py`.
- Updated two operation rows in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- `python -m pytest tests/unit/test_project1_statistics_and_inference.py -q --tb=short` -> **2 passed**.

Fifty-five catalogue operations now have principal independent calculation references or exact temporal contract references; six remain smoke-only: `falsification.parameter_robustness`, `falsification.placebo_permutation`, `falsification.regime_robustness`, `falsification.subperiod_stability`, `falsification.universe_robustness`, and `risk.factor_neutralization`. Step 4 remains incomplete.


## Catalogue-wide numerical validation completion update (2026-10-20)

This entry supersedes earlier progress statements in the historical batch notes that Step 4 remained incomplete or that operations were still smoke-only. Those statements accurately recorded status at their dates.

### Final operation coverage

- Audited the current catalogue and bridge: 61 registered IDs, each present exactly once in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`.
- 57 operations have independent numerical reference tests for principal quantitative behavior. The other 4 are non-estimation contract/temporal operations (`data.clean_market_data`, `data.build_research_panel`, `data.build_nifty50_panel`, `validation.chronological_split`) and have exact contract/invariant tests.
- Per-operation route/signature and dispatch evidence is provided by `test_every_route_resolves_to_real_project1_function` and parametrized `test_each_operation_dispatches` in `tests/test_project1_bridge_catalogue.py`. Unit reference tests invoke the routed production callables.
- The approved real-execution audit used `PROJECT1_ROOT` set to the external Project 1 checkout, then `python scripts/verify_project1_operations.py`: 61 attempted, 61 PASS. The generated report IDs match the matrix. This is explicitly smoke evidence (real handler + nonempty output), not numerical proof. Artifacts were updated in `artifacts/step2_operation_audit/`.

### Final production defects and regression coverage

- `src.alpha_evaluation.ic`: a constant IC sequence could produce a huge finite t-statistic from floating-point residue; now its undefined t-statistic is NaN. Regression coverage checks the constant series.
- `src.alpha_evaluation.inference`: positive-lag HAC autocovariance used a T-k denominator despite the documented 1/T convention; corrected to T and checked against an independently calculated HAC example.
- `src.risk.factor_neutralization`: annualized alpha used exponentiation (`daily_alpha ** 252`) instead of linear annualization; corrected to `daily_alpha * PERIODS_PER_YEAR`. A hand-calculated OLS intercept regression test covers the result.
- `src.falsification.regime_robustness`: a valid median split with no low observations could omit the high-minus-low row and raise `IndexError`; now the output keeps a stable row with zero paired periods and undefined differences. Regression test covers the degenerate split.

### Final commands and observed results

- Numerical batches: targeted tests are listed with exact test names and observed batch results in `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`. All added numerical test files passed in their targeted runs.
- `python -m pytest -q --tb=short --basetemp=tests/.pytest-step4-complete-tmp` - **343 passed**.
- `PROJECT1_ROOT` configured to the external Project 1 checkout; `python scripts/verify_project1_operations.py` - **61/61 PASS**; the report clarifies PASS is not numerical validation.
- The matrix contains exactly 61 unique current catalogue IDs: 57 numerically validated; 4 contract/integration validated; zero smoke-only, unvalidated, or blocked. The operation inventory is complete, but the strict Step 4 completion criteria are not yet met: route/default/output parity is not independently tested for each registered operation through the actual bridge; the bridge-wide dispatch test uses mocked callable bodies, and the real run is a nonempty-output smoke audit.

### Remaining validation limits

Final verdict for this run: **Step 4 incomplete**. The 57 quantitative functions have principal independent numerical references, the four non-estimation operations have contract/invariant tests, and the full suite and smoke audit pass. Completion remains blocked by the per-operation bridge contract parity gap described above. The tests establish principal supported behavior and selected important boundaries, not exhaustive correctness for every parameter combination or real-market dataset. Open areas include broader corporate-action types/event ordering and provenance; non-finite, irregular-calendar, duplicate-row and sparse/degenerate inputs across formula families; multi-factor collinearity and irregular missingness; bootstrap inference (not present in the tested operation contracts); and the unresolved convention that missing volume-ratio observations are assigned normal-volume regime 0. These are disclosed in the matrix and do not represent unclassified operations. Smoke audit PASS does not extend the independent mathematical references.


### Files changed across the numerical-validation work

- Production: `vendor/project1_engine/src/alpha_evaluation/ic.py`, `vendor/project1_engine/src/alpha_evaluation/inference.py`, `vendor/project1_engine/src/risk/factor_neutralization.py`, and `vendor/project1_engine/src/falsification/regime_robustness.py`.
- Tests: `tests/conftest.py`, `tests/unit/test_experiment_execution_feature.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_market_features_and_portfolio.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_market_features_and_portfolio.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_data_robustness_and_falsification.py`, `tests/unit/test_project1_statistics_and_inference.py`, `tests/unit/test_project1_data_robustness_and_falsification.py`, `tests/unit/test_project1_data_robustness_and_falsification.py`, `tests/STEP4_NUMERICAL_COVERAGE_MATRIX.md`, and `tests/STEP4_IC_NUMERICAL_VALIDATION.md`.
- Audit record: `docs/STEP4_CHANGELOG.md`. Approved smoke-audit outputs were regenerated under `artifacts/step2_operation_audit/`.

### Final bridge regression command detail

- `python -m pytest tests/test_project1_bridge_catalogue.py -q --tb=short` - fixture setup failed because pytest could not access the user's default temp directory (`PermissionError` under `%LOCALAPPDATA%\Temp\pytest-of-Arvind Srikanth`).
- Rerun with a repository-local temp directory: `python -m pytest tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-step4-bridge-tmp` - **74 passed**.
- The bridge tests validate route resolution/signature and dispatcher plumbing for each operation, but `test_each_operation_dispatches` substitutes a mock for each callable. This does not verify actual parameter/default/output parity through the registered bridge route. Consequently, this successful test is not treated as closing the outstanding strict-completion requirement.
