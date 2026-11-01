# Project 1 Executor Extensibility Audit

> Historical tranche counts below describe the registry at that tranche. The
> current 59-contract inventory and bridge crosswalk are recorded in
> `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`.

## Tranche A: Feature and return construction (2026-10-21)

### Scope and architecture

This tranche exposes six trusted Project 1 functions as individually selectable plan operations through `build_default_executor()` and the existing `OperationRegistry`. The calculations remain implemented in the vendored Project 1 source. The new executor handlers use the direct in-process `project1_operations.py` path; they do not call `Project1Adapter`, the subprocess bridge, or any generated code.

The executor now contains the six Project 2 built-ins plus 32 direct Project 1 contracts. The original 26 `p1.*` operation IDs remain registered. Supplying a `Project1Adapter` still separately enables `project1.cross_sectional_ic`. The bridge catalogue remains at 61 operations; this tranche does not register the generic catalogue wholesale.

### Added operation contracts

| Operation ID | Project 1 target | Inputs and principal parameters | Stable outputs |
|---|---|---|---|
| `p1.alpha.future_returns` | `src.alpha_evaluation.ic.calculate_future_returns` | `panel` DataFrame; `price_column="Close_adjusted"`, `horizon=1`, `date_column="Date"`, `group_column="Symbol"` | `data`, `row_count`, `columns`, `operation`, `project1_function` |
| `p1.decay.forward_returns` | `src.signal_decay.decay.calculate_forward_returns` | `panel` DataFrame; `price_column="Close_adjusted"`, `horizons=(1,2,3,5,10)`, date/security columns | Same stable output keys |
| `p1.features.returns` | `src.data.features.returns.add_return_features` | `panel` DataFrame; `price_column="Close_adjusted"`, `periods=(1,2,3,5,10)`, date/security columns | Same stable output keys |
| `p1.features.volatility` | `src.data.features.volatility.add_volatility_features` | `panel` DataFrame with numeric return column; `windows=(20,)`, `annualize=True`, `periods_per_year=252`, `lag_state=False`, date/security columns | Same stable output keys |
| `p1.features.liquidity` | `src.data.features.liquidity.add_liquidity_features` | `panel` DataFrame with price, volume, and return inputs; `window=20`, optional turnover/shares columns, `exclude_current_from_average=False` | Same stable output keys |
| `p1.features.volume` | `src.data.features.volume.add_volume_features` | `panel` DataFrame with volume; `window=20`, `volume_threshold=1.5`, `exclude_current_from_average=False`, date/security columns | Same stable output keys |

For all six operations, downstream steps should reference the whole transformed DataFrame as `{"$ref": "step_id.data"}`. Dynamic DataFrame column names are not advertised as mapping output keys. This makes the executor result contract stable while still allowing a downstream operation to select columns by name.

The handler boundary checks that panels are non-empty DataFrames with unique columns, parseable non-missing dates, non-missing security IDs, and at most one row per normalized `(date, security)` pair. It validates positive integer horizons/periods/windows, distinct horizon/window lists, boolean flags, and a finite positive volume threshold. The underlying Project 1 functions remain responsible for calculation-specific required-column and numeric checks.

### Alignment, missing values, and timing semantics

- These operations use date and security **columns**; DataFrame index labels do not define alignment. The Project 1 functions sort/reset rows as documented by their implementations. Duplicate date/security observations are rejected before dispatch.
- `calculate_future_returns` and `calculate_forward_returns` calculate outcomes within each security. Forward values are future outcomes, not contemporaneous features. Missing price observations propagate through arithmetic in the single-horizon function; the multi-horizon function also yields missing outcomes where shifted prices are unavailable. The return-feature function rejects missing, non-finite, or non-positive prices through its source validator.
- Return, volatility, liquidity, and volume rolling calculations are grouped per security. Rolling warm-up periods naturally yield missing values. The feature functions retain their source-defined missing-value behavior; this tranche does not add imputation.
- Volatility defaults to `lag_state=False`; that uses the current return in the rolling window. Set `lag_state=True` when a lagged state is needed to avoid contemporaneous leakage. Liquidity and volume average features default to including the current observation; set `exclude_current_from_average=True` when the research design requires a strictly prior window. The volume z-score itself uses prior observations in Project 1.
- The implementation does not impose a maximum horizon/window or enforce a trading calendar. Horizons and windows count observations within each security, as in the underlying functions.

### Tests and evidence

- `tests/unit/test_project1_feature_primitives.py`: verifies registration, stable output keys, per-security future/forward and trailing-return alignment, independently calculated volatility, average dollar volume, Amihud value, average volume and volume ratio, missing-column errors, duplicate observations, empty/wrong-type panels, invalid parameter types/ranges, missing-price behavior, and executor preflight rejection of unsupported input keys.
- `tests/unit/test_project1_operations_composable.py`: verifies the original 26 operation IDs remain present, all 32 contracts resolve against callable signatures, and the six new IDs are included exactly once in the registry.
- `tests/e2e/test_research_pipeline.py::test_tranche_a_feature_operations_compose_through_plan_references`: runs a two-operation executor plan that feeds `returns.data` into `p1.alpha.future_returns`; exact expected per-security forward returns are asserted.
- Related regression tests include the existing direct Project 1 composable pipeline, optional adapter-backed IC executor integration, and the 61-operation bridge catalogue tests. The bridge route-dispatch test uses a fake handler and proves dispatch plumbing, not all 61 calculations. The adapter-backed IC test exercises its real subprocess boundary; the six new operations use direct in-process dispatch and need no subprocess evidence.

### Commands and observed results

- Test-first before implementation: `python -m pytest tests/unit/test_project1_feature_primitives.py tests/e2e/test_research_pipeline.py::test_tranche_a_feature_operations_compose_through_plan_references -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-red-tmp` — **7 failed** because all six proposed operations were absent and plan execution rejected the first one.
- Final tranche-focused run: `python -m pytest tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_operations_composable.py tests/e2e/test_research_pipeline.py::test_tranche_a_feature_operations_compose_through_plan_references -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-focused-tmp` — **23 passed**.
- Final related regression run: `python -m pytest tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-regression-tmp` — **118 passed**.
- Final full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-step5-extensible-a-release-full-tmp` — **395 passed**.

Final runs reported no skips. During development, one focused run exposed a test-message regex mismatch (`periods` versus the actual singular `period` error); the assertion was corrected to match the operation validator. An earlier focused run emitted a Python invalid-escape warning in a test regex; the pattern was made raw. Neither issue required changing Project 1 calculations.

### Files changed

- `src/quant_agent/adapters/project1_operations.py` — six explicit contracts, operation-specific parameter/panel validators, and stable result-key filtering for these new operations only. Existing contracts retain their prior output normalization.
- `tests/unit/test_project1_feature_primitives.py` — deterministic numerical, input/parameter, and plan-preflight coverage.
- `tests/unit/test_project1_operations_composable.py` — preserves the original 26-ID set and verifies 32 total Project 1 contracts.
- `tests/e2e/test_research_pipeline.py` — real executor-plan composition across two new operations.
- `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md` — this tranche audit.
- `docs/STEP5_CHANGELOG.md` — chronological implementation and verification entry.

No changes were made to `operation_registry.py`, `experiment_executor.py`, plan schemas, the adapter, either bridge, or any Project 1 calculation source. The existing six built-ins, optional adapter-backed IC operation, and 61-entry bridge catalogue are covered by the related regression run.

### Deferred work and limitations

Tranches B and C are implemented below. Grouped state/data-preparation operations and `risk.jensens_alpha` remain deferred for contract design. Low-level confidence-interval, HAC-standard-error, and effective-sample-size helpers remain internal; plan-level inference is exposed through the higher-level inference operations documented below. These passing tests establish the listed deterministic contracts and examples; they do not validate every parameter combination, every market-data convention, or all Project 1 operations.

## Tranche B: Portfolio returns and exposure (2026-10-21)

### Contracts and behavior

This tranche adds two explicit operations to the direct in-process Project 1 registry. It does not route through `Project1Adapter` or the subprocess bridge. Together with Tranche A, the registry now has 34 direct Project 1 contracts; the original 26 IDs remain present. The six Project 2 built-ins and optional adapter-backed IC operation retain their existing wiring.

| Operation ID | Project 1 target | Inputs and parameters | Stable outputs |
|---|---|---|---|
| `p1.portfolio.returns` | `src.portfolio.construction.calculate_portfolio_returns` | `weights` DataFrame; `weight_column="weight"`, `return_column="forward_return_1d"`, `date_column="Date"` | `data`, `row_count`, `columns`, `operation`, `project1_function`, `portfolio_returns` |
| `p1.portfolio.exposure_statistics` | `src.portfolio.construction.calculate_exposure_statistics` | `weights` DataFrame; `weight_column="weight"`, `date_column="Date"` | `data`, `row_count`, `columns`, `operation`, `project1_function` |

Both retain the Project 1 DataFrame under `data`, with stable output keys. The returns operation also exposes `portfolio_returns`, a Series indexed by the date column and named `portfolio_return`, for downstream cost/risk steps. The underlying return function drops rows with missing weight or forward return before aggregation; the executor validator preserves that behavior while requiring finite present values. Exposure validation rejects missing/non-finite weights. Dates must be parseable and non-missing; the underlying Project 1 functions continue to define grouping and arithmetic behavior.

### Tests and evidence

- `tests/unit/test_project1_portfolio_executor.py` independently checks two-day weighted return arithmetic, net/gross/long/short exposures, the Series index/name contract, missing-pair behavior, malformed inputs, missing columns, non-numeric and non-finite inputs, and registration.
- `tests/unit/test_project1_operations_composable.py` continues to verify the original 26 operation IDs and now verifies all 34 contracts and callable signatures.
- `tests/e2e/test_research_pipeline.py::test_tranche_b_portfolio_returns_and_exposure_compose_through_plan` executes an actual executor plan: the existing portfolio builder produces weights; the two new operations consume them; `portfolio_returns` feeds the existing `p1.costs.net_returns` operation through a `$ref`. It checks independent expected returns and exposure.
- Related regression coverage includes portfolio numerical tests, executor/capability tests, adapter and bridge integrations, the 61-operation bridge catalogue, and Project 2 executor integrations. Those bridge tests establish separate bridge routing/catalogue coverage, not numerical correctness of every catalogue operation.

### Commands and observed results

- Tranche A verification before B changes: focused **23 passed**; related regression **118 passed**; full suite **395 passed**, no skips reported. The five A claims requested before B were confirmed by those tests and their assertions.
- Test-first B run: `python -m pytest tests/unit/test_project1_portfolio_executor.py -q --tb=short --basetemp=tests/.pytest-tranche-b-red-tmp` — **4 failed**, all because the two operation IDs were absent. This confirmed the plan-level gap.
- First focused B run had **1 failed, 11 passed** due to an incorrect expected return in the new end-to-end test. The independent arithmetic was corrected; production calculations were not changed.
- Final focused: `python -m pytest tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_operations_composable.py tests/e2e/test_research_pipeline.py::test_tranche_b_portfolio_returns_and_exposure_compose_through_plan -q --tb=short --basetemp=tests/.pytest-tranche-b-focused-tmp` — **12 passed**.
- Related regression: `python -m pytest tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-tranche-b-regression-tmp` — **177 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-tranche-b-full-tmp` — **400 passed**, no skips reported.

### Files changed and limits

- `src/quant_agent/adapters/project1_operations.py`: two contracts, portfolio input validators, and an output adapter for the date-indexed return Series.
- `tests/unit/test_project1_portfolio_executor.py`: new focused calculation, contract, and validation tests.
- `tests/unit/test_project1_operations_composable.py`: expected registry contract count updated from 32 to 34; original-ID preservation assertions remain.
- `tests/e2e/test_research_pipeline.py`: new end-to-end DAG test including a downstream cost operation.
- `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md` and `docs/STEP5_CHANGELOG.md`: this verified audit and chronological changelog entry.

No Project 1 calculation source, adapter/bridge, registry implementation, schema, or executor runtime was changed. The new input checks do not define long-term portfolio conventions such as market-calendar alignment, currency, corporate-action handling, or whether the supplied weights were actually available before the realized return; that timing assumption remains the plan author's responsibility and is stated in the Project 1 function contract.

## Tranche C: Conditional and decay inference (2026-10-21)

### Contracts and behavior

Tranche C adds four explicit operations to the direct in-process registry. The total is now 38 direct Project 1 contracts (the original 26, six from A, two from B, and four from C); the bridge catalogue remains separate.

| Operation ID | Project 1 target | Input and principal parameters | Stable result |
|---|---|---|---|
| `p1.conditional.state_difference_inference` | `src.conditional_analysis.conditional_inference.infer_state_difference` | `ic_a` and required `ic_b` date-indexed Series; `max_lag=5`, `confidence_level=0.95` | Paired-date mean difference, IID/HAC SE, test, interval, common-date count, lag |
| `p1.conditional.interaction_inference` | `src.conditional_analysis.conditional_inference.infer_interaction_coefficient_series` | `daily_results` DataFrame; `coefficient_column="interaction_coefficient"`, `max_lag=5`, `confidence_level=0.95` | Mean interaction, IID/HAC SE, test, interval, date count, lag and confidence level |
| `p1.decay.ic_inference` | `src.signal_decay.decay_inference.infer_ic_decay` | `ic_df` with numeric `horizon` and `IC`; optional horizon set, `bandwidth=5`, confidence and minimum observations | Stable DataFrame mapping (`data`, row count, columns and operation metadata) |
| `p1.decay.non_overlapping_ic_inference` | `src.signal_decay.decay_inference.infer_non_overlapping_ic_decay` | Same date-level IC table plus date column; horizon set, bandwidth, confidence and minimum observations | Stable DataFrame mapping (`data`, row count, columns and operation metadata) |

The state-difference handler delegates common-date alignment and paired HAC inference to Project 1. The interaction inference consumes the daily coefficient DataFrame produced by `p1.conditional.interaction`. Decay inference expects date-level, per-horizon IC observations; it does not estimate them from a price panel. The existing `p1.decay.ic` returns horizon-level summary statistics rather than the date-level IC observations required by these inferencers, so those outputs must not be wired together as if they were compatible. Low-level statistical helpers remain internal rather than being exposed as separate plan nodes.

### Tests and evidence

- `tests/unit/test_project1_inference_executor.py` verifies all four operations are registered; paired-state inference, interaction inference and both decay inference modes are checked against independently calculated means, observations and HAC standard errors. It also checks plan-input validation and invalid lag/confidence parameters.
- Existing `tests/unit/test_project1_statistics_and_inference.py` and `tests/unit/test_project1_statistics_and_inference.py` continue to verify Project 1 calculation behavior independently of executor wiring.
- `tests/e2e/test_research_pipeline.py::test_tranche_c_interaction_inference_composes_through_plan_references` executes daily interaction estimation and passes its `data` DataFrame by `$ref` to the new inference operation. It checks six dates and the independently specified mean coefficient.
- Decay inference is tested at the handler level with explicit date-level IC data. There is no executor operation in this tranche that converts a raw price panel into the date-by-horizon IC table consumed by inference.

### Commands and observed results

- Test-first: `python -m pytest tests/unit/test_project1_inference_executor.py -q --tb=short --basetemp=tests/.pytest-tranche-c-red-tmp` — **5 failed**, confirming all four proposed IDs were absent (and missing-input preflight could not run on an unregistered operation).
- Focused: `python -m pytest tests/e2e/test_research_pipeline.py::test_tranche_c_interaction_inference_composes_through_plan_references tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py -q --tb=short --basetemp=tests/.pytest-tranche-c-focused-tmp` — **13 passed**.
- Related regression: `python -m pytest tests/unit/test_project1_inference_executor.py tests/unit/test_project1_operations_composable.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_statistics_and_inference.py tests/unit/test_project1_portfolio_executor.py tests/unit/test_project1_market_features_and_portfolio.py tests/unit/test_project1_feature_primitives.py tests/unit/test_project1_capabilities.py tests/unit/test_experiment_execution_feature.py tests/e2e/test_research_pipeline.py tests/e2e/test_project1_executor.py tests/integration/test_project1_adapter.py tests/integration/test_project1_bridge.py tests/integration/test_project1_configured_dataset.py tests/test_project1_bridge_catalogue.py -q --tb=short --basetemp=tests/.pytest-tranche-c-regression-tmp` — **211 passed**.
- Full suite: `python -m pytest -q --tb=short --basetemp=tests/.pytest-tranche-c-full-tmp` — **406 passed**, no skips reported.

### Files changed and limitations

- `src/quant_agent/adapters/project1_operations.py`: four inference contracts and input/parameter validators.
- `tests/unit/test_project1_inference_executor.py`: new independent numerical, registration and error-path tests.
- `tests/unit/test_project1_operations_composable.py`: direct Project 1 contract count updated from 34 to 38; original 26-ID assertion remains.
- `tests/e2e/test_research_pipeline.py`: interaction estimate-to-inference executor plan and NumPy import for its independent mean reference.
- `docs/PROJECT1_EXECUTOR_EXTENSIBILITY_AUDIT.md` and `docs/STEP5_CHANGELOG.md`: this audit and chronological record.

No Project 1 calculations, schemas, registry implementation, executor runtime, adapter or bridge changed. HAC results retain the underlying functions' assumptions and input semantics. State-difference inference requires two date-indexed Series, and the executor currently has no date-state IC operation that emits a pair of such Series for arbitrary state labels. Decay inference requires date-level IC observations that the existing `p1.decay.ic` summary operation does not provide. These are documented composition gaps, not covered by the successful handler or interaction-plan tests.

## Registry and pipeline completion follow-up (2026-10-21)

### Reconciled operation inventory

After the historical Tranche C entry, the direct Project 1 registry grew from 38 to **59** contracts. This includes useful bridge capabilities previously absent from plan-level access, plus trusted adapters that make date/state and date/horizon inference inputs composable. The original 26 IDs remain present. `build_default_executor()` installs the 59 direct contracts and six Project 2 built-ins; an explicitly supplied adapter adds the separate `project1.cross_sectional_ic` route. The bridge still has 61 allowlisted IDs.

`docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md` contains the complete 61-row bridge crosswalk and reports 56 exact callable matches. Three scalar inference helpers are kept inside `p1.alpha.ic_inference`; cumulative forward returns is a source-level alias for the direct forward-return operation; and corporate-action records are adapted through `p1.data.apply_corporate_actions`. The date-state and date-level decay producer adapters intentionally compose existing Project 1 functions, rather than adding new formulas.

### Verified compositions and evidence

- Feature returns → future returns → cross-sectional IC → IC inference.
- Date/state IC → paired state-difference inference.
- Date-by-horizon IC observations → overlapping and non-overlapping decay inference.
- Long/short weights → portfolio returns and exposures → net returns.
- Chronological train/validation/test splitting by successive OOS splits.
- Daily interaction coefficients → interaction inference.

`tests/unit/test_project1_operations_composable.py` checks that all 61 bridge routes are accounted for by direct contracts or an explicit grouping, alias, or typed wrapper. `tests/unit/test_project1_remaining_operations_executor.py` provides representative independent values and registration checks for the additional alpha summaries, signal transforms, conditional transforms/state summaries, cost summary, Jensen's alpha, data cleaning/panel builders, and corporate-action wrapper. The end-to-end plan paths are in `tests/e2e/test_research_pipeline.py`.

### Verification

- Focused numerical, contract, and pipeline tests: **62 passed**.
- Related regression across direct Project 1 contracts, plan execution, adapter/bridge, configured datasets, and catalogue coverage: **225 passed**.
- Full suite: **420 passed**, no skips reported.

These results do not establish statistical calibration under all dependence structures, point-in-time correctness for arbitrary datasets, freedom from look-ahead across caller-chosen split/feature order, correction for multiple testing, or numerical correctness of every generic bridge route. Those limits and the current static output-contract limitations are detailed in the registry and research validity audit.
# Project 1 Executor Extensibility Audit

> Historical tranche counts below describe the registry at that tranche. The
> current 59-contract inventory and bridge crosswalk are recorded in
> `docs/PROJECT1_REGISTRY_AND_RESEARCH_VALIDITY_AUDIT.md`.
