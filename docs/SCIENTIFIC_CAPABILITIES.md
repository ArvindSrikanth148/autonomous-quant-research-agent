# Scientific Capabilities

## Model reasoning boundaries

The opt-in adaptive workflow separates experimental design (LLM1), scientific interpretation of actual results (LLM2A), and selection of a feasible next research direction or stop (LLM2B). LLM2A is given the methods and limitations relevant to the completed experiment, not the entire operation catalog; its accepted findings and hypothesis assessments are stored independently. LLM2B receives the accepted interpretation and references to currently available capabilities and dataset resources. It cannot generate formulas or executable methodology; LLM1 remains responsible for the next `ResearchDesign`, which the trusted compiler and validator check. The architecture has deterministic regression coverage, but successful live adaptive performance remains to be established. Synthetic outcomes remain limited to the synthetic dataset and declared methodology.

## Phase 3F.7 method boundaries

The default catalog remains six templates. Its planner-facing descriptions identify that `conditional_association` reports subgroup association but does not test between-group differences; `temporal_partition` alone does not establish generalization; `ic_statistics_inference` reports an IC mean, standard error and t statistic without inventing an uncomputed p-value; and `compare_ic_evaluations` requires paired common dates. The compiler now blocks paired comparisons whose trusted date intervals are provably disjoint and leaves missing-date/sample-size checks to execution.

The live Phase 3F.7 design asked about statistical significance but used an IC-statistics template that returned a t statistic without a p-value or confidence interval. The persisted positive IC is directional evidence on this synthetic fixture; the reported session did not establish significance or real-market behavior.

## Live integration status

The six-template catalog and bounded signal-expression capabilities described below were not expanded for Phase 3F.6. In the latest live session the model selected the existing `momentum_5d` feature and a temporal partition, predictive association, IC summary, conditional association and paired comparison. The design compiled and passed `PlanValidator`, but paired comparison received disjoint discovery and validation dates and failed at runtime because it requires at least three common dates. Conditional association produced descriptive group summaries; the selected graph did not provide a test of the stated no-difference claim across liquidity states. No successful numeric result was retained. This demonstrates that valid syntax and PlanValidator acceptance do not ensure scientific or temporal compatibility. See [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

This document describes the default `ScientificTemplateRegistry()` catalog. The trusted operation registry contains additional primitives, but an operation's presence does not mean the model-facing design compiler exposes it as a general scientific procedure.

## Default scientific templates

| Template | Purpose and required inputs | Important parameters / limits |
|---|---|---|
| `predictive_association` | Evaluate a signal against the configured target; consumes a panel and signal and returns daily IC observations and summaries. | `min_observations` defaults to 3 and must be an integer >= 3. Reports daily Pearson IC and Rank IC; association is not causation or profitability. |
| `permutation_inference` | Within-date permutation test of mean cross-sectional Pearson IC; consumes panel and signal. | `n_permutations` defaults to 500, range 100–10,000; `random_seed` defaults to 42; `min_observations` defaults to 3. Depends on within-date exchangeability. |
| `conditional_association` | Compare daily predictive association across a grouping column already present in the bound panel. | Exact existing `group_column` is required; `min_observations` defaults to 3. It does not discover states or create a generated volatility regime. |
| `temporal_partition` | Create chronological discovery and validation partitions from the execution-context dataset panel. | Requires `split_date`; both partitions must contain rows. A split alone is not a model OOS evaluation, and feature point-in-time availability remains caller-declared. |
| `ic_statistics_inference` | Summarize daily IC observations with the trusted Project 1 statistic. | `ic_column` defaults to `ic`. Outputs mean, standard error and t-statistic; only returned inferential fields may be reported. |
| `compare_ic_evaluations` | Paired HAC comparison of two daily IC series over common dates. | Requires two compatible series with shared dataset, target, horizon and date sampling. `max_lag` is bounded by common dates; Newey–West/Bartlett large-sample normal inference. Cannot compare disjoint temporal partitions. |

The default catalog has six templates. `ScientificTemplateRegistry.expanded_catalog()` adds five opt-in templates: `liquidity_features`, `long_short_portfolio`, `transaction_cost_analysis`, `portfolio_risk_profile`, and `ridge_oos_evaluation`. The expanded catalog is a development/explicit selection surface, not the default six-template catalog. In particular, transaction costs require an explicit assumed rate, risk summaries inherit caller conventions, and Ridge OOS produces predictions without a general predictive test-metric operation.

## Feature construction

The `ResearchDesign.feature_transforms` list is ordered and limited to three trusted transforms:

- `returns`: registered return construction with exact source price column and requested periods; timestamp and entity grouping use execution context when applicable.
- `volume`: rolling volume features with exact volume column and configurable window, threshold and whether the current observation is excluded from its average.
- `volatility`: rolling volatility from a return column with requested windows, annualization convention, periods/year, grouping and optional lagged state.

Transforms add named columns to a feature-panel artifact. A signal using a generated column must be bound to that transformed panel (`@features`), not the original `@dataset`. Runtime validation checks columns and alignment. These are templates over trusted handlers, not an arbitrary transform language or feature-search system.

## Signal expressions

`SignalExpression` is a recursively validated AST, never generated source code. Feature leaves name numeric columns; constants are bounded numeric literals. Unary operators are `negate`, `absolute`, `rank`, `zscore`, and `log`. Binary operators are `add`, `subtract`, `multiply`, and `divide`. Rolling operators are `mean`, `std`, `sum`, `min`, and `max` with windows 2–252. Unary and rolling nodes require one child; binary nodes require two ordered children. The evaluator blocks target, timestamp and entity identity as features, preserves row alignment, and handles invalid math as missing values. Up to eight named signal definitions can be supplied and analyses select `@signal` or `@signal:NAME`.

## Data, alignment and statistical assumptions

The configured dataset must be a non-empty panel with unique columns. Dataset identity, timestamp, entity, target, feature columns and prediction horizon are supplied by trusted execution context. Operation and port contracts check structural types, semantic roles, dataset identity and alignment where declared; runtime checks verify realized feature columns and row/index alignment. The data owner must establish that the target is genuinely future-dated and that each feature was available at prediction time. The software cannot infer source timestamps or prove absence of look-ahead bias from column names alone.

Current methods cover cross-sectional IC/Rank IC, within-date permutation inference, summary inference on daily IC, paired common-date IC comparison, conditional association on an existing group, and a single chronological partition. They do not provide causal identification, generic regime discovery, arbitrary multi-horizon comparison, disjoint-period stability/equivalence inference, rolling/expanding validation, nested model evaluation, feature-selection search, general benchmark/factor inference templates, transaction-cost calibration or market impact estimation.

## Interpretation limits

Statistical evidence is limited to the selected method and sample. A small p-value does not establish economic significance or causality. Separate significance within two periods does not establish that their effects differ. Synthetic test panels establish deterministic behavior only. The exact available template/operation contracts live in `src/quant_agent/research/scientific_templates.py`, `research_design_compiler.py`, and the corresponding operation definitions.

## Demonstration dataset and workflow status

`data/demo_panel.csv` is the preserved 3,600-row, 150-date, 24-entity synthetic Phase 3F.5C panel. Its sidecar declares the one-day `future` target and exact dataset digest; the current planner request also receives the trusted minimum and maximum timestamp. The latest session persisted one failed experiment record but no successful numerical result. No claim about real-market performance is supported, and the CLI has not yet demonstrated a complete adaptive loop.
