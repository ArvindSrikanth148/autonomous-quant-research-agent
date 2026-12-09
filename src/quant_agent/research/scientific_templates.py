"""Trusted, versioned scientific templates used by ResearchDesignCompiler.

Templates describe scientific intent and the trusted operations that implement it;
the model-facing design contains template keys, never operation IDs or executor ports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from quant_agent.schemas.scientific_artifacts import ScientificPortContract
from quant_agent.schemas.execution import OperationStep


@dataclass(frozen=True)
class TemplateExpansion:
    """Trusted expansion result: concrete steps plus semantic output-to-port bindings."""

    steps: tuple[OperationStep, ...]
    outputs: Mapping[str, tuple[str, str]]


TemplateExpander = Callable[[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], TemplateExpansion]


@dataclass(frozen=True)
class ScientificTemplate:
    key: str
    version: int
    family: str
    description: str
    operation_ids: tuple[str, ...]
    requires_signal: bool = False
    parameters: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    assumptions: tuple[str, ...] = ()
    input_artifact_roles: tuple[str, ...] = ()
    output_artifact_roles: tuple[str, ...] = ()
    supported_methods: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    temporal_requirements: tuple[str, ...] = ()
    composition_interfaces: tuple[str, ...] = ()
    evidence_requirements: tuple[str, ...] = ()
    parameter_schema: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    expansion_rule: str = ""
    input_ports: Mapping[str, ScientificPortContract] = field(default_factory=lambda: MappingProxyType({}))
    output_ports: Mapping[str, ScientificPortContract] = field(default_factory=lambda: MappingProxyType({}))
    expander: TemplateExpander | None = field(default=None, compare=False, repr=False)


class ScientificTemplateRegistry:
    """Immutable initial template catalog; capability gaps remain explicit."""

    def __init__(self, templates: tuple[ScientificTemplate, ...] | None = None) -> None:
        defaults = templates or (
            ScientificTemplate("predictive_association", 1, "predictive_evaluation",
                "Evaluate a supplied signal against the configured outcome using daily cross-sectional IC.",
                ("signal.evaluate", "stats.cross_sectional_ic"), True,
                {"min_observations": "integer >= 3"}, ("Requires date-aligned panel rows and a declared future outcome.",),
                ("dataset_panel", "predictive_signal", "forward_return_target"), ("daily_ic_series", "risk_statistics"),
                ("daily Pearson IC", "daily Spearman Rank IC"),
                ("target and timestamp columns exist; date groups satisfy minimum observations",),
                ("signal and target rows/date index are runtime-aligned",),
                ("panel -> signal.evaluate -> stats.cross_sectional_ic",),
                ("daily metrics and aggregate IC values",),
                {"type": "object", "properties": {"min_observations": {"type": "integer", "minimum": 3, "default": 3}}},
                "lower_predictive_association_v1"),
            ScientificTemplate("permutation_inference", 1, "statistical_inference",
                "Test the supplied signal association against a within-date permutation null.",
                ("signal.evaluate", "stats.permutation_test"), True,
                {"n_permutations": "integer in [100, 10000]", "random_seed": "integer"},
                ("Permutation inference is conditional on the implementation's within-date exchangeability assumption.",),
                ("dataset_panel", "predictive_signal", "forward_return_target"), ("risk_statistics",),
                ("within-date permutation test of mean Pearson IC",),
                ("at least one date has enough paired signal/target values",),
                ("signal and target are aligned to the same panel artifact",),
                ("panel -> signal.evaluate -> stats.permutation_test",),
                ("observed statistic, permutation p-value, count, and seed",),
                {"type": "object", "properties": {
                    "n_permutations": {"type": "integer", "minimum": 100, "maximum": 10000, "default": 500},
                    "random_seed": {"type": "integer", "default": 42},
                    "min_observations": {"type": "integer", "minimum": 3, "default": 3}}},
                "lower_permutation_inference_v1"),
            ScientificTemplate("conditional_association", 1, "conditional_analysis",
                "Describe predictive association within a declared group; this is not a test of between-group differences.",
                ("signal.evaluate", "stats.subgroup_ic"), True,
                {"group_column": "existing dataset column", "min_observations": "integer >= 3"},
                ("The group column must exist in the bound panel.",),
                ("dataset_panel", "predictive_signal", "forward_return_target", "group_label"),
                ("conditional_comparison",), ("subgroup daily Pearson and Rank IC",),
                ("group column is an exact existing dataset column",),
                ("group labels, signal, target, and dates share the same panel rows",),
                ("panel -> signal.evaluate -> stats.subgroup_ic",),
                ("group-level daily metrics and summaries",),
                {"type": "object", "required": ["group_column"], "properties": {
                    "group_column": {"type": "string"},
                    "min_observations": {"type": "integer", "minimum": 3, "default": 3}}},
                "lower_conditional_association_v1"),
            ScientificTemplate("temporal_partition", 1, "temporal_validation",
                "Create chronological discovery and validation partitions; partitioning alone does not establish out-of-sample generalization.",
                ("validation.temporal_split",), False,
                {"split_date": "timestamp within dataset range"},
                ("A partition alone is not an out-of-sample performance estimate.",),
                ("dataset_panel",), ("chronological_train_partition", "chronological_validation_partition"),
                ("single chronological split",),
                ("split date leaves rows in both partitions",),
                ("source feature availability and target horizon are externally declared",),
                ("dataset -> discovery/validation partition -> explicitly selected analyses",),
                ("partition boundary and row counts",),
                {"type": "object", "required": ["split_date"], "properties": {
                    "split_date": {"type": "string", "format": "date-time"}}},
                "lower_temporal_partition_v1"),
            ScientificTemplate("ic_statistics_inference", 1, "statistical_inference",
                "Report IC mean, standard error and t statistic from daily observations; this method does not provide an uncomputed p-value.",
                ("p1.alpha.ic_statistics",), False,
                {"ic_column": "column name in daily IC observations"},
                ("Uses the existing Project 1 summary statistic; interpretation remains evidence-qualified.",),
                ("daily_ic_series",), ("inference_result",), ("IC mean, standard error and t statistic",),
                ("Input must be daily IC observations from a compatible predictive evaluation.",),
                ("Daily observation order and target definition must be preserved.",),
                ("ic_observations -> p1.alpha.ic_statistics",),
                ("mean IC, standard error and t statistic",),
                {"type": "object", "properties": {"ic_column": {"type": "string", "default": "ic"}}},
                "lower_ic_statistics_inference_v1"),
            ScientificTemplate("compare_ic_evaluations", 1, "statistical_comparison",
                "Compare two daily IC series by paired HAC inference on common dates; disjoint date periods cannot supply the paired sample.",
                ("stats.paired_ic_comparison",), False,
                {"max_lag": "integer from 0 to common_dates - 1"},
                ("Uses common dates and Bartlett Newey-West HAC variance with a large-sample normal approximation.",),
                ("daily_ic_series", "daily_ic_series"), ("inference_result",),
                ("paired daily IC difference with HAC uncertainty",),
                ("both inputs must share dataset, target, horizon and compatible date sampling",),
                ("date-aligned paired comparison required",),
                ("left and right IC series -> paired Newey-West comparison",),
                ("common-date count, mean difference, HAC standard error, confidence interval and p value",),
                {"type": "object", "properties": {"max_lag": {"type": "integer", "minimum": 0}}},
                "paired_ic_newey_west_v1"),
        )
        by_key = {item.key: item for item in defaults}
        if len(by_key) != len(defaults):
            raise ValueError("template keys must be unique")
        by_key = _with_generic_ports_and_expanders(by_key)
        self._templates = MappingProxyType(by_key)

    @classmethod
    def expanded_catalog(cls) -> ScientificTemplateRegistry:
        """Return the explicit development catalog; production default stays six templates."""
        catalog = cls()
        return catalog.register_many(_expanded_templates())

    def register_many(self, templates: tuple[ScientificTemplate, ...]) -> ScientificTemplateRegistry:
        """Return a catalog extended by trusted templates without compiler edits."""
        return ScientificTemplateRegistry((*self.all(), *templates))

    def get(self, key: str) -> ScientificTemplate:
        try:
            return self._templates[key]
        except KeyError as exc:
            raise ValueError(f"Unsupported scientific template: {key!r}") from exc

    def all(self) -> tuple[ScientificTemplate, ...]:
        return tuple(self._templates[key] for key in sorted(self._templates))

    def register(self, template: ScientificTemplate) -> ScientificTemplateRegistry:
        """Return a catalog extended by a trusted template without compiler edits."""
        if template.key in self._templates:
            raise ValueError(f"Scientific template already registered: {template.key!r}")
        if template.expander is None:
            raise ValueError("registered templates require a trusted expander")
        return ScientificTemplateRegistry((*self.all(), template))

    def compatible(
        self,
        *,
        available_input_roles: set[str],
        available_operation_ids: set[str],
    ) -> tuple[ScientificTemplate, ...]:
        """Return templates whose declared artifact roles and trusted ops are present."""
        return tuple(item for item in self.all()
                     if item.expander is not None and bool(item.operation_ids)
                     and set(item.input_artifact_roles).issubset(available_input_roles)
                     and set(item.operation_ids).issubset(available_operation_ids))

    def capability_gaps(self, available_operation_ids: set[str]) -> dict[str, list[str]]:
        """Report missing registered primitives for every known template."""
        gaps: dict[str, list[str]] = {}
        for item in self.all():
            absent = sorted(set(item.operation_ids) - available_operation_ids)
            if absent:
                gaps[item.key] = absent
            elif not item.operation_ids:
                gaps[item.key] = ["no trusted registered operation implements this template"]
        return gaps

    def capability_matrix(self) -> dict[str, str]:
        """State current template coverage without implying unimplemented support."""
        return {
            "data_inspection_preparation": "existing operations; not a design template",
            "feature_engineering": "trusted registry operations; no general expression template",
            "signal_generation": "bounded SignalExpression AST; no arbitrary code",
            "predictive_evaluation": "template: predictive_association",
            "statistical_inference": "template: permutation_inference",
            "conditional_analysis": "template: conditional_association",
            "temporal_validation": "template: temporal_partition; no automatic rolling evaluation",
            "modeling": "trusted Ridge operations; no design template",
            "portfolio_economic_evaluation": "trusted registry operations; no design template",
            "falsification_leakage_audit": "unsupported; no point-in-time source audit template",
        }


def _with_generic_ports_and_expanders(
    templates: Mapping[str, ScientificTemplate],
) -> dict[str, ScientificTemplate]:
    """Attach reusable contracts and trusted expanders to built-in template records."""
    from dataclasses import replace

    from quant_agent.schemas.scientific_artifacts import ScientificPortContract as Port

    panel = Port(structural_type="dataframe", semantic_role="dataset_panel",
                 accepted_semantic_roles=("feature_panel", "chronological_discovery_partition",
                                          "chronological_validation_partition"),
                 same_dataset=True, row_alignment="dataset")
    signal = Port(structural_type="series", semantic_role="predictive_signal",
                  same_dataset=True, row_alignment="exact")
    ic_observations = Port(structural_type="dataframe", semantic_role="daily_ic_series",
                           same_dataset=True, row_alignment="dataset", requires_target_identity=True,
                           requires_prediction_horizon=True)
    replacements: dict[str, ScientificTemplate] = {}

    def template(key: str, inputs: Mapping[str, Port], outputs: Mapping[str, Port], expander: TemplateExpander) -> None:
        if key in templates:
            replacements[key] = replace(templates[key], input_ports=MappingProxyType(dict(inputs)),
                                        output_ports=MappingProxyType(dict(outputs)), expander=expander)

    template("predictive_association", {"panel": panel, "signal": signal},
             {"ic_observations": ic_observations,
              "ic_summary": Port(structural_type="scalar", semantic_role="ic_summary",
                                 same_dataset=True, requires_target_identity=True)},
             _expand_predictive_association)
    template("permutation_inference", {"panel": panel, "signal": signal},
             {"inference_result": Port(structural_type="scalar", semantic_role="inference_result",
                                        same_dataset=True, requires_target_identity=True)},
             _expand_permutation_inference)
    template("conditional_association", {"panel": panel, "signal": signal},
             {"conditional_result": Port(structural_type="dataframe", semantic_role="conditional_result",
                                          same_dataset=True, requires_target_identity=True)},
             _expand_conditional_association)
    template("temporal_partition", {"panel": panel},
             {"discovery_partition": Port(structural_type="dataframe",
                                           semantic_role="chronological_discovery_partition",
                                           same_dataset=True, row_alignment="dataset",
                                           partition_provenance="discovery"),
              "validation_partition": Port(structural_type="dataframe",
                                            semantic_role="chronological_validation_partition",
                                            same_dataset=True, row_alignment="dataset",
                                            partition_provenance="validation")},
             _expand_temporal_partition)
    template("ic_statistics_inference", {"ic_observations": ic_observations},
             {"inference_result": Port(structural_type="scalar", semantic_role="inference_result",
                                        same_dataset=True, requires_target_identity=True)},
             _expand_ic_statistics)
    template("compare_ic_evaluations", {
                 "left": ic_observations, "right": ic_observations,
             },
             {"inference_result": Port(structural_type="mapping", semantic_role="inference_result",
                                        same_dataset=True, requires_target_identity=True)},
             _expand_paired_ic_comparison)
    return {key: replacements.get(key, item) for key, item in templates.items()}


def _step(step_id: str, operation: str, inputs: Mapping[str, Any], description: str) -> OperationStep:
    return OperationStep(step_id=step_id, operation=operation, inputs=dict(inputs), description=description)


def _expand_predictive_association(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    unknown = set(params) - {"min_observations"}
    if unknown:
        raise ValueError(f"Unsupported predictive_association parameters: {sorted(unknown)}")
    minimum = params.get("min_observations", 3)
    if type(minimum) is not int or minimum < 3:
        raise ValueError("min_observations must be an integer >= 3")
    step_id = f"{node}_predictive_association"
    step = _step(step_id, "stats.cross_sectional_ic", {
        "signal": inputs["signal"], "dataset": inputs["panel"],
        "target_column": ctx["target_column"], "timestamp_column": ctx["timestamp_column"],
        "min_observations": minimum,
    }, "Daily Pearson and Rank IC")
    return TemplateExpansion((step,), {"ic_observations": (step_id, "daily_metrics"),
                               "ic_summary": (step_id, "mean_ic")})


def _expand_permutation_inference(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    unknown = set(params) - {"n_permutations", "random_seed", "min_observations"}
    if unknown:
        raise ValueError(f"Unsupported permutation_inference parameters: {sorted(unknown)}")
    count, seed, minimum = params.get("n_permutations", 500), params.get("random_seed", 42), params.get("min_observations", 3)
    if type(count) is not int or not 100 <= count <= 10000 or type(seed) is not int or type(minimum) is not int or minimum < 3:
        raise ValueError("invalid permutation count, seed, or minimum observations")
    step_id = f"{node}_permutation_inference"
    step = _step(step_id, "stats.permutation_test", {
        "signal": inputs["signal"], "dataset": inputs["panel"],
        "target_column": ctx["target_column"], "timestamp_column": ctx["timestamp_column"],
        "n_permutations": count, "random_seed": seed, "min_observations": minimum,
    }, "Within-date permutation inference")
    return TemplateExpansion((step,), {"inference_result": (step_id, "permutation_p_value")})


def _expand_conditional_association(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    unknown = set(params) - {"group_column", "min_observations"}
    if unknown:
        raise ValueError(f"Unsupported conditional_association parameters: {sorted(unknown)}")
    group = params.get("group_column")
    if not isinstance(group, str) or group not in ctx["dataset"].columns:
        raise ValueError("conditional_association requires an exact existing group_column")
    minimum = params.get("min_observations", 3)
    if type(minimum) is not int or minimum < 3:
        raise ValueError("min_observations must be an integer >= 3")
    step_id = f"{node}_conditional_association"
    step = _step(step_id, "stats.subgroup_ic", {
        "signal": inputs["signal"], "dataset": inputs["panel"], "group_column": group,
        "target_column": ctx["target_column"], "timestamp_column": ctx["timestamp_column"],
        "min_observations": minimum,
    }, "Conditional daily IC")
    return TemplateExpansion((step,), {"conditional_result": (step_id, "summary")})


def _expand_temporal_partition(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    if set(params) != {"split_date"}:
        raise ValueError("temporal_partition requires only split_date")
    split = params["split_date"]
    if isinstance(split, str):
        split = datetime.fromisoformat(split.replace("Z", "+00:00"))
    if not isinstance(split, (date, datetime)):
        raise ValueError("split_date must be an ISO date or datetime")
    step_id = f"{node}_temporal_partition"
    if inputs["panel"] != {"$context": "research_dataset"}:
        raise ValueError("temporal_partition currently accepts only the execution-context dataset panel")
    step = _step(step_id, "validation.temporal_split", {
        "split_date": split.isoformat(), "timestamp_column": ctx["timestamp_column"],
    }, "Chronological discovery/validation split")
    return TemplateExpansion((step,), {"discovery_partition": (step_id, "discovery"),
                                     "validation_partition": (step_id, "validation")})


def _expand_ic_statistics(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    unknown = set(params) - {"ic_column"}
    if unknown:
        raise ValueError(f"Unsupported ic_statistics_inference parameters: {sorted(unknown)}")
    step_id = f"{node}_statistics"
    step = _step(step_id, "p1.alpha.ic_statistics", {
        "ic_df": inputs["ic_observations"], "ic_column": params.get("ic_column", "ic"),
    }, "Summarize daily IC series with trusted Project 1 statistics")
    return TemplateExpansion((step,), {"inference_result": (step_id, "t_statistic")})


def _expand_paired_ic_comparison(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
    unknown = set(params) - {"max_lag"}
    if unknown:
        raise ValueError(f"Unsupported compare_ic_evaluations parameters: {sorted(unknown)}")
    max_lag = params.get("max_lag")
    if max_lag is not None and (type(max_lag) is not int or max_lag < 0):
        raise ValueError("max_lag must be a non-negative integer")
    step_id = f"{node}_paired_ic_comparison"
    inputs_for_step = {"left": inputs["left"], "right": inputs["right"],
                       "date_column": "date", "ic_column": "ic"}
    if max_lag is not None:
        inputs_for_step["max_lag"] = max_lag
    step = _step(step_id, "stats.paired_ic_comparison", inputs_for_step,
                 "Paired daily IC difference with Bartlett Newey-West HAC inference")
    return TemplateExpansion((step,), {"inference_result": (step_id, "comparison")})


def _expanded_templates() -> tuple[ScientificTemplate, ...]:
    """Methods with stable operation outputs and explicit contracts, opt-in only."""
    from quant_agent.schemas.scientific_artifacts import ScientificPortContract as Port

    panel = Port(structural_type="dataframe", semantic_role="dataset_panel",
                 accepted_semantic_roles=("feature_panel",), same_dataset=True, row_alignment="dataset")
    signal = Port(structural_type="series", semantic_role="predictive_signal", same_dataset=True,
                  row_alignment="exact")
    series = lambda role: Port(structural_type="series", semantic_role=role, same_dataset=True,
                               row_alignment="exact")
    dfout = lambda role: Port(structural_type="dataframe", semantic_role=role, same_dataset=True,
                              row_alignment="dataset")

    def make(key: str, family: str, purpose: str, operations: tuple[str, ...],
             inputs: Mapping[str, Port], outputs: Mapping[str, Port], expander: TemplateExpander,
             parameters: Mapping[str, Any], assumptions: tuple[str, ...] = ()) -> ScientificTemplate:
        return ScientificTemplate(key, 1, family, purpose, operations,
            requires_signal="signal" in inputs, parameters={k: str(v) for k, v in parameters.items()},
            assumptions=assumptions, input_artifact_roles=tuple(p.semantic_role for p in inputs.values()),
            output_artifact_roles=tuple(p.semantic_role for p in outputs.values()),
            parameter_schema={"type": "object", "properties": dict(parameters)},
            expansion_rule=f"lower_{key}_v1", input_ports=MappingProxyType(dict(inputs)),
            output_ports=MappingProxyType(dict(outputs)), expander=expander)

    def expand_liquidity(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
        allowed = {"price_column", "volume_column", "return_column", "turnover_column", "window", "exclude_current_from_average"}
        if set(params) - allowed: raise ValueError(f"unsupported liquidity_features parameters: {sorted(set(params)-allowed)}")
        price, volume = params.get("price_column"), params.get("volume_column")
        if not isinstance(price, str) or price not in ctx["dataset"] or not isinstance(volume, str) or volume not in ctx["dataset"]:
            raise ValueError("price_column and volume_column must name existing dataset columns")
        window = params.get("window", 20)
        if type(window) is not int or not 1 <= window <= 252: raise ValueError("window must be an integer in [1, 252]")
        returns_id=f"{node}_returns"
        returns=_step(returns_id,"p1.features.returns",{"panel":inputs["panel"],"price_column":price,"periods":[1],
            "date_column":ctx["timestamp_column"],"group_column":ctx["entity_column"]},"Create trusted one-period return required by Amihud")
        sid=f"{node}_liquidity"
        step=_step(sid,"p1.features.liquidity",{"panel":{"$ref":f"{returns_id}.data"},"price_column":price,"volume_column":volume,
            "return_column":"return_1d","window":window,"date_column":ctx["timestamp_column"],"group_column":ctx["entity_column"],
            "exclude_current_from_average":params.get("exclude_current_from_average",False),
            **({"return_column":params["return_column"]} if "return_column" in params else {}),
            **({"turnover_column":params["turnover_column"]} if "turnover_column" in params else {})},"Trusted liquidity feature engineering")
        return TemplateExpansion((returns,step),{"feature_panel":(sid,"data")})

    def expand_portfolio(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
        allowed={"signal_column","return_column","n_quantiles","gross_exposure"}
        if set(params)-allowed: raise ValueError(f"unsupported long_short_portfolio parameters: {sorted(set(params)-allowed)}")
        sig, ret=params.get("signal_column"),params.get("return_column")
        if not isinstance(sig,str) or sig not in ctx["dataset"] or not isinstance(ret,str) or ret not in ctx["dataset"]: raise ValueError("signal_column and return_column must be exact existing columns")
        q=params.get("n_quantiles",10); gross=params.get("gross_exposure",1.0)
        if type(q) is not int or q<2: raise ValueError("n_quantiles must be an integer >= 2")
        if type(gross) not in (float,int) or not 0 < float(gross) <= 2: raise ValueError("gross_exposure must be in (0, 2]")
        sid=f"{node}_portfolio"
        build=_step(sid,"p1.portfolio.build_equal_weight_long_short",{"panel":inputs["panel"],"signal_column":sig,
            "return_column":ret,"date_column":ctx["timestamp_column"],"group_column":ctx["entity_column"],
            "n_quantiles":q,"gross_exposure":float(gross)},"Equal-weight long-short portfolio construction")
        turn_id=f"{node}_turnover"
        turn=_step(turn_id,"p1.portfolio.calculate_turnover",{"weights":{"$ref":f"{sid}.result_1"},
            "date_column":ctx["timestamp_column"],"group_column":ctx["entity_column"]},"Portfolio turnover")
        return TemplateExpansion((build,turn),{"weights":(sid,"result_1"),"gross_returns":(sid,"portfolio_returns"),"turnover":(turn_id,"turnover")})

    def expand_costs(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
        if set(params)-{"cost_rate"}: raise ValueError("unsupported transaction_cost_analysis parameters")
        rate=params.get("cost_rate")
        if type(rate) not in (int,float) or not 0 <= float(rate) <= 1: raise ValueError("cost_rate must be an explicit decimal in [0, 1]")
        sid=f"{node}_costs"; net=f"{node}_net_returns"
        cost=_step(sid,"p1.costs.transaction_costs",{"turnover":inputs["turnover"],"cost_rate":float(rate)},"Apply explicitly supplied transaction-cost rate")
        netstep=_step(net,"p1.costs.net_returns",{"gross_returns":inputs["gross_returns"],"turnover":inputs["turnover"],"cost_rate":float(rate)},"Compute net portfolio returns")
        return TemplateExpansion((cost,netstep),{"costs":(sid,"series"),"net_returns":(net,"series")})

    def expand_risk(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
        if set(params)-{"periods_per_year","target_return"}: raise ValueError("unsupported portfolio_risk_profile parameters")
        ppy=params.get("periods_per_year",252); target=params.get("target_return",0.0)
        if type(ppy) is not int or ppy<1 or type(target) not in (int,float): raise ValueError("invalid risk annualization or target_return")
        steps=tuple(_step(f"{node}_{name}",op,{"returns":inputs["returns"],**({"periods_per_year":ppy} if name=="volatility" else {}),**({"target_return":float(target),"periods_per_year":ppy} if name=="sortino" else {})},desc)
            for name,op,desc in (("drawdown","p1.risk.max_drawdown","Maximum drawdown"),("volatility","p1.risk.portfolio_volatility","Annualized portfolio volatility"),("sortino","p1.risk.sortino","Annualized Sortino ratio")))
        return TemplateExpansion(steps,{})

    def expand_ridge(node: str, params: Mapping[str, Any], inputs: Mapping[str, Any], ctx: Mapping[str, Any]) -> TemplateExpansion:
        allowed={"feature_columns","validation_start","test_start","alphas","prediction_column","n_quantiles","gross_exposure"}
        if set(params)-allowed: raise ValueError(f"unsupported ridge_oos_evaluation parameters: {sorted(set(params)-allowed)}")
        features=params.get("feature_columns")
        if not isinstance(features,list) or not features or len(set(features))!=len(features): raise ValueError("feature_columns must be a non-empty unique list")
        if not set(features).issubset(ctx["dataset"].columns) or set(features)&{ctx["target_column"],ctx["timestamp_column"],ctx["entity_column"]}:
            raise ValueError("feature_columns must be existing numeric predictors, excluding target and identity columns")
        validation_start=params.get("validation_start"); test_start=params.get("test_start")
        if not isinstance(validation_start,str) or not isinstance(test_start,str) or pd.Timestamp(validation_start)>=pd.Timestamp(test_start):
            raise ValueError("validation_start and test_start must be ISO dates in chronological order")
        alphas=params.get("alphas",[0.01,0.1,1.0,10.0])
        if not isinstance(alphas,list) or not alphas or any(type(a) not in (int,float) or not np.isfinite(a) or a<=0 for a in alphas): raise ValueError("alphas must be finite positive numbers")
        sid=f"{node}_outer_split"; inner=f"{node}_inner_split"; fit=f"{node}_fit"; pred=f"{node}_predict"
        steps=(
            _step(sid,"p1.validation.oos_split",{"panel":inputs["panel"],"split_date":test_start,"date_column":ctx["timestamp_column"]},"Reserve final chronological test partition"),
            _step(inner,"p1.validation.oos_split",{"panel":{"$ref":f"{sid}.result_1"},"split_date":validation_start,"date_column":ctx["timestamp_column"]},"Create chronological training and model-selection partitions"),
            _step(fit,"model.fit_ridge",{"train_df":{"$ref":f"{inner}.result_1"},"validation_df":{"$ref":f"{inner}.result_2"},
                "feature_columns":features,"target_column":ctx["target_column"],"date_column":ctx["timestamp_column"],"alphas":alphas},"Select Ridge penalty on validation data and refit on development data"),
            _step(pred,"model.predict_ridge",{"model":{"$ref":f"{fit}.model"},"panel":{"$ref":f"{sid}.result_2"},
                "date_column":ctx["timestamp_column"],"output_column":params.get("prediction_column","prediction")},"Apply frozen Ridge model to reserved test partition"),
        )
        return TemplateExpansion(steps,{"model":(fit,"model"),"predictions":(pred,"data")})

    return (
        make("liquidity_features","feature_engineering","Add trusted rolling liquidity measures to a panel, deriving one-period return as required.",("p1.features.returns","p1.features.liquidity"),{"panel":panel},{"feature_panel":dfout("feature_panel")},expand_liquidity,
             {"price_column":{"type":"string"},"volume_column":{"type":"string"},"return_column":{"type":"string"},"window":{"type":"integer","minimum":1,"maximum":252,"default":20},"exclude_current_from_average":{"type":"boolean","default":False}}),
        make("long_short_portfolio","portfolio_construction","Construct equal-weight quantile long-short holdings, returns and turnover from an existing panel signal column.",("p1.portfolio.build_equal_weight_long_short","p1.portfolio.calculate_turnover"),{"panel":panel},
             {"weights":dfout("portfolio_weights"),"gross_returns":series("portfolio_returns"),"turnover":series("portfolio_turnover")},expand_portfolio,
             {"signal_column":{"type":"string"},"return_column":{"type":"string"},"n_quantiles":{"type":"integer","minimum":2,"default":10},"gross_exposure":{"type":"number","exclusiveMinimum":0,"maximum":2,"default":1.0}}),
        make("transaction_cost_analysis","economic_evaluation","Apply a declared per-unit-turnover cost assumption and calculate net returns.",("p1.costs.transaction_costs","p1.costs.net_returns"),
             {"gross_returns":series("portfolio_returns"),"turnover":series("portfolio_turnover")},{"costs":series("transaction_costs"),"net_returns":series("net_portfolio_returns")},expand_costs,
             {"cost_rate":{"type":"number","minimum":0,"maximum":1}},
             ("Cost rate is an explicit assumption; the template does not source or calibrate it.",)),
        make("portfolio_risk_profile","risk_analysis","Summarize drawdown, annualized volatility and Sortino ratio for a return series.",("p1.risk.max_drawdown","p1.risk.portfolio_volatility","p1.risk.sortino"),
             {"returns":series("portfolio_returns")},{},expand_risk,
             {"periods_per_year":{"type":"integer","minimum":1,"default":252},"target_return":{"type":"number","default":0.0}},
             ("Annualization and target return are caller-supplied conventions; scalar outputs remain experiment evidence, not typed reusable ports.",)),
        make("ridge_oos_evaluation","predictive_modeling","Select Ridge regularization chronologically, refit on development data, and predict a later reserved test partition.",("p1.validation.oos_split","model.fit_ridge","model.predict_ridge"),
             {"panel":panel},{"model":Port(structural_type="mapping",semantic_role="fitted_model",same_dataset=True),"predictions":dfout("predictions")},expand_ridge,
             {"feature_columns":{"type":"array","items":{"type":"string"},"minItems":1},"validation_start":{"type":"string","format":"date"},"test_start":{"type":"string","format":"date"},"alphas":{"type":"array","items":{"type":"number","exclusiveMinimum":0},"default":[0.01,0.1,1.0,10.0]},"prediction_column":{"type":"string","default":"prediction"}},
             ("This template outputs predictions but does not calculate predictive test metrics; the trusted model operations expose no general score operation. Point-in-time feature availability is caller-declared.",)),
    )
