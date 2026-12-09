from __future__ import annotations

from collections import deque
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.research_design import ResearchDesign
from quant_agent.schemas.research_records import DatasetReference, HypothesisRecord, ResearchSessionRecord


def _context() -> ExecutionContext:
    rows = []
    for day_index, day in enumerate(pd.date_range("2024-01-01", periods=40)):
        for entity_index in range(8):
            signal = entity_index + np.sin(day_index / 3) * 0.1
            close = 100 + day_index * 0.2 + entity_index
            volume = 1000 + ((day_index * 7 + entity_index * 13) % 47) * 20
            rows.append({
                "timestamp": day, "entity": f"E{entity_index}", "signal": signal,
                "Close": close, "Volume": volume,
                "target": 0.002 * signal + 0.0001 * entity_index + 0.00001 * day_index,
                "regime": "calm" if day_index < 20 else "stress",
            })
    panel = pd.DataFrame(rows)
    panel.attrs["prediction_horizon"] = "one business day"
    panel.attrs["prediction_timing"] = "dataset declared"
    return ExecutionContext(
        dataset=panel, dataset_id="phase2c-design-flow-panel-v1",
        feature_columns=["signal", "Close", "Volume"], target_column="target",
        timestamp_column="timestamp", entity_column="entity",
    )


class _QueuedModel:
    def __init__(self, designs: list[ResearchDesign]) -> None:
        self.designs = deque(designs)
        self.prompts: list[object] = []

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(self._respond)

    def _respond(self, prompt):
        self.prompts.append(prompt)
        return {"raw": AIMessage(content=""), "parsed": self.designs.popleft(), "parsing_error": None}


def test_four_diverse_designs_execute_through_service_compiler_executor_and_lifecycle(tmp_path) -> None:
    context = _context()
    session_id = "phase2c-four-designs"
    now = datetime.now(UTC)
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "session.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(ResearchSessionRecord(
        research_session_id=session_id,
        objective="Explore predictive signal structure and evaluate its stability and conditions.",
        dataset_references=[DatasetReference(
            dataset_id=context.dataset_id, quality_assessment_status="not_assessed",
            quality_findings=[], provenance_status="unknown",
        )],
        hypotheses=[HypothesisRecord(
            hypothesis_id="phase2c-hypothesis", statement="Available features contain predictive information.",
            status="testing",
        )],
        assumptions=[], uncertainties=[], limitations=[], unresolved_questions=[],
        remaining_execution_budget=8, stopping_conditions=["Stop after the planned deterministic evaluations."],
        created_at=now, updated_at=now,
    ))
    designs = [
        ResearchDesign(
            question="Does a reversal and abnormal-volume composite associate with the next-day outcome?",
            signal={"kind": "binary", "operator": "multiply", "children": [
                {"kind": "unary", "operator": "negate", "children": [
                    {"kind": "feature", "feature": "return_3d"}]},
                {"kind": "unary", "operator": "log", "children": [
                    {"kind": "feature", "feature": "volume_ratio"}]},
            ]},
            feature_transforms=[
                {"template": "returns", "parameters": {"price_column": "Close", "periods": [3]}},
                {"template": "volume", "parameters": {"volume_column": "Volume", "window": 5}},
            ],
            analyses=[
                {"label": "association", "template": "predictive_association"},
                {"label": "null_test", "template": "permutation_inference",
                 "parameters": {"n_permutations": 100, "random_seed": 23}},
            ],
        ),
        ResearchDesign(
            question="Do opposite signal definitions have different mean daily IC?",
            signal_definitions={
                "positive": {"kind": "feature", "feature": "signal"},
                "negative": {"kind": "unary", "operator": "negate", "children": [
                    {"kind": "feature", "feature": "signal"}]},
            },
            analyses=[
                {"label": "positive_eval", "template": "predictive_association",
                 "inputs": {"signal": "@signal:positive"}},
                {"label": "negative_eval", "template": "predictive_association",
                 "inputs": {"signal": "@signal:negative"}},
                {"label": "paired_test", "template": "compare_ic_evaluations",
                 "inputs": {"left": "positive_eval.ic_observations",
                            "right": "negative_eval.ic_observations"}},
            ],
        ),
        ResearchDesign(
            question="Does the predictive association vary between the supplied regimes?",
            signal={"kind": "feature", "feature": "signal"},
            analyses=[{"template": "conditional_association",
                       "parameters": {"group_column": "regime"}}],
        ),
        ResearchDesign(
            question="Does the supplied signal associate with the outcome in a later chronological partition?",
            signal={"kind": "feature", "feature": "signal"},
            analyses=[
                {"label": "split", "template": "temporal_partition",
                 "parameters": {"split_date": "2024-01-21"}},
                {"label": "later_eval", "template": "predictive_association",
                 "source": "validation_partition"},
            ],
        ),
    ]
    model = _QueuedModel(designs)
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")

    executed = []
    for index in range(4):
        prepared = service.prepare_plan(
            session_id, objective="Explore predictive signal structure and evaluate its stability and conditions.",
            context="Use the declared panel, observed history, and verified artifacts where appropriate.",
            execution_context=context,
        )
        assert prepared.planning_trace["opaque_operation_ids_exposed"] == 0
        assert prepared.planning_trace["persistent_infrastructure_ids_exposed"] == 0
        result = service.execute_prepared_plan(
            session_id, prepared, context, hypothesis_ids=["phase2c-hypothesis"],
            objective="Explore predictive signal structure and evaluate its stability and conditions.",
        )
        executed.append(result.experiments[-1])

    assert len(model.prompts) == 4
    assert all(experiment.execution_status == "succeeded" for experiment in executed)
    assert all(experiment.evidence_ids for experiment in executed)
    assert len({experiment.experiment_id for experiment in executed}) == 4
    assert any(step.operation == "stats.paired_ic_comparison" for step in executed[1].plan.steps)
    assert len([step for step in executed[1].plan.steps if step.operation == "signal.evaluate"]) == 2
    assert any(step.operation == "stats.subgroup_ic" for step in executed[2].plan.steps)
    assert any(step.operation == "validation.temporal_split" for step in executed[3].plan.steps)
    assert any(ref.scientific_metadata and ref.scientific_metadata.semantic_role == "daily_ic_series"
               for experiment in executed for ref in experiment.output_artifacts)
    assert lifecycle.reconcile_artifacts()["digest_mismatches"] == []
