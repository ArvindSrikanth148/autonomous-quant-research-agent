from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.research_design_compiler import (
    ScientificGraphError,
    compile_research_design,
)
from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
from quant_agent.research.research_memory import render_research_memory
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.execution import ExperimentPlan, OperationStep
from quant_agent.schemas.research_design import ResearchDesign
from quant_agent.schemas.research_records import (
    DatasetReference,
    HypothesisRecord,
    ResearchSessionRecord,
)
from quant_agent.schemas.scientific_artifacts import ScientificGraphBinding
from quant_agent.schemas.signal import SignalExpression


def _panel() -> pd.DataFrame:
    rows = []
    for di, date in enumerate(pd.date_range("2024-01-01", periods=24)):
        for ei in range(8):
            signal = float(ei - 3.5) + 0.03 * (di % 4)
            rows.append({
                "timestamp": date, "entity": f"E{ei}", "signal": signal,
                "target": 0.004 * signal + 0.0002 * (ei % 3) + 0.0001 * di,
            })
    frame = pd.DataFrame(rows)
    frame.attrs["prediction_horizon"] = "one business day"
    frame.attrs["prediction_timing"] = "dataset declared"
    return frame


def _context(frame: pd.DataFrame | None = None) -> ExecutionContext:
    return ExecutionContext(
        dataset=frame if frame is not None else _panel(), dataset_id="phase2b-panel-v1",
        feature_columns=["signal"], target_column="target", timestamp_column="timestamp",
        entity_column="entity",
    )


def _lifecycle(tmp_path, *, budget: int = 8) -> tuple[ResearchLifecycle, str]:
    session_id = f"phase2b-{uuid4().hex}"
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    now = datetime.now(UTC)
    lifecycle.initialize(ResearchSessionRecord(
        research_session_id=session_id,
        objective="Study whether the supplied feature predicts a declared future outcome.",
        dataset_references=[DatasetReference(
            dataset_id="phase2b-panel-v1", quality_assessment_status="not_assessed",
            quality_findings=[], provenance_status="unknown",
        )],
        hypotheses=[HypothesisRecord(
            hypothesis_id="phase2b-hypothesis", statement="The signal is associated with the target.",
            status="testing",
        )],
        assumptions=[], uncertainties=[], limitations=[], unresolved_questions=[],
        remaining_execution_budget=budget, stopping_conditions=["Stop when the budget is exhausted."],
        created_at=now, updated_at=now,
    ))
    return lifecycle, session_id


def _initial_plan(*, split: bool = False) -> ExperimentPlan:
    if split:
        return ExperimentPlan(
            name="Persist temporal partitions",
            research_question="Create a deterministic chronological partition for later analysis.",
            dataset_id="phase2b-panel-v1",
            steps=[OperationStep(
                step_id="partition", operation="validation.temporal_split",
                inputs={"split_date": "2024-01-16", "timestamp_column": "timestamp"},
            )],
            output_steps=["partition"],
        )
    return ExperimentPlan(
        name="Create retained signal and daily IC observations",
        research_question="Evaluate the feature and retain its signal and daily IC observations.",
        dataset_id="phase2b-panel-v1",
        steps=[
            OperationStep(
                step_id="signal", operation="signal.evaluate",
                inputs={"expression": SignalExpression(kind="feature", feature="signal").model_dump(mode="json"),
                        "feature_columns": ["signal"], "timestamp_column": "timestamp",
                        "entity_column": "entity"},
            ),
            OperationStep(
                step_id="ic", operation="stats.cross_sectional_ic",
                inputs={"signal": {"$ref": "signal.signal"}, "target_column": "target",
                        "timestamp_column": "timestamp"}, depends_on=["signal"],
            ),
        ],
        output_steps=["signal", "ic"],
    )


def _execute(lifecycle, session_id, plan, context, *, trace=None):
    return lifecycle.execute(
        session_id, plan, context, hypothesis_ids=["phase2b-hypothesis"],
        objective=plan.research_question, planning_trace=trace or {},
    )


def _artifact_bindings(lifecycle, session_id, context):
    from quant_agent.research.research_lifecycle import _artifact_row_domain, _frame_fingerprint

    candidates = lifecycle.discover_scientific_artifacts(session_id, dataset_id=context.dataset_id)
    aliases = {}
    resources = {}
    for index, item in enumerate(sorted(candidates, key=lambda x: (
        x["metadata"].semantic_role, x["reference"].artifact_id,
    )), start=1):
        alias = f"A{index}"
        meta = item["metadata"]
        resource = f"scientific_artifact_{alias}"
        binding = ScientificGraphBinding(
            reference=f"@artifact:{alias}", structural_type=meta.structural_type,
            semantic_role=meta.semantic_role, dataset_id=meta.dataset_id,
            dataset_fingerprint=meta.dataset_fingerprint,
            alignment_key=meta.row_domain_identity,
            row_alignment="exact" if meta.semantic_role == "predictive_signal" else "dataset",
            target_identity=meta.target_identity, prediction_horizon=meta.prediction_horizon,
            partition_provenance=meta.partition_provenance,
            signal_identity=meta.signal_identity,
            availability_assumption=meta.availability_assumption,
        )
        aliases[alias] = {"resource_name": resource, "binding": binding,
                          "descriptor": item["descriptor"], "metadata": meta,
                          "status": item["status"]}
        if item["status"] == "available" and meta.dataset_id == context.dataset_id:
            resources[resource] = item["payload"]
    return candidates, aliases, resources, _frame_fingerprint(context.dataset), _artifact_row_domain(context.dataset, context)


def test_cross_experiment_ic_statistics_uses_retained_observations_after_restart(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(), context)
    first_experiment = first.experiments[0]
    ic_ref = next(item for item in first_experiment.output_artifacts
                  if item.scientific_metadata and item.scientific_metadata.semantic_role == "daily_ic_series")
    assert first_experiment.execution_status == "succeeded"
    assert ic_ref.scientific_metadata.producing_operation == "stats.cross_sectional_ic"

    # Simulate process restart: no in-memory artifact object is reused.
    restarted = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"), build_default_executor()
    )
    current = restarted.get(session_id)
    candidate, = [item for item in restarted.discover_scientific_artifacts(
        session_id, dataset_id=context.dataset_id
    ) if item["reference"].artifact_id == ic_ref.artifact_id]
    assert candidate["status"] == "available"
    daily = candidate["payload"]
    independently_expected_mean = float(daily["ic"].mean())
    independently_expected_t = independently_expected_mean / (
        float(daily["ic"].std(ddof=1)) / np.sqrt(len(daily))
    )
    _, artifact_bindings, resources, fingerprint, row_domain = _artifact_bindings(
        restarted, session_id, context
    )
    alias = next(key for key, value in artifact_bindings.items()
                 if value["metadata"].semantic_role == "daily_ic_series")
    design = ResearchDesign(
        question="Summarize the previously measured daily IC observations.",
        analyses=[{"template": "ic_statistics_inference", "inputs": {
            "ic_observations": f"@artifact:{alias}"
        }}],
    )
    executor_context = ExecutionContext(
        dataset=context.dataset, dataset_id=context.dataset_id,
        feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        context_resources=resources,
    )
    compilation = compile_research_design(
        design, restarted.operation_registry, dataset=context.dataset,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns,
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column, artifact_bindings=artifact_bindings,
        dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
        prediction_horizon="one business day",
    )
    trace = {"selected_templates": list(compilation.selected_templates),
             "consumed_scientific_artifacts": [{
                 "artifact_id": ic_ref.artifact_id, "local_reference": f"@artifact:{alias}",
                 "input_role": "ic_observations", "producing_experiment_id": first_experiment.experiment_id,
             }]}
    result = _execute(restarted, session_id, compilation.plan, executor_context, trace=trace)
    second = result.experiments[-1]
    assert second.execution_status == "succeeded"
    assert [step.operation for step in second.plan.steps] == ["p1.alpha.ic_statistics"]
    assert second.consumed_artifact_ids == [ic_ref.artifact_id]
    assert second.parent_experiment_ids == []  # scientific dependencies are recorded separately
    result_mapping = second.outputs[second.plan.steps[0].step_id]
    assert result_mapping["mean_ic"] == pytest.approx(independently_expected_mean)
    assert result_mapping["t_statistic"] == pytest.approx(independently_expected_t)
    assert second.planning_trace["consumed_scientific_artifacts"][0]["input_role"] == "ic_observations"
    assert second.input_artifacts[-1].artifact_id == ic_ref.artifact_id


def test_cross_experiment_signal_is_reused_in_a_different_analysis(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(), context)
    prior = first.experiments[0]
    candidates, bindings, resources, fingerprint, row_domain = _artifact_bindings(lifecycle, session_id, context)
    signal_item = next(item for item in candidates
                       if item["metadata"].semantic_role == "predictive_signal")
    alias = next(key for key, value in bindings.items()
                 if value["metadata"].semantic_role == "predictive_signal")
    retained_signal = signal_item["payload"]
    design = ResearchDesign(
        question="Test the retained signal against a within-date permutation null.",
        analyses=[{"template": "permutation_inference", "inputs": {
            "panel": "@dataset", "signal": f"@artifact:{alias}"
        }, "parameters": {"n_permutations": 100, "random_seed": 19}}],
    )
    compilation = compile_research_design(
        design, lifecycle.operation_registry, dataset=context.dataset,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns,
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column, artifact_bindings=bindings,
        dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
    )
    assert "signal.evaluate" not in [step.operation for step in compilation.plan.steps]
    trace = {"selected_templates": list(compilation.selected_templates),
             "consumed_scientific_artifacts": [{
                 "artifact_id": signal_item["reference"].artifact_id,
                 "local_reference": f"@artifact:{alias}", "input_role": "signal",
                 "producing_experiment_id": prior.experiment_id,
             }]}
    second = _execute(
        lifecycle, session_id, compilation.plan,
        ExecutionContext(
            dataset=context.dataset, dataset_id=context.dataset_id,
            feature_columns=context.feature_columns, target_column=context.target_column,
            timestamp_column=context.timestamp_column, entity_column=context.entity_column,
            context_resources=resources,
        ), trace=trace,
    ).experiments[-1]
    assert second.execution_status == "succeeded"
    assert second.outputs[second.plan.steps[0].step_id]["permutations"] == 100
    assert second.consumed_artifact_ids == [signal_item["reference"].artifact_id]
    assert len(retained_signal) == len(context.dataset)


def test_cross_experiment_validation_partition_is_reused_without_resplitting(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(split=True), context)
    partition_exp = first.experiments[0]
    candidates, bindings, resources, fingerprint, row_domain = _artifact_bindings(lifecycle, session_id, context)
    item = next(item for item in candidates
                if item["metadata"].semantic_role == "chronological_validation_partition")
    alias = next(key for key, value in bindings.items()
                 if value["metadata"].semantic_role == "chronological_validation_partition")
    validation = item["payload"]
    assert validation["timestamp"].min() >= pd.Timestamp("2024-01-16")
    design = ResearchDesign(
        question="Evaluate the feature on the exact retained validation partition.",
        signal={"kind": "feature", "feature": "signal"},
        analyses=[{"template": "predictive_association", "inputs": {
            "panel": f"@artifact:{alias}", "signal": "@signal"
        }}],
    )
    compilation = compile_research_design(
        design, lifecycle.operation_registry, dataset=context.dataset,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns,
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column, artifact_bindings=bindings,
        dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
    )
    assert "validation.temporal_split" not in [step.operation for step in compilation.plan.steps]
    trace = {"selected_templates": list(compilation.selected_templates),
             "consumed_scientific_artifacts": [{
                 "artifact_id": item["reference"].artifact_id, "local_reference": f"@artifact:{alias}",
                 "input_role": "panel", "producing_experiment_id": partition_exp.experiment_id,
             }]}
    result = _execute(
        lifecycle, session_id, compilation.plan,
        ExecutionContext(
            dataset=context.dataset, dataset_id=context.dataset_id,
            feature_columns=context.feature_columns, target_column=context.target_column,
            timestamp_column=context.timestamp_column, entity_column=context.entity_column,
            context_resources=resources,
        ), trace=trace,
    )
    second = result.experiments[-1]
    daily_ref = next(ref for ref in second.output_artifacts
                     if ref.scientific_metadata and ref.scientific_metadata.semantic_role == "daily_ic_series")
    daily = lifecycle.store.load_frame(daily_ref)
    assert pd.Timestamp(daily["date"].min()) >= pd.Timestamp("2024-01-16")
    assert len(daily) == validation["timestamp"].nunique()
    assert second.consumed_artifact_ids == [item["reference"].artifact_id]


def test_mixed_local_and_persisted_inputs_compose_in_one_scientific_graph(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(), context)
    candidates, bindings, resources, fingerprint, row_domain = _artifact_bindings(lifecycle, session_id, context)
    signal = next(item for item in candidates if item["metadata"].semantic_role == "predictive_signal")
    alias = next(key for key, item in bindings.items() if item["metadata"].semantic_role == "predictive_signal")
    design = ResearchDesign(
        question="Compare two independent analyses using retained and newly evaluated signals.",
        signal={"kind": "feature", "feature": "signal"},
        analyses=[
            {"template": "permutation_inference", "label": "retained", "inputs": {
                "panel": "@dataset", "signal": f"@artifact:{alias}"
            }, "parameters": {"n_permutations": 100, "random_seed": 3}},
            {"template": "predictive_association", "label": "new", "inputs": {
                "panel": "@dataset", "signal": "@signal"
            }},
        ],
    )
    compilation = compile_research_design(
        design, lifecycle.operation_registry, dataset=context.dataset,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns,
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column, artifact_bindings=bindings,
        dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
    )
    assert compilation.graph_order == ("retained", "new")
    assert any(step.operation == "signal.evaluate" for step in compilation.plan.steps)
    assert any(step.operation == "stats.permutation_test" for step in compilation.plan.steps)
    trace = {"selected_templates": list(compilation.selected_templates),
             "consumed_scientific_artifacts": [{
                 "artifact_id": signal["reference"].artifact_id, "local_reference": f"@artifact:{alias}",
                 "input_role": "signal", "producing_experiment_id": first.experiments[0].experiment_id,
             }]}
    result = _execute(
        lifecycle, session_id, compilation.plan,
        ExecutionContext(
            dataset=context.dataset, dataset_id=context.dataset_id,
            feature_columns=context.feature_columns, target_column=context.target_column,
            timestamp_column=context.timestamp_column, entity_column=context.entity_column,
            context_resources=resources,
        ), trace=trace,
    )
    assert result.experiments[-1].execution_status == "succeeded"


def test_unknown_or_incompatible_artifact_references_fail_before_execution(tmp_path):
    lifecycle, _session_id = _lifecycle(tmp_path)
    context = _context()
    design = ResearchDesign(
        question="Summarize a referenced artifact that is not in this invocation.",
        analyses=[{"template": "ic_statistics_inference", "inputs": {
            "ic_observations": "@artifact:A9"
        }}],
    )
    with pytest.raises(ScientificGraphError, match="Unknown or unavailable") as error:
        compile_research_design(
            design, lifecycle.operation_registry, dataset=context.dataset,
            dataset_id=context.dataset_id, feature_columns=context.feature_columns,
            target_column=context.target_column, timestamp_column=context.timestamp_column,
            entity_column=context.entity_column, artifact_bindings={},
        )
    assert error.value.code == "UNKNOWN_ARTIFACT_REFERENCE"


def test_scientific_artifact_compatibility_rejects_target_horizon_and_dataset_mismatch(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    _execute(lifecycle, session_id, _initial_plan(), context)
    _candidates, bindings, _resources, fingerprint, row_domain = _artifact_bindings(
        lifecycle, session_id, context
    )
    alias = next(key for key, value in bindings.items()
                 if value["metadata"].semantic_role == "daily_ic_series")
    design = ResearchDesign(
        question="Summarize the prior daily IC observations.",
        analyses=[{"template": "ic_statistics_inference", "inputs": {
            "ic_observations": f"@artifact:{alias}"
        }}],
    )

    target_binding = dict(bindings)
    target_binding[alias] = dict(bindings[alias])
    target_binding[alias]["binding"] = bindings[alias]["binding"].model_copy(
        update={"target_identity": "different_target"}
    )
    with pytest.raises(ScientificGraphError) as target_error:
        compile_research_design(
            design, lifecycle.operation_registry, dataset=context.dataset,
            dataset_id=context.dataset_id, feature_columns=context.feature_columns,
            target_column=context.target_column, timestamp_column=context.timestamp_column,
            entity_column=context.entity_column, artifact_bindings=target_binding,
            dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
            prediction_horizon="one business day",
        )
    assert target_error.value.code == "INCOMPATIBLE_TARGET"

    with pytest.raises(ScientificGraphError) as horizon_error:
        compile_research_design(
            design, lifecycle.operation_registry, dataset=context.dataset,
            dataset_id=context.dataset_id, feature_columns=context.feature_columns,
            target_column=context.target_column, timestamp_column=context.timestamp_column,
            entity_column=context.entity_column, artifact_bindings=bindings,
            dataset_fingerprint=fingerprint, dataset_row_domain_identity=row_domain,
            prediction_horizon="five business days",
        )
    assert horizon_error.value.code == "INCOMPATIBLE_HORIZON"

    with pytest.raises(ScientificGraphError) as dataset_error:
        compile_research_design(
            design, lifecycle.operation_registry, dataset=context.dataset,
            dataset_id=context.dataset_id, feature_columns=context.feature_columns,
            target_column=context.target_column, timestamp_column=context.timestamp_column,
            entity_column=context.entity_column, artifact_bindings=bindings,
            dataset_fingerprint="another-dataset-fingerprint",
            dataset_row_domain_identity=row_domain, prediction_horizon="one business day",
        )
    assert dataset_error.value.code == "INCOMPATIBLE_DATASET"


def test_missing_and_corrupt_payloads_are_unavailable_and_session_scoped(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path / "source")
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(), context)
    ref = next(item for item in first.experiments[0].output_artifacts
               if item.scientific_metadata and item.scientific_metadata.semantic_role == "daily_ic_series")
    other_lifecycle, other_id = _lifecycle(tmp_path / "other")
    assert other_lifecycle.discover_scientific_artifacts(
        other_id, dataset_id=context.dataset_id
    ) == []

    ref_path = lifecycle.store._safe_path(ref.uri)
    ref_path.write_bytes(b"corrupted scientific output")
    candidate = next(item for item in lifecycle.discover_scientific_artifacts(
        session_id, dataset_id=context.dataset_id
    ) if item["reference"].artifact_id == ref.artifact_id)
    assert candidate["status"] == "corrupt"
    design = ResearchDesign(
        question="Try to consume a corrupt prior daily IC artifact.",
        analyses=[{"template": "ic_statistics_inference", "inputs": {
            "ic_observations": "@artifact:A1"
        }}],
    )
    binding = ScientificGraphBinding(
        reference="@artifact:A1", structural_type="dataframe", semantic_role="daily_ic_series",
        dataset_id=context.dataset_id, dataset_fingerprint=ref.scientific_metadata.dataset_fingerprint,
        alignment_key=ref.scientific_metadata.row_domain_identity, row_alignment="dataset",
        target_identity=context.target_column, prediction_horizon="one business day",
    )
    with pytest.raises(ScientificGraphError) as unavailable:
        compile_research_design(
            design, lifecycle.operation_registry, dataset=context.dataset,
            dataset_id=context.dataset_id, feature_columns=context.feature_columns,
            target_column=context.target_column, timestamp_column=context.timestamp_column,
            entity_column=context.entity_column,
            artifact_bindings={"A1": {"resource_name": "scientific_artifact_A1", "binding": binding,
                                       "status": "corrupt"}},
            dataset_fingerprint=ref.scientific_metadata.dataset_fingerprint,
            prediction_horizon="one business day",
        )
    assert unavailable.value.code == "ARTIFACT_UNAVAILABLE"


def test_failed_experiment_outputs_are_never_catalogued_and_output_registration_is_idempotent(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    output = lifecycle.store.persist_frame(context.dataset, label="idempotent", artifact_id="artifact-stable-output")
    same = lifecycle.store.persist_frame(context.dataset.copy(), label="again", artifact_id="artifact-stable-output")
    assert output.artifact_id == same.artifact_id and output.content_digest == same.content_digest
    with pytest.raises(Exception, match="different payload bytes"):
        lifecycle.store.persist_frame(context.dataset.iloc[:10], label="conflict", artifact_id="artifact-stable-output")

    plan = ExperimentPlan(
        name="Fail before recording outputs",
        research_question="Exercise a trusted operation failure without reusable output artifacts.",
        dataset_id=context.dataset_id,
        steps=[
            OperationStep(step_id="signal", operation="signal.evaluate",
                          inputs={"expression": SignalExpression(kind="feature", feature="signal").model_dump(mode="json"),
                                  "feature_columns": ["signal"]}),
            OperationStep(step_id="permutation", operation="stats.permutation_test",
                          inputs={"signal": {"$ref": "signal.signal"}, "n_permutations": 10},
                          depends_on=["signal"]),
        ],
        output_steps=["signal", "permutation"],
    )
    from quant_agent.research.research_lifecycle import ResearchExecutionError
    with pytest.raises(ResearchExecutionError):
        _execute(lifecycle, session_id, plan, context)
    session = lifecycle.store.get(session_id)
    failed = session.experiments[-1]
    assert failed.execution_status == "failed" and not failed.output_artifacts
    assert lifecycle.discover_scientific_artifacts(session_id, dataset_id=context.dataset_id) == []


def test_successful_execution_is_in_memory_even_if_knowledge_was_not_interpreted_and_bounded(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    executed = _execute(lifecycle, session_id, _initial_plan(), context)
    # ResearchKnowledgeState.completed_experiment_ids intentionally remains empty here.
    assert executed.research_knowledge.completed_experiment_ids == []
    packet = render_research_memory(
        executed.research_knowledge, "signal target IC", max_chars=900,
        experiments=executed.experiments, evidence=executed.evidence,
        artifacts=lifecycle.discover_scientific_artifacts(session_id, dataset_id=context.dataset_id),
    )
    assert "Measured execution observation" in packet.text
    assert "interpretation" in packet.text.lower()
    assert len(packet.text) <= 900


def test_research_design_service_prompt_exposes_local_aliases_not_persistent_ids(tmp_path):
    lifecycle, session_id = _lifecycle(tmp_path)
    context = _context()
    first = _execute(lifecycle, session_id, _initial_plan(), context)
    candidates, _bindings, _resources, _fingerprint, _domain = _artifact_bindings(lifecycle, session_id, context)
    daily = next(item for item in candidates if item["metadata"].semantic_role == "daily_ic_series")
    memory = render_research_memory(
        lifecycle.get(session_id).research_knowledge, "Summarize prior daily IC observations.",
        experiments=first.experiments, evidence=first.evidence,
        artifacts=candidates, max_chars=4000,
    )
    alias = next(key for key, value in memory.artifact_references.items()
                 if value == daily["reference"].artifact_id)

    class Model:
        def __init__(self):
            self.prompt = None

        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(lambda prompt: self._reply(prompt, schema, kwargs))

        def _reply(self, prompt, schema, kwargs):
            self.prompt = prompt
            design = ResearchDesign(
                question="Summarize the prior daily IC observations.",
                analyses=[{"template": "ic_statistics_inference", "inputs": {
                    "ic_observations": f"@artifact:{alias}"
                }}],
            )
            return {"raw": AIMessage(content=""), "parsed": design, "parsing_error": None}

    model = Model()
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id, objective="Summarize the prior daily IC observations.",
        context="Use the persisted evidence and available scientific artifacts.",
        execution_context=context,
    )
    prompt_text = str(model.prompt)
    assert f"@artifact:{alias}" in prompt_text or alias in prompt_text
    assert daily["reference"].artifact_id not in prompt_text
    assert "artifact-" not in prompt_text
    assert "signal.evaluate" not in prompt_text
    assert prepared.planning_trace["opaque_operation_ids_exposed"] == 0
    assert prepared.planning_trace["consumed_scientific_artifacts"][0]["artifact_id"] == daily["reference"].artifact_id
    executed = service.execute_prepared_plan(
        session_id, prepared, context, hypothesis_ids=["phase2b-hypothesis"],
        objective="Summarize the prior daily IC observations.",
    )
    second = executed.experiments[-1]
    assert second.execution_status == "succeeded"
    assert second.consumed_artifact_ids == [daily["reference"].artifact_id]
