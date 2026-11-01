"""Consolidated behavior-preserving tests: test_research_records.py, test_research_state.py"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from quant_agent.research.primitives import get_research_primitive, list_research_primitives
from quant_agent.schemas.execution import ExperimentPlan, OperationStep
from quant_agent.schemas.research_records import (
    AnalyticalConclusion,
    ArtifactReference,
    DatasetColumnDescription,
    DatasetReference,
    EvidenceRecord,
    ExperimentRecord,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchSessionRecord,
)
from quant_agent.schemas.research_state import NextAction, ResearchState, ResearchStatus

# ---- Migrated from test_research_records.py ----
NOW = datetime(2026, 10, 23, tzinfo=UTC)


def _experiment() -> ExperimentRecord:
    plan = ExperimentPlan(
        name="daily correlation",
        research_question="Does the measured signal correlate with the target?",
        dataset_id="demo_panel",
        steps=[
            OperationStep(
                step_id="corr",
                operation="stats.correlation",
                inputs={"left": [1, 2], "right": [2, 4]},
            )
        ],
    )
    return ExperimentRecord(
        experiment_id="exp-1",
        research_session_id="session-1",
        objective="Measure the association on a fixed sample.",
        hypothesis_ids=["hyp-1"],
        plan=plan,
        trusted_operation_ids=["stats.correlation"],
        input_dataset_ids=["demo_panel"],
        execution_status="succeeded",
        started_at=NOW,
        completed_at=NOW,
        outputs={"correlation": 1.0},
        metrics={"observations": 2},
        evidence_ids=["ev-1"],
        reproducibility=ReproducibilityRecord(
            status="partial",
            configuration_digest="cfg:123",
            inputs_retained=None,
            note="The source artifact retention status is unknown.",
        ),
    )


def _session() -> ResearchSessionRecord:
    experiment = _experiment()
    evidence = EvidenceRecord(
        evidence_id="ev-1",
        originating_experiment_id="exp-1",
        hypothesis_ids=["hyp-1"],
        evidence_type="observation",
        result={"correlation": 1.0},
        metrics={"n": 2},
        provenance={"operation": "stats.correlation", "dataset_id": "demo_panel"},
        stance="supports",
        interpretation=(
            "This tiny synthetic sample supports the stated direction only descriptively."
        ),
        uncertainty=["Only two observations are represented."],
    )
    return ResearchSessionRecord(
        research_session_id="session-1",
        objective="Evaluate whether a prespecified signal is associated with later returns.",
        dataset_references=[
            DatasetReference(
                dataset_id="demo_panel",
                artifact_uri=None,
                metadata=None,
                schema_description=[DatasetColumnDescription(name="Date", role="timestamp")],
                quality_assessment_status="assessed",
                quality_findings=["Source provenance has not been verified."],
                provenance_status="unknown",
                provenance_note="Vendor as-of metadata was not supplied.",
            )
        ],
        hypotheses=[
            HypothesisRecord(
                hypothesis_id="hyp-1",
                statement="Signal values are positively associated with target returns.",
                status="testing",
                supporting_evidence_ids=["ev-1"],
            )
        ],
        experiments=[experiment],
        evidence=[evidence],
        assumptions=["The rows in the demonstration are aligned observations."],
        uncertainties=["Statistical uncertainty is not estimated by this tiny example."],
        limitations=["Synthetic data is not evidence of economic validity."],
        unresolved_questions=["Does the association persist out of sample?"],
        conclusions=[
            AnalyticalConclusion(
                conclusion_id="conclusion-1",
                statement="The sample shows positive association, not predictive validity.",
                evidence_ids=["ev-1"],
                confidence="low",
                limitations=["No chronological OOS evaluation was performed."],
            )
        ],
        remaining_execution_budget=4,
        stopping_conditions=["Stop when the experiment budget reaches zero."],
        created_at=NOW,
        updated_at=NOW,
    )


def test_session_experiment_and_evidence_records_validate_and_serialize() -> None:
    session = _session()
    restored = ResearchSessionRecord.model_validate_json(session.model_dump_json())
    assert restored == session
    assert restored.experiments[0].plan.steps[0].operation == "stats.correlation"
    assert restored.evidence[0].result == {"correlation": 1.0}
    assert restored.dataset_references[0].provenance_status == "unknown"
    assert restored.experiments[0].reproducibility.inputs_retained is None


def test_session_requires_explicit_unknown_fields_and_valid_statuses() -> None:
    with pytest.raises(ValidationError, match="assumptions"):
        ResearchSessionRecord.model_validate(
            {key: value for key, value in _session().model_dump().items() if key != "assumptions"}
        )
    with pytest.raises(ValidationError, match="provenance_status"):
        DatasetReference(dataset_id="demo_panel")
    with pytest.raises(ValidationError, match="status"):
        HypothesisRecord(
            hypothesis_id="hyp-1",
            statement="A sufficiently long hypothesis statement.",
            status="maybe",
        )


def test_invalid_experiment_failure_reproducibility_and_identifier_records_rejected() -> None:
    experiment = _experiment().model_dump()
    experiment["execution_status"] = "failed"
    experiment["failure_details"] = None
    with pytest.raises(ValidationError, match="failure_details"):
        ExperimentRecord.model_validate(experiment)

    with pytest.raises(ValidationError, match="reproducible status requires"):
        ReproducibilityRecord(status="reproducible", configuration_digest="cfg")
    with pytest.raises(ValidationError, match="retained"):
        ArtifactReference(artifact_id="artifact-1", retained="yes")

    experiment = _experiment().model_dump()
    experiment["reproducibility"] = {
        "status": "reproducible",
        "configuration_digest": "cfg",
        "code_version": "git:abc123",
        "inputs_retained": True,
        "retained_input_artifact_ids": ["artifact-1"],
    }
    with pytest.raises(ValidationError, match="retained input artifact reference"):
        ExperimentRecord.model_validate(experiment)


def test_session_rejects_duplicate_ids_and_broken_evidence_hypothesis_links() -> None:
    data = _session().model_dump()
    data["evidence"][0]["hypothesis_ids"] = ["missing-hypothesis"]
    with pytest.raises(ValidationError, match="unknown hypothesis"):
        ResearchSessionRecord.model_validate(data)

    data = _session().model_dump()
    data["hypotheses"].append(data["hypotheses"][0])
    with pytest.raises(ValidationError, match="unique within a research session"):
        ResearchSessionRecord.model_validate(data)


def test_evidence_requires_json_values_and_separates_interpretation_from_conclusion() -> None:
    evidence = _session().evidence[0]
    assert evidence.evidence_type == "observation"
    assert evidence.interpretation is not None
    assert _session().conclusions[0].evidence_ids == [evidence.evidence_id]
    with pytest.raises(ValidationError, match="finite JSON"):
        EvidenceRecord(
            evidence_id="ev-bad",
            originating_experiment_id="exp-1",
            hypothesis_ids=["hyp-1"],
            evidence_type="observation",
            result={"value": float("nan")},
            stance="inconclusive",
        )


def test_primitive_map_uses_live_registry_contracts_and_marks_gaps() -> None:
    primitives = list_research_primitives()
    assert {item.primitive for item in primitives} == {
        "OBSERVE",
        "TRANSFORM",
        "COMPARE",
        "MODEL",
        "TEST",
        "DISCOVER",
        "EXPLAIN",
        "VALIDATE",
    }
    model = get_research_primitive("model")
    ridge = next(item for item in model.operations if item.operation_id == "model.fit_ridge")
    assert set(ridge.required_inputs) >= {
        "train_df",
        "validation_df",
        "feature_columns",
        "target_column",
    }
    assert "model" in ridge.output_keys
    assert model.support == "partial"
    discovery = get_research_primitive("DISCOVER")
    assert discovery.support == "unsupported"
    assert discovery.operations == ()
    assert "No registered operation" in discovery.limitation
    assert get_research_primitive("OBSERVE").operations
    transforms = get_research_primitive("TRANSFORM")
    forward = next(
        item for item in transforms.operations if item.operation_id == "p1.alpha.future_returns"
    )
    assert "horizon counts observed rows" in forward.constraints


# ---- Migrated from test_research_state.py ----
def test_state_defaults_and_budget() -> None:
    state = ResearchState(
        dataset_id="demo_panel", research_question="Does signal X predict next returns?"
    )
    assert state.status == ResearchStatus.READY
    assert state.next_action == NextAction.FORM_HYPOTHESIS
    assert state.budget_remaining() == 30
    assert state.can_continue()


def test_budget_exhaustion_stops_continuation() -> None:
    state = ResearchState(
        dataset_id="demo_panel",
        research_question="Does signal X predict next returns?",
        max_experiments=2,
        experiments_used=2,
    )
    assert state.budget_remaining() == 0
    assert not state.can_continue()


def test_duplicate_candidate_ids_rejected() -> None:
    signal_id = uuid4()
    with pytest.raises(ValidationError, match="must not contain duplicates"):
        ResearchState(
            dataset_id="demo_panel",
            research_question="Does signal X predict next returns?",
            candidate_signal_ids=[signal_id, signal_id],
        )


def test_naive_timestamps_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        ResearchState(
            dataset_id="demo_panel",
            research_question="Does signal X predict next returns?",
            created_at=datetime(2026, 1, 1),
        )


def test_non_json_evidence_rejected() -> None:
    with pytest.raises(ValidationError, match="JSON-serializable"):
        ResearchState(
            dataset_id="demo_panel",
            research_question="Does signal X predict next returns?",
            evidence=[{"bad": object()}],
        )
