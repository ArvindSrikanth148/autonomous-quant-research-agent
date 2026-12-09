from __future__ import annotations

import pytest
from pydantic import ValidationError

from quant_agent.schemas.llm_research_intent import (
    LLMIntentUnsupportedError,
    LLMResearchIntent,
    normalize_llm_intent,
)


def test_compact_sources_normalize_to_all_canonical_source_kinds_and_keep_choices() -> None:
    compact = LLMResearchIntent.model_validate({
        "research_question": "Test whether the feature has a robust relationship to returns.",
        "hypotheses": ["The feature predicts the target."],
        "operations": [
            {
                "alias": "signal", "operation_id": "signal.evaluate",
                "parameters": {"expression": {"kind": "feature", "feature": "mom_5"}},
                "feature_choices": ["mom_5"],
                "sources": {
                    "dataset": "dataset",
                    "feature": {"kind": "dataset_feature", "name": "mom_5"},
                    "target": {"kind": "dataset_target", "name": "forward_return"},
                    "date": {"kind": "dataset_column", "name": "Date"},
                    "panel": {"kind": "context_resource", "name": "research_dataset"},
                },
            },
            {
                "alias": "permutation", "operation_id": "stats.permutation_test",
                "parameters": {"n_permutations": 500, "random_seed": 42},
                "sources": {
                    "signal": {"kind": "operation_output", "operation": "signal", "output": "signal"},
                    "optional_signal": "infer",
                },
            },
        ],
        "prior_evidence_ids": ["evidence-prior-1"],
        "rationale": "Separate predictive association from a within-date null test.",
    })

    canonical = normalize_llm_intent(compact)
    assert canonical.schema_version == "1.0"
    assert canonical.operations[0].parameters["expression"] == {
        "kind": "feature", "feature": "mom_5",
    }
    assert canonical.operations[0].sources["dataset"].source_kind == "dataset"
    assert canonical.operations[0].sources["feature"].source_kind == "dataset_feature"
    assert canonical.operations[0].sources["target"].source_kind == "dataset_target"
    assert canonical.operations[0].sources["date"].source_kind == "dataset_column"
    assert canonical.operations[0].sources["panel"].source_kind == "context_resource"
    assert canonical.operations[1].sources["signal"].operation_alias == "signal"
    assert canonical.operations[1].sources["signal"].output_key == "signal"
    assert canonical.operations[1].sources["optional_signal"].mode == "infer"
    assert canonical.operations[1].parameters == {"n_permutations": 500, "random_seed": 42}
    assert canonical.prior_evidence_ids == ["evidence-prior-1"]
    assert canonical.hypotheses == ["The feature predicts the target."]


@pytest.mark.parametrize("source", [
    {"kind": "operation_output", "operation": "signal", "port": "signal"},
    {"kind": "operation_output", "operation": "signal", "output": "signal", "name": "x"},
    {"kind": "dataset_feature", "name": "x", "operation": "signal"},
    {"mode": "infer", "source_kind": "dataset"},
    "invented-source",
])
def test_ambiguous_or_canonical_shaped_sources_are_rejected(source) -> None:
    with pytest.raises(ValidationError):
        LLMResearchIntent.model_validate({
            "research_question": "Evaluate a declared feature against the target outcome.",
            "operations": [{"alias": "signal", "operation_id": "signal.evaluate",
                            "sources": {"dataset": source}}],
        })


def test_unsupported_intent_has_no_canonical_normalization() -> None:
    unsupported = LLMResearchIntent.model_validate({
        "planning_status": "unsupported",
        "unsupported_reason": "The requested calculation is not represented in the registry.",
        "research_question": "Calculate a metric unavailable from the approved operations.",
        "operations": [],
    })
    with pytest.raises(LLMIntentUnsupportedError, match="not represented"):
        normalize_llm_intent(unsupported)
