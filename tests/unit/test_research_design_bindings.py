import pandas as pd

from quant_agent.research.research_design_bindings import (
    correction_preserves_science,
    missing_signal_binding_feature,
)
from quant_agent.schemas.research_design import ResearchDesign


def _broken_design() -> ResearchDesign:
    return ResearchDesign(
        question="Evaluate reversal_3d predictive association with the future target.",
        hypothesis="The reversal_3d signal is associated with the future target.",
        analyses=[
            {
                "template": "predictive_association",
                "inputs": {"panel": "@dataset", "signal": "@signal"},
            }
        ],
    )


def test_missing_signal_is_recoverable_only_from_one_explicit_existing_feature():
    design = _broken_design()
    frame = pd.DataFrame({"reversal_3d": [1.0], "momentum_5d": [2.0]})
    error = RuntimeError("ScientificGraphError: Signal definitions are missing for ['@signal']")
    assert (
        missing_signal_binding_feature(
            design, error, dataset=frame, feature_columns=list(frame.columns)
        )
        == "reversal_3d"
    )
    ambiguous = design.model_copy(
        update={
            "question": (
                "Evaluate reversal_3d and momentum_5d predictive association "
                "with the future target."
            )
        }
    )
    assert (
        missing_signal_binding_feature(
            ambiguous, error, dataset=frame, feature_columns=list(frame.columns)
        )
        is None
    )


def test_correction_must_preserve_science_and_exact_signal_identity():
    original = _broken_design()
    corrected = ResearchDesign.model_validate(
        original.model_dump(mode="json")
        | {
            "signal_definitions": {"reversal_3d": {"kind": "feature", "feature": "reversal_3d"}},
            "analyses": [
                original.analyses[0].model_dump(mode="json")
                | {"inputs": {"panel": "@dataset", "signal": "@signal:reversal_3d"}}
            ],
        }
    )
    assert correction_preserves_science(original, corrected, selected_feature="reversal_3d")
    altered = corrected.model_copy(update={"question": "Evaluate another different question."})
    assert not correction_preserves_science(original, altered, selected_feature="reversal_3d")
    wrong_signal = ResearchDesign.model_validate(
        corrected.model_dump(mode="json")
        | {"signal_definitions": {"reversal_3d": {"kind": "feature", "feature": "momentum_5d"}}}
    )
    assert not correction_preserves_science(original, wrong_signal, selected_feature="reversal_3d")


def test_signal_correction_allows_downstream_non_signal_analysis_nodes():
    original = ResearchDesign(
        question="Evaluate reversal_3d and summarize its daily IC observations.",
        hypothesis="Reversal_3d has predictive association with the future target.",
        analyses=[
            {"template": "predictive_association", "label": "evaluation",
             "inputs": {"panel": "@dataset", "signal": "@signal"}},
            {"template": "ic_statistics_inference", "label": "summary",
             "inputs": {"ic_observations": "evaluation.ic_observations"}},
        ],
    )
    corrected = ResearchDesign.model_validate(
        original.model_dump(mode="json")
        | {"signal_definitions": {"reversal_3d": {"kind": "feature", "feature": "reversal_3d"}},
           "analyses": [
               original.analyses[0].model_dump(mode="json")
               | {"inputs": {"panel": "@dataset", "signal": "@signal:reversal_3d"}},
               original.analyses[1].model_dump(mode="json"),
           ]}
    )
    error = RuntimeError("Signal definitions are missing for ['@signal']")
    assert missing_signal_binding_feature(
        original, error, dataset=pd.DataFrame({"reversal_3d": [1.0]}),
        feature_columns=["reversal_3d"],
    ) == "reversal_3d"
    assert correction_preserves_science(original, corrected, selected_feature="reversal_3d")
