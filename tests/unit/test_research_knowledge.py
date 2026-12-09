from __future__ import annotations

import pytest

from quant_agent.research.research_knowledge import (
    ResearchKnowledgeError, apply_research_knowledge_update,
)
from quant_agent.schemas.research_knowledge import (
    CandidateFollowUpExperiment, ExperimentDependency, ResearchFinding,
    ResearchHypothesisKnowledge, ResearchKnowledgeState, ResearchKnowledgeUpdate,
    ResearchQuestion,
)


def _records():
    evidence = [{
        "evidence_id": "e1", "originating_experiment_id": "x1",
        "hypothesis_ids": ["h1"], "stance": "supports",
        "metrics": {"mean_ic": 0.25},
    }]
    experiments = [{"experiment_id": "x1", "execution_status": "succeeded"}]
    return evidence, experiments


def test_knowledge_update_is_evidence_grounded_append_preserving_and_idempotent():
    evidence, experiments = _records()
    update = ResearchKnowledgeUpdate(
        hypotheses=[ResearchHypothesisKnowledge(
            hypothesis_id="h1", statement="Signal relates to the target.",
            assessment="provisionally_supported", assessment_evidence_ids=["e1"],
            assessment_rationale="The measured association is positive.",
            supporting_evidence_ids=["e1"], unresolved_questions=["Does it persist over time?"],
        )],
        findings=[ResearchFinding(
            finding_id="f1", claim="Persisted metric mean_ic = 0.25.", evidence_ids=["e1"],
            metrics={"mean_ic": 0.25}, limitations=["Synthetic panel."],
            nature="direct_observation",
        )],
        unresolved_questions=[ResearchQuestion(
            question_id="q1", question="Does association persist out of sample?",
            what_would_address="A chronological validation experiment.", evidence_ids=["e1"],
        )],
        candidate_follow_ups=[CandidateFollowUpExperiment(
            candidate_id="c1", research_question="Does the relation persist over time?",
            uncertainty_addressed="Temporal persistence", scientific_rationale="The first test was pooled.",
            expected_information_value="medium", evidence_ids=["e1"],
        )],
        experiment_dependencies=[ExperimentDependency(experiment_id="x1", hypothesis_ids=["h1"])],
    )
    state = apply_research_knowledge_update(
        ResearchKnowledgeState(), update, persisted_evidence=evidence,
        persisted_experiments=experiments, hypothesis_ids={"h1"},
    )
    assert state.revision == 1
    assert state.completed_experiment_ids == ["x1"]
    assert state.hypotheses[0].assessment_history[0].evidence_ids == ["e1"]
    restored = ResearchKnowledgeState.model_validate_json(state.model_dump_json())
    repeated = apply_research_knowledge_update(
        restored, update, persisted_evidence=evidence,
        persisted_experiments=experiments, hypothesis_ids={"h1"},
    )
    assert repeated.model_dump(mode="json") == restored.model_dump(mode="json")


@pytest.mark.parametrize("bad_update", [
    ResearchKnowledgeUpdate(findings=[ResearchFinding(
        finding_id="f", claim="A qualified result.", evidence_ids=["invented"],
        nature="qualified_interpretation",
    )]),
    ResearchKnowledgeUpdate(findings=[ResearchFinding(
        finding_id="f", claim="Persisted metric p_value = 0.01.", evidence_ids=["e1"],
        metrics={"p_value": 0.01}, nature="direct_observation",
    )]),
    ResearchKnowledgeUpdate(hypotheses=[ResearchHypothesisKnowledge(
        hypothesis_id="h1", statement="Signal relates to the target.",
        assessment="provisionally_contradicted", contradicting_evidence_ids=["e1"],
    )]),
])
def test_knowledge_rejects_unknown_evidence_metric_or_stance(bad_update):
    evidence, experiments = _records()
    with pytest.raises(ResearchKnowledgeError):
        apply_research_knowledge_update(
            ResearchKnowledgeState(), bad_update, persisted_evidence=evidence,
            persisted_experiments=experiments, hypothesis_ids={"h1"},
        )


def test_knowledge_rejects_unknown_hypothesis_and_experiment_references():
    evidence, experiments = _records()
    update = ResearchKnowledgeUpdate(experiment_dependencies=[
        ExperimentDependency(experiment_id="x2", depends_on_experiment_ids=["missing"])
    ])
    with pytest.raises(ResearchKnowledgeError):
        apply_research_knowledge_update(
            ResearchKnowledgeState(), update, persisted_evidence=evidence,
            persisted_experiments=experiments, hypothesis_ids={"h1"},
        )
