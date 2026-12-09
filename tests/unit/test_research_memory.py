from quant_agent.research.research_memory import design_fingerprint, render_research_memory
from quant_agent.schemas.research_design import ResearchDesign
from quant_agent.schemas.research_knowledge import ResearchFinding, ResearchHypothesisKnowledge, ResearchKnowledgeState
from quant_agent.schemas.scientific_artifacts import ScientificArtifactCatalog, ScientificArtifactDescriptor
import pytest


def test_memory_retrieval_is_bounded_ranked_and_hides_persisted_ids() -> None:
    state = ResearchKnowledgeState(findings=[
        ResearchFinding(
            finding_id="opaque-finding-77", claim="Persisted metric mean_ic = 0.2.",
            evidence_ids=["opaque-evidence-99"], metrics={"mean_ic": 0.2},
            nature="direct_observation",
        ),
    ])
    packet = render_research_memory(state, "mean IC relationship", max_chars=1000)
    assert "[M1]" in packet.text
    assert "opaque-finding-77" not in packet.text
    assert "opaque-evidence-99" not in packet.text
    assert packet.references == {"M1": "opaque-finding-77"}
    assert len(packet.text) <= 1000


def test_design_fingerprint_ignores_labels_and_memory_citations() -> None:
    first = ResearchDesign(question="Does the signal predict returns?", analyses=[{"template": "predictive_association"}], name="Design A", memory_references=["M1"])
    second = ResearchDesign(question="Does the signal predict returns?", analyses=[{"template": "predictive_association"}], name="Design B", memory_references=["M2"])
    assert design_fingerprint(first) == design_fingerprint(second)
    packet = render_research_memory(ResearchKnowledgeState(), "signal", design=first,
                                    prior_design_fingerprints=[design_fingerprint(second)])
    assert "Prior design duplicate: yes" in packet.text


def test_design_fingerprint_is_dataset_bound_and_ignores_packet_aliases() -> None:
    first = ResearchDesign(question="Does the signal predict returns?", analyses=[{"template": "predictive_association"}], memory_references=["M1"])
    second = ResearchDesign(question="Does the signal predict returns?", analyses=[{"template": "predictive_association"}], memory_references=["M9"])
    assert design_fingerprint(first, dataset_id="panel-a") == design_fingerprint(second, dataset_id="panel-a")
    assert design_fingerprint(first, dataset_id="panel-a") != design_fingerprint(first, dataset_id="panel-b")


def test_artifact_catalog_resolves_exact_labels_and_rejects_ambiguity() -> None:
    def artifact(artifact_id: str) -> ScientificArtifactDescriptor:
        return ScientificArtifactDescriptor(
            logical_name="current candidate signal", artifact_id=artifact_id,
            structural_type="series", semantic_role="predictive_signal",
        )
    assert ScientificArtifactCatalog([artifact("a1")]).resolve("Current Candidate Signal").artifact_id == "a1"
    with pytest.raises(ValueError, match="Ambiguous"):
        ScientificArtifactCatalog([artifact("a1"), artifact("a2")]).resolve("current candidate signal")


def test_memory_keeps_relevant_supporting_and_contradictory_findings() -> None:
    state = ResearchKnowledgeState(
        hypotheses=[ResearchHypothesisKnowledge(
            hypothesis_id="hyp-1", statement="The signal predicts outcomes.", assessment="mixed",
            supporting_evidence_ids=["ev-support"], contradicting_evidence_ids=["ev-contradict"],
            assessment_rationale="Initial positive association reversed in the later period.",
        )],
        findings=[
            ResearchFinding(finding_id="finding-support", claim="Signal had positive development IC.",
                            evidence_ids=["ev-support"], metrics={"mean_ic": 0.2},
                            nature="qualified_interpretation"),
            ResearchFinding(finding_id="finding-contradiction", claim="Signal had negative validation IC.",
                            evidence_ids=["ev-contradict"], metrics={"mean_ic": -0.1},
                            nature="qualified_interpretation"),
        ],
    )
    packet = render_research_memory(state, "signal predictive outcomes", max_chars=3000)
    assert "Supporting finding: Signal had positive development IC." in packet.text
    assert "Contradictory finding: Signal had negative validation IC." in packet.text
    assert "ev-support" not in packet.text and "ev-contradict" not in packet.text


def test_memory_is_deterministic_and_bounded_for_long_history() -> None:
    state = ResearchKnowledgeState(findings=[
        ResearchFinding(
            finding_id=f"finding-{index:04d}",
            claim=f"Signal relationship observation number {index} with explanatory detail.",
            evidence_ids=[f"evidence-{index:04d}"],
            metrics={"mean_ic": index / 1000},
            nature="qualified_interpretation",
        )
        for index in range(300)
    ])
    first = render_research_memory(state, "signal relationship", max_chars=1200)
    second = render_research_memory(state, "signal relationship", max_chars=1200)
    assert first.text == second.text
    assert first.references == second.references
    assert len(first.text) <= 1200
    assert first.omitted_count > 0
    assert "omitted by memory budget" in first.text
