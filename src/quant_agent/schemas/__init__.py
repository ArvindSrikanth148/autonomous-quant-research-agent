"""Validated contracts used by the research agent."""

from quant_agent.schemas.research_records import (
    AnalyticalConclusion,
    ArtifactReference,
    DatasetColumnDescription,
    DatasetReference,
    EvidenceAssessment,
    EvidenceRecord,
    ExperimentRecord,
    FinalResearchReport,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    StoppingRule,
)
from quant_agent.schemas.research_state import NextAction, ResearchState, ResearchStatus
from quant_agent.schemas.research_intent import (
    IntentOperation,
    IntentRelationship,
    IntentSource,
    RequestedResearchOutput,
    ResearchPlanIntent,
    ScientificAlternative,
)
from quant_agent.schemas.research_knowledge import (
    BlockedExperimentProposal, CandidateFollowUpExperiment, ExperimentDependency, HypothesisAssessmentRevision,
    ResearchAssumption, ResearchFinding, ResearchHypothesisKnowledge,
    ResearchKnowledgeState, ResearchKnowledgeUpdate, ResearchQuestion,
)
from quant_agent.schemas.research_design import (
    ResearchAnalysis, ResearchDesign, ResearchFeatureTransform,
)
from quant_agent.schemas.scientific_artifacts import (
    ScientificArtifactCatalog, ScientificArtifactDescriptor,
)

__all__ = [
    "AnalyticalConclusion", "ArtifactReference", "DatasetColumnDescription",
    "DatasetReference", "EvidenceAssessment", "EvidenceRecord", "ExperimentRecord", "FinalResearchReport", "HypothesisRecord",
    "ResearchActionRecord", "ResearchDecisionRecord",
    "NextAction", "ResearchSessionRecord", "ResearchState", "ResearchStatus",
    "ReproducibilityRecord", "StoppingRule",
    "IntentOperation", "IntentRelationship", "IntentSource", "RequestedResearchOutput",
    "ResearchPlanIntent", "ScientificAlternative",
    "BlockedExperimentProposal", "ExperimentDependency", "HypothesisAssessmentRevision",
    "CandidateFollowUpExperiment",
    "ResearchAssumption", "ResearchFinding", "ResearchHypothesisKnowledge",
    "ResearchKnowledgeState", "ResearchKnowledgeUpdate", "ResearchQuestion",
    "ResearchAnalysis", "ResearchDesign", "ResearchFeatureTransform",
    "ScientificArtifactCatalog", "ScientificArtifactDescriptor",
]
