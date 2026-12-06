"""Shared, state-aware guidance for adaptive quantitative research prompts."""
from __future__ import annotations

from typing import Literal

ResearchState = Literal[
    "initial", "successful", "inconclusive", "contradictory", "execution_failure"
]

QUANTITATIVE_RESEARCH_METHOD = """RESEARCH METHOD
- Make each question measurable and falsifiable from the supplied hypothesis, data, and trusted operations.
- Separate the economic motivation, signal definition, target, horizon, expected direction, metric, and null where the records support them; never invent unavailable fields or data.
- A descriptive association is not inference; statistical significance is not economic significance; correlation is not causation; in-sample evidence is not out-of-sample evidence; predictive association is not tradable profitability.
- A promising finding calls for a suitable falsification or robustness check before a strong conclusion. Contradictory evidence must be explained, not metric-shopped. Inconclusive evidence should motivate one specific uncertainty-reducing test or a justified stop.
- Synthetic results establish software behavior for that generated sample only. A technical execution failure says nothing about the financial hypothesis.
- Continue only when the next test can add material information and budget/capabilities support it. Preserve hypothesis lineage; revise the hypothesis only when evidence motivates a changed measurable claim.
"""

PLAN_EXECUTION_METHOD = """EXECUTION CONTRACT
- Use exact namespaced operation IDs and only their declared inputs. Required structured inputs are real data objects or compatible references, never dataset IDs, column names, or feature names substituted as values.
- A prior output reference is exactly {{"$ref": "step_id.output_key"}}; include that producer's step_id in depends_on. Use output keys/types/roles from the registry. Mapping inputs are JSON objects, not JSON-encoded strings.
- output_steps contains local step IDs only. required_capabilities contains exactly the namespaced registered operations used in steps. Keep conditions within the schema. Use only declared dataset columns and actual date bounds.
- Every step description states its role in answering the research question and the evidence it contributes. Do not add an operation merely to make a plan look novel.
- Select only relevant operations returned by capability discovery. Never invent an operation or assume an undiscovered producer exists. If the available contracts cannot answer the question, say so in the plan's research_question/description and let validation or the lifecycle stop the attempt.
- The application supplies the execution-context dataset. Omit optional inputs documented as context defaults. No plan step may read the caller's DataFrame unless its contract explicitly supports that input.
"""

_STATE_GUIDANCE: dict[ResearchState, str] = {
    "initial": """INITIAL DESIGN
Adopt the caller's hypothesis as the starting claim. Identify its measurable prediction and the smallest baseline experiment that creates interpretable evidence. State what that experiment can establish and what it cannot establish. Do not design later stages as if their results were already known.""",
    "successful": """FOLLOW-UP AFTER SUCCESSFUL EXECUTION
Read the latest result and earlier trajectory. State what the executed test establishes, then identify the most important remaining uncertainty. Choose a registered experiment that could falsify or test a different implication of the promising result. Explain why it adds information beyond the completed computations. Do not infer significance or profitability from descriptive success.""",
    "inconclusive": """FOLLOW-UP AFTER INCONCLUSIVE EVIDENCE
Identify the precise reason the evidence is inconclusive (for example, missing uncertainty estimates, limited sample, unresolved timing, or an untested assumption). Choose the most direct executable analysis that addresses that reason, or stop if no such capability/data is available. Do not repeat the same calculation or present inconclusive evidence as support.""",
    "contradictory": """FOLLOW-UP AFTER CONTRADICTORY EVIDENCE
Treat the contradictory result as material. Determine whether it challenges the hypothesis or exposes a measurement/data/implementation limitation. Prefer a diagnostic that distinguishes those explanations, a justified evidence-linked hypothesis revision, or a stop. Do not search for a more favorable metric while ignoring the contradiction.""",
    "execution_failure": """FOLLOW-UP AFTER TECHNICAL EXECUTION FAILURE
The last attempt did not yield scientific evidence. Diagnose only from its recorded error, operation contract, and dataset metadata. Correct a demonstrable input/type/column/date/parameter issue if it can be fixed within registered contracts; otherwise stop and preserve the technical failure. Do not repeat an unchanged failing plan and do not count failure as support or contradiction.""",
}


def planner_guidance(stage: str, state: ResearchState) -> str:
    """Return compact role, method, and executable-plan rules for this planning state."""
    if stage not in {"initial", "follow_up"}:
        raise ValueError("stage must be 'initial' or 'follow_up'")
    role = (
        "ROLE: Quantitative experiment designer."
        if stage == "initial"
        else "ROLE: Adaptive quantitative research strategist. You are continuing an existing investigation; your plan must add information beyond completed experiments. Another execution is not necessarily research progress."
    )
    return "\n\n".join(
        (role, _STATE_GUIDANCE[state], QUANTITATIVE_RESEARCH_METHOD, PLAN_EXECUTION_METHOD)
    )


def interpreter_state_guidance(state: ResearchState) -> str:
    """Return decision guidance matched to persisted execution/evidence state."""
    if state not in _STATE_GUIDANCE:
        raise ValueError(f"unsupported research state: {state}")
    if state == "initial":
        return _STATE_GUIDANCE["successful"]
    return _STATE_GUIDANCE[state]


__all__ = [
    "PLAN_EXECUTION_METHOD",
    "QUANTITATIVE_RESEARCH_METHOD",
    "ResearchState",
    "interpreter_state_guidance",
    "planner_guidance",
]
