import json

from quant_agent.research.university_demo import UniversityDemoModel
from quant_agent.schemas.research_design import ResearchDesign


def test_simulated_planner_uses_provider_envelope_and_initial_context():
    model = UniversityDemoModel()
    response = model.with_structured_output(ResearchDesign, method="json_schema", include_raw=True).invoke(
        [("system", "Design one focused experiment."), ("human", '{"dataset_schema":{"feature_columns":["momentum_5d"]}}')]
    )
    assert set(response) == {"raw", "parsed", "parsing_error"}
    assert response["parsing_error"] is None
    payload = json.loads(response["raw"].content)
    assert payload["question"].startswith("Does momentum_5d")
    assert payload["signal"] is None  # prepared recoverable representation defect
    assert model.calls[0]["label"] == "SIMULATED PREPARED DECISION"
    assert model.calls[0]["human"].startswith('{"dataset_schema"')


def test_simulated_operational_correction_is_state_checked_and_science_preserving():
    model = UniversityDemoModel()
    schema = ResearchDesign
    initial = model.with_structured_output(schema).invoke([("system", "Design."), ("human", "initial")])
    assert initial["parsed"]["signal"] is None
    corrected = model.with_structured_output(schema).invoke([
        ("system", "Make one operational ResearchDesign correction while preserving scientific choices."),
        ("human", "Correct the exact missing signal representation."),
    ])
    assert corrected["parsed"]["signal_definitions"]["momentum_5d"]["feature"] == "momentum_5d"
    assert corrected["parsed"]["question"] == initial["parsed"]["question"]


def test_demo_rejects_unexpected_followup_context():
    model = UniversityDemoModel()
    model.stage = 2
    try:
        model.with_structured_output(ResearchDesign).invoke([("system", "Design."), ("human", "unrelated")])
    except ValueError as exc:
        assert "lacks the accepted strategy context" in str(exc)
    else:
        raise AssertionError("unexpected follow-up context must fail closed")
