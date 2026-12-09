"""Offline university demonstration for the adaptive quantitative research workflow."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import streamlit as st

from quant_agent.research.demo_frontend import (
    DATASET,
    cleanup_run,
    export_zip,
    load_artifact_frame,
    load_json,
    _verified_timing,
    refresh_demo_job,
    start_demo_job,
    validate_run,
)
from quant_agent.research.experiment_executor import build_default_executor
from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.schemas.signal import SignalExpression

st.set_page_config(page_title="Adaptive Quantitative Research Agent", page_icon="R", layout="wide")

st.markdown(
    """
<style>
.block-container { max-width: 1180px; padding-top: 1.2rem; padding-bottom: 2.5rem; }
.hero { padding: 1.3rem 1.5rem; background: #f1f6fb; border: 1px solid #dbe5f1; border-radius: 12px; }
.hero p { max-width: 880px; color: #34465b; }
.step-card { padding: .8rem; background: #f7f9fc; border: 1px solid #e1e7ef; border-radius: 9px; min-height: 76px; }
</style>
""",
    unsafe_allow_html=True,
)

PAGES = [
    "Research Overview",
    "Research Journey",
    "Agent Architecture",
    "Scientific Results",
    "Technical Inspector",
]
page = st.sidebar.radio("Explore the demonstration", PAGES, key="page")
st.sidebar.caption("Offline simulation | Synthetic data | No API credentials required")
st.sidebar.info(
    "Prepared LLM responses are used. The agent workflow, validation, numerical experiments, evidence persistence and conditional routing execute through the actual application."
)


def _template_registry() -> ScientificTemplateRegistry:
    return ScientificTemplateRegistry()


def _current_run() -> dict[str, Any] | None:
    raw = st.session_state.get("active_run")
    if not raw:
        return None
    try:
        run = validate_run(Path(raw))
        run["runtime_seconds"] = _verified_timing(run["manifest"], "end_to_end")
        run["research_runtime_seconds"] = _verified_timing(run["manifest"], "research_execution")
        run["verification_runtime_seconds"] = _verified_timing(run["manifest"], "independent_verification")
        return run
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.session_state.pop("active_run", None)
        st.error(f"The completed session could not be loaded: {exc}")
        return None


def _sync_job() -> dict[str, Any] | None:
    job = st.session_state.get("demo_job")
    if not job:
        return None
    refresh_demo_job(job)
    if job["status"] == "SUCCEEDED":
        run = job["run"]
        st.session_state.active_run = str(run["directory"])
    elif job["status"] == "FAILED":
        st.session_state.pop("active_run", None)
    return job


def _start_run() -> None:
    job = _sync_job()
    if job and job["status"] in {"RUNNING", "QUEUED", "VERIFYING"}:
        return
    prior = _current_run()
    if prior:
        cleanup_run(prior)
    st.session_state.pop("active_run", None)
    st.session_state.pop("last_runtime", None)
    st.session_state.demo_job = start_demo_job()


def _show_run_progress(job: dict[str, Any] | None) -> None:
    if not job or job["status"] not in {"RUNNING", "QUEUED", "VERIFYING"}:
        return
    st.subheader("Demonstration in progress")
    elapsed = max(0.0, time.monotonic() - job["started_at"])
    cols = st.columns(3)
    cols[0].metric("Completed experiments", f"{sum(line.startswith('[EXECUTE] Trusted execution status: succeeded') for line in job['logs'])} / 4")
    current = job.get("experiment_number") or "Preparing"
    cols[1].metric("Current experiment", f"{current} of 4" if isinstance(current, int) else current)
    cols[2].metric("Elapsed time", f"{elapsed:.0f} seconds")
    st.write(f"**Current stage:** {job['stage']}")
    if job.get("question"):
        st.write(f"**Research question:** {job['question']}")
    st.progress(
        min(1.0, sum(line.startswith('[EXECUTE] Trusted execution status: succeeded') for line in job['logs']) / 4),
        text="Completed numerical experiments",
    )
    if st.button("Refresh progress", key="refresh_job"):
        _sync_job()
        st.rerun()
    st.caption("Progress refresh is manual. Use the button above to check for new workflow output.")


def _step_results(experiment: dict[str, Any]) -> list[dict[str, Any]]:
    return list((experiment.get("metrics", {}).get("step_results") or {}).values())


def _find_metric(experiment: dict[str, Any], key: str) -> Any:
    for result in _step_results(experiment):
        if key in result:
            return result[key]
        nested = result.get("comparison")
        if isinstance(nested, dict) and key in nested:
            return nested[key]
    return None


def _find_experiment(run: dict[str, Any], experiment_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    session_item = next(item for item in run["session"]["experiments"] if item["experiment_id"] == experiment_id)
    runtime_item = next(item for item in run["runtime"]["experiments"] if item["experiment_id"] == experiment_id)
    return session_item, runtime_item


def _artifacts(run: dict[str, Any], experiment: dict[str, Any], role: str) -> list[dict[str, Any]]:
    return [
        item for item in experiment.get("output_artifacts", [])
        if (item.get("scientific_metadata") or {}).get("semantic_role") == role
    ]


def _frame_for_role(run: dict[str, Any], experiment: dict[str, Any], role: str):
    candidates = [
        item for item in experiment.get("output_artifacts", [])
        if (item.get("scientific_metadata") or {}).get("output_role") == role
        or (item.get("scientific_metadata") or {}).get("semantic_role") == role
    ]
    for descriptor in candidates:
        try:
            return load_artifact_frame(run, descriptor)
        except (ValueError, OSError, ImportError):
            continue
    return None


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "Not available"


def _fmt_p(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Not available"
    return f"{number:.6f}" if abs(number) >= 1e-4 else f"{number:.2e}"


def _fmt_runtime(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    return f"{number:.1f} seconds" if number >= 0 else "Unavailable"


def _signal_expressions(design: dict[str, Any]) -> dict[str, Any]:
    output = {}
    if design.get("signal") is not None:
        output["primary"] = design["signal"]
    output.update(design.get("signal_definitions") or {})
    return output


def _expression_text(expression: Any) -> str:
    if not isinstance(expression, dict):
        return str(expression)
    if expression.get("kind") == "feature":
        return str(expression.get("feature", "unknown feature"))
    children = expression.get("children", [])
    if expression.get("operator") == "negate" and children:
        return "-" + _expression_text(children[0])
    return f"{expression.get('operator', 'operation')}({', '.join(_expression_text(child) for child in children)})"


def _design_for(experiment: dict[str, Any]) -> dict[str, Any]:
    trace = experiment.get("planning_trace", {})
    return trace.get("original_research_design") or trace.get("research_design") or {}


def _interpretation(run: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (item for item in run["session"]["scientific_interpretations"] if item["experiment_id"] == experiment["experiment_id"]),
        None,
    )


def _strategy(run: dict[str, Any], interpretation: dict[str, Any] | None) -> dict[str, Any] | None:
    if not interpretation:
        return None
    candidates = [
        item for item in run["session"]["decisions"]
        if item.get("origin") == "interpretation"
        and item.get("graph_iteration") == interpretation.get("graph_iteration")
        and item.get("status") == "accepted"
    ]
    return candidates[-1] if candidates else None


def _model_call_title(call: dict[str, Any]) -> str:
    schema = call.get("schema", "")
    if schema == "ResearchDesign":
        # LLM1B uses the canonical ResearchDesign schema too; the actual task
        # instruction in the system message distinguishes it from initial LLM1.
        if "operational ResearchDesign correction" in call.get("system", ""):
            return "LLM1B operational correction"
        return "LLM1 initial scientific planning"
    return {
        "LLM1BOperationalCorrection": "LLM1B operational correction",
        "LLM2AScientificInterpretation": "LLM2A scientific interpretation",
        "LLM2BResearchStrategyDecision": "LLM2B research strategy",
    }.get(schema, "Prepared response")


def _page_status(job: dict[str, Any] | None, run: dict[str, Any] | None) -> None:
    if job and job["status"] == "SUCCEEDED" and run:
        session = run["session"]
        strategies = sum(item.get("origin") == "interpretation" for item in session.get("decisions", []))
        corrections = sum(len(item.get("operational_correction_events", [])) for item in run["trace"].get("planning_traces", []))
        st.success(
            f"Session completed: {len(session['experiments'])} experiments, {len(run['calls'])} prepared responses, "
            f"{corrections} correction, {len(session['evidence'])} evidence records, "
            f"{len(session['scientific_interpretations'])} accepted interpretations, "
            f"{strategies} strategy decisions. {session['remaining_execution_budget']} execution slot remains."
        )
    _show_run_progress(job)


def research_overview(run: dict[str, Any] | None, job: dict[str, Any] | None) -> None:
    st.title("Adaptive Quantitative Research Agent")
    st.markdown(
        """
<div class="hero"><p>Quantitative research repeatedly formulates hypotheses, chooses statistical methods, evaluates signals, interprets evidence and decides what to investigate next. This application coordinates those steps while trusted procedures perform the numerical work.</p></div>
""",
        unsafe_allow_html=True,
    )
    st.subheader("Research objective")
    st.write("This demonstration follows four questions:")
    questions = [
        "Do short-term signals associate with future returns?",
        "Is the observed association unusual under a statistical null?",
        "Does the association vary across existing volatility regimes?",
        "How does momentum compare with an alternative signal?",
    ]
    for question in questions:
        st.markdown(f"- {question}")
    metadata = load_json(DATASET.with_suffix(".metadata.json"))
    st.subheader("Synthetic research panel")
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ("Observations", "Dates", "Entities", "Forecast horizon"),
        (f"{metadata['rows']:,}", metadata["dates"], metadata["entities"], metadata["prediction_horizon"]),
        strict=True,
    ):
        col.metric(label, value)
    st.caption(f"Prediction target: `{metadata['target_column']}`. All entities and results in this fixture are synthetic.")
    with st.expander("Dataset features and assumptions"):
        st.write("**Available numeric features:** " + ", ".join(f"`{name}`" for name in metadata["feature_columns"]))
        st.write("**Existing grouping field:** `volatility_state` with low, mid and high labels.")
        st.write("The demonstration uses the declared one-day future-return target. It does not independently audit point-in-time feature availability.")
    st.subheader("How the research loop works")
    cols = st.columns(5)
    labels = ["Form a hypothesis", "Design an experiment", "Run trusted methods", "Interpret evidence", "Continue or stop"]
    for index, (col, label) in enumerate(zip(cols, labels, strict=True)):
        col.markdown(f'<div class="step-card"><b>{index + 1}. {label}</b></div>', unsafe_allow_html=True)
    st.write("")
    if job and job["status"] in {"RUNNING", "QUEUED", "VERIFYING"}:
        st.info("A demonstration is already in progress. You can move between pages; the run continues in its session-owned background job.")
    else:
        button_label = "Start Research Demonstration"
        if st.button(button_label, type="primary", width="stretch", key="start_demo"):
            _start_run()
            st.rerun()
    _page_status(job, run)
    if run:
        with st.expander("Completed session summary"):
            session = run["session"]
            cols = st.columns(4)
            cols[0].metric("Workflow", session["lifecycle_status"])
            cols[1].metric("Experiments", len(session["experiments"]))
            cols[2].metric("Total runtime", _fmt_runtime(run.get("runtime_seconds")))
            cols[3].metric("Budget remaining", session["remaining_execution_budget"])
            st.caption(
                f"Research execution: {_fmt_runtime(run.get('research_runtime_seconds'))} | "
                f"Verification: {_fmt_runtime(run.get('verification_runtime_seconds'))}"
            )
            st.write(f"Session ID: `{session['research_session_id']}`")
            st.write(f"Stop reason: {session.get('stopping_reason')}")


def _technical_details(run: dict[str, Any], experiment: dict[str, Any], index: int) -> None:
    trace = run["trace"].get("planning_traces", [])[index]
    calls = [item for item in run["calls"] if item.get("stage") == index + 1]
    with st.expander("Technical details: prompts, design, validation and records"):
        st.caption("Prepared responses are simulated. These saved messages and objects are the actual inputs and outputs recorded for this run.")
        for call_number, call in enumerate(calls):
            schema = call.get("schema", "")
            label = _model_call_title(call)
            with st.expander(f"{label} | {schema}"):
                st.text_area("System message", call.get("system", ""), height=90, key=f"journey-sys-{index}-{call_number}")
                st.text_area("Human message", call.get("human", ""), height=130, key=f"journey-user-{index}-{call_number}")
                st.json(call.get("response", {}), expanded=False)
                rationale = None if label == "LLM1B operational correction" else call.get("demonstration_decision_rationale")
                if rationale:
                    st.caption("Prepared decision rationale: " + rationale)
        with st.expander("Canonical ResearchDesign"):
            st.json(_design_for(experiment), expanded=False)
        with st.expander("Compiled ExperimentPlan"):
            st.json(experiment["plan"], expanded=False)
        with st.expander("Actual validation and correction records"):
            st.json({
                "preflight_validation": trace.get("preflight_validation"),
                "operational_correction_events": trace.get("operational_correction_events", []),
                "scientific_interpretation": _interpretation(run, experiment),
                "strategy_decision": _strategy(run, _interpretation(run, experiment)),
            }, expanded=False)


def _experiment_result(run: dict[str, Any], experiment: dict[str, Any], index: int) -> None:
    if index == 0:
        dates = _find_metric(experiment, "n_observations")
        rows = _find_metric(experiment, "rows_evaluated")
        cols = st.columns(4)
        cols[0].metric("Mean Pearson IC", _fmt(_find_metric(experiment, "mean_ic")))
        cols[1].metric("Mean Rank IC", _fmt(_find_metric(experiment, "mean_rank_ic")))
        cols[2].metric("Eligible dates", f"{int(dates or 0):,}")
        cols[3].metric("Evaluated observations", f"{int(rows or 0):,}")
        st.write("An information coefficient (IC) is a daily cross-sectional correlation between signal values and subsequent returns. A positive mean suggests higher momentum values tended to align with higher next-day returns in this synthetic panel.")
        st.caption("A positive descriptive mean alone does not quantify how unusual the association is under an inferential procedure.")
    elif index == 1:
        values = next((item for item in _step_results(experiment) if item.get("experiment_type") == "stats.permutation_test"), {})
        cols = st.columns(4)
        cols[0].metric("Observed mean IC", _fmt(values.get("observed_mean_ic")))
        cols[1].metric("Permutations", f"{int(values.get('permutations', 0)):,}")
        cols[2].metric("Two-sided p-value", _fmt_p(values.get("permutation_p_value")))
        cols[3].metric("Random seed", values.get("random_seed", "Not available"))
        st.write(f"The within-date permutation null had mean {_fmt(values.get('null_mean'))} and standard deviation {_fmt(values.get('null_std'), 6)}. Under the procedure's within-date exchangeability assumption, the observed result was unusual relative to that randomized null.")
        st.caption("A p-value is not the probability that the null hypothesis is true. Individual permutation draws are not persisted, so no null histogram is displayed.")
    elif index == 2:
        subgroup = _frame_for_role(run, experiment, "summary")
        if subgroup is not None and not subgroup.empty:
            st.bar_chart(subgroup.set_index("group")[["mean_ic", "mean_rank_ic"]], x_label="Existing volatility regime", y_label="Mean daily IC")
            st.dataframe(subgroup.rename(columns={"mean_ic": "Mean Pearson IC", "mean_rank_ic": "Mean Rank IC", "dates": "Dates", "observations": "Observations"}).style.format({"Mean Pearson IC": "{:.4f}", "Mean Rank IC": "{:.4f}"}), width="stretch", hide_index=True)
            st.write("The observed mean Pearson IC was " + "; ".join(f"{row['group']} volatility: {_fmt(row['mean_ic'])}" for _, row in subgroup.iterrows()) + ". This is a descriptive comparison using the dataset's existing labels.")
        st.caption("The subgroup operation does not test differences between regimes. The pattern does not establish that volatility causes stronger momentum predictiveness.")
    else:
        momentum = next((item for item in run["session"]["experiments"][0:4] if item.get("plan", {}).get("name") == "Momentum versus reversal paired IC comparison"), None)
        values = next((item.get("comparison") for item in _step_results(experiment) if isinstance(item.get("comparison"), dict)), {}) or {}
        cols = st.columns(4)
        cols[0].metric("Momentum mean IC", _fmt(values.get("mean_ic_left")))
        cols[1].metric("Reversal mean IC", _fmt(values.get("mean_ic_right")))
        cols[2].metric("Mean difference", _fmt(values.get("mean_ic_difference")))
        cols[3].metric("Paired p-value", _fmt_p(values.get("p_value_two_sided")))
        st.write(f"Signals: momentum = `momentum_5d`; reversal = `-return_3d`. The paired analysis uses {int(values.get('n_common_dates', 0))} common dates and HAC standard error {_fmt(values.get('hac_standard_error'), 6)}.")
        st.write(f"95% normal-approximation interval for momentum minus reversal: [{_fmt(values.get('confidence_interval_lower'))}, {_fmt(values.get('confidence_interval_upper'))}].")
        if momentum:
            st.caption("The direction is the left signal minus the right signal, as recorded by the paired comparison operation.")


def research_journey(run: dict[str, Any] | None, job: dict[str, Any] | None) -> None:
    st.title("Research Journey")
    st.write("Follow the evidence as each experiment answers one question and informs a prepared choice about what to examine next.")
    if not run:
        st.info("Start the demonstration from Research Overview. A running job continues while you explore other pages.")
        _show_run_progress(job)
        return
    experiments = run["session"]["experiments"]
    traces = run["trace"].get("planning_traces", [])
    hypotheses = {item["hypothesis_id"]: item["statement"] for item in run["session"].get("hypotheses", [])}
    labels = ["Initial momentum association", "Permutation inference", "Volatility regimes", "Momentum vs. reversal"]
    for index, experiment in enumerate(experiments):
        question = experiment["plan"]["research_question"]
        st.markdown(f"### {index + 1}. {labels[index] if index < len(labels) else experiment['plan']['name']}")
        st.markdown(f"**Question**  \n{question}")
        if index == 0:
            st.markdown("**Why this investigation?** It measures the initial momentum association with the declared next-day outcome. The observed mean Pearson IC is " + _fmt(_find_metric(experiment, "mean_ic")) + "; this descriptive estimate motivates, but does not replace, the later null comparison.")
        elif index == 1:
            result = next((item for item in _step_results(experiment) if item.get("experiment_type") == "stats.permutation_test"), {})
            st.markdown(
                "**Why this investigation?** It asks whether the observed mean IC is unusual under the specified within-date permutation null. The observed mean is "
                + _fmt(result.get("observed_mean_ic")) + " and the procedure reports p = "
                + _fmt_p(result.get("permutation_p_value"))
                + ". This conclusion is conditional on the method's exchangeability assumption."
            )
        elif index == 2:
            subgroup_for_reason = _frame_for_role(run, experiment, "summary")
            means = (
                ", ".join(f"{row['group']} { _fmt(row['mean_ic']) }" for _, row in subgroup_for_reason.iterrows())
                if subgroup_for_reason is not None and not subgroup_for_reason.empty else "unavailable"
            )
            st.markdown("**Why this investigation?** It describes whether predictive association varies across the dataset's existing volatility groups. The observed group mean ICs are " + means + ". This is descriptive; no between-group significance test is included.")
        elif index == 3:
            paired_for_reason = next((item.get("comparison") for item in _step_results(experiment) if isinstance(item.get("comparison"), dict)), {}) or {}
            st.markdown(
                "**Why this investigation?** It compares momentum with reversal on common dates to assess their relative predictive association. Momentum minus reversal is "
                + _fmt(paired_for_reason.get("mean_ic_difference")) + " (HAC SE "
                + _fmt(paired_for_reason.get("hac_standard_error"), 6) + ", two-sided p = "
                + _fmt_p(paired_for_reason.get("p_value_two_sided")) + ")."
            )
        design_hypothesis = _design_for(experiment).get("hypothesis")
        design_statement = (
            design_hypothesis.get("statement")
            if isinstance(design_hypothesis, dict)
            else design_hypothesis if isinstance(design_hypothesis, str) else None
        )
        active_ids = list(experiment.get("hypothesis_ids", []))
        matching_record = next(
            (item for item in run["session"].get("hypotheses", [])
             if design_statement and item.get("statement") == design_statement),
            None,
        )
        current_id = matching_record.get("hypothesis_id") if matching_record else (active_ids[-1] if active_ids else None)
        current_hypotheses = [hypotheses[current_id]] if current_id in hypotheses else ([design_statement] if design_statement else [])
        statements = current_hypotheses
        if statements:
            st.markdown("**Current experiment hypothesis**  \n" + " ".join(statements))
        historical = [item for item in run["session"].get("hypotheses", []) if item.get("hypothesis_id") != current_id]
        if historical:
            with st.expander("Earlier research hypotheses"):
                for item in historical:
                    st.write(f"{item.get('hypothesis_id', 'Hypothesis')}: {item.get('statement', '')}")
        trace = traces[index] if index < len(traces) else {}
        methods = trace.get("selected_templates", [])
        st.markdown("**Method**  \n" + (", ".join(f"`{name}`" for name in methods) or "Method record unavailable"))
        _experiment_result(run, experiment, index)
        interpretation = _interpretation(run, experiment)
        strategy = _strategy(run, interpretation)
        left, right = st.columns(2)
        with left:
            st.markdown("**Recorded LLM2A interpretation**")
            if interpretation:
                st.caption("Prepared response accepted after validation against persisted evidence.")
                for finding in interpretation.get("findings", []):
                    st.write(finding.get("claim", ""))
                for assessment in interpretation.get("hypothesis_assessments", []):
                    st.write(f"Hypothesis assessment: {assessment.get('assessment')}. {assessment.get('rationale', '')}")
                if interpretation.get("uncertainties"):
                    uncertainty = interpretation["uncertainties"][0]
                    st.write("**Remaining uncertainty:** " + uncertainty.get("question", ""))
            else:
                st.write("No interpretation record was saved for this experiment.")
            st.caption("The plain-language explanation above is derived from the persisted numerical outputs; it is not presented as LLM2A text.")
        with right:
            st.markdown("**Research strategy**")
            if strategy:
                st.write(f"**Decision:** {strategy.get('decision', 'unknown').upper()}")
                st.write(strategy.get("rationale", ""))
                if strategy.get("decision") == "continue":
                    st.write("**Next question:** " + (strategy.get("next_research_question") or "Not recorded"))
                else:
                    st.write(f"**Outcome:** The bounded session stopped with {run['session'].get('remaining_execution_budget')} execution slot remaining.")
            else:
                st.write("No accepted interpretation-origin strategy decision was recorded.")
        operations = experiment.get("trusted_operation_ids", [])
        st.caption("Trusted numerical operations: " + (", ".join(f"`{name}`" for name in operations) or "none recorded"))
        if trace.get("operational_correction_events"):
            with st.expander("Representation correction"):
                event = trace["operational_correction_events"][0]
                st.write("The compiler initially rejected a missing signal definition. The bounded correction supplied the explicit feature leaf; it preserved the research question and selected method.")
                st.code(event.get("trigger", "Compiler error not recorded"))
                st.write("Scientific projection preserved: " + str(event.get("scientific_projection_preserved", False)))
        _technical_details(run, experiment, index)
        if index < len(experiments) - 1:
            st.divider()
    st.subheader("Session conclusion")
    session = run["session"]
    st.info(f"The accepted final strategy selected STOP. {session.get('stopping_reason')} One execution slot remained.")
    st.caption("The stop closes this bounded synthetic-data demonstration. It does not assert that the scientific question is resolved for real markets.")


def agent_architecture() -> None:
    st.title("Agent Architecture")
    st.write("The model boundary makes bounded research decisions. LangGraph coordinates the workflow, while trusted code compiles and runs the numerical methods.")
    st.subheader("1. Scientific decisions")
    cols = st.columns(4)
    decisions = [
        ("LLM1", "Proposes a scientific experiment using the structured design contract."),
        ("LLM1B", "Repairs eligible operational representation errors while preserving the scientific choices."),
        ("LLM2A", "Interprets persisted evidence and records hypotheses, findings and uncertainties."),
        ("LLM2B", "Selects a subsequent research direction or stops the bounded session."),
    ]
    for col, (name, description) in zip(cols, decisions, strict=True):
        col.markdown(f"**{name}**")
        col.write(description)
        col.caption("Prepared/simulated in this public demonstration")
    st.subheader("2. Workflow orchestration")
    st.caption("Explanatory architecture diagram; it is manually authored and is not extracted from a runtime graph.")
    st.graphviz_chart(r'''digraph research {
      graph [rankdir=TB, bgcolor="transparent", nodesep=0.25, ranksep=0.34, pad=0.12];
      node [shape=box, style="rounded,filled", fillcolor="#f4f7fb", color="#8ca1b7", fontname="Arial", fontsize=10, margin="0.12,0.08"];
      edge [color="#52677d", arrowsize=0.7];
      llm1 [label="LLM1: Scientific planning"];
      design [label="ResearchDesign"];
      compile [label="Compiler and validator"];
      execute [label="Trusted numerical execution"];
      evidence [label="Persist evidence"];
      llm2a [label="LLM2A: Interpretation"];
      interpretation [label="Persist interpretation"];
      llm2b [label="LLM2B: Research strategy"];
      decision [label="Continue or stop", shape=diamond];
      plan [label="Next planning cycle"];
      report [label="Final report"];
      correction [label="LLM1B: Operational correction", fillcolor="#fff5e6"];
      llm1 -> design -> compile;
      compile -> correction [label="eligible representation error", color="#b1741b"];
      correction -> compile [label="preserve scientific choices", color="#b1741b"];
      compile -> execute [label="valid plan"];
      execute -> evidence -> llm2a -> interpretation -> llm2b -> decision;
      decision -> plan [label="continue"];
      plan -> llm1 [label="feedback", color="#356fa5", penwidth=1.5];
      decision -> report [label="stop"];
    }''', width="stretch")
    st.write("LangGraph carries `AdaptiveResearchState` between nodes. Conditional edges route accepted strategies to the next plan or the final report. The execution-attempt budget and recovery rules bound the loop.")
    st.subheader("3. Trusted computational engine")
    st.code("ResearchDesign -> ScientificTemplateRegistry -> ResearchDesignCompiler -> ExperimentPlan -> PlanValidator -> ExperimentExecutor -> registered operations", language="text")
    st.write("Structured specifications are translated into an allowlisted operation graph; model text is not executed as Python.")
    registry = _template_registry()
    operations = build_default_executor()._operation_registry
    cols = st.columns(2)
    cols[0].metric("Scientific templates", len(registry.all()))
    cols[1].metric("Registered operations", len(operations.names()))
    st.subheader("4. Persistent research memory")
    st.write("`AdaptiveResearchState` coordinates one graph execution. `ResearchSessionRecord` and linked records preserve experiments, evidence, interpretations and decisions. `ResearchLifecycle` validates these records and stores lifecycle history in SQLite; Parquet artifacts retain numerical outputs.")
    st.write("Persisted evidence is passed to LLM2A. An accepted interpretation and the trusted resource context are passed to LLM2B.")
    with st.expander("Scientific template catalog"):
        for template in registry.all():
            with st.expander(template.key):
                st.write(template.description)
                st.write("Required inputs: " + ", ".join(template.input_ports))
                st.write("Outputs: " + ", ".join(template.output_ports))
                st.write("Operations: " + ", ".join(template.operation_ids))
                st.write("Assumptions: " + ("; ".join(template.assumptions) or "No assumptions declared"))
                st.write("Limitations: " + ("; ".join(template.preconditions + template.temporal_requirements) or "No additional limitations declared"))
    with st.expander("Features, transforms and signal-expression grammar"):
        metadata = load_json(DATASET.with_suffix(".metadata.json"))
        st.write("Dataset features: " + ", ".join(metadata["feature_columns"]))
        feature_operations = [name for name in operations.names() if name.startswith("p1.features.")]
        st.write("Trusted feature transforms: " + ", ".join(feature_operations))
        st.write("Signals use a bounded AST of feature leaves and validated operators. Transform outputs are supplied by trusted handlers; arbitrary generated code is not accepted.")
    with st.expander("Search registered operation contracts"):
        query = st.text_input("Search operation, purpose or handler", key="architecture_operation_search").strip().lower()
        rows = []
        for operation_id in operations.names():
            operation = operations.get(operation_id)
            row = {
                "Operation": operation_id,
                "Purpose": operation.description,
                "Handler": getattr(operation.handler, "__qualname__", type(operation.handler).__name__),
                "Required inputs": ", ".join(sorted(operation.required_inputs)),
                "Optional inputs": ", ".join(sorted(operation.optional_inputs)),
                "Input types": json.dumps(dict(operation.input_types)),
                "Input roles": json.dumps(dict(operation.input_roles)),
                "Output types": json.dumps(dict(operation.output_types)),
                "Output roles": json.dumps(dict(operation.output_roles)),
            }
            if not query or query in json.dumps(row, default=str).lower():
                rows.append(row)
        st.dataframe(rows, width="stretch", hide_index=True, height=360)
    st.caption("The demonstration exercises five of the six templates. The temporal-partition template is available in the registry but is not used in this scenario.")


def _paired_interval_chart(value: dict[str, Any]) -> None:
    import altair as alt
    import pandas as pd

    frame = pd.DataFrame([{
        "Measure": "Momentum minus reversal",
        "Lower 95% interval": float(value["confidence_interval_lower"]),
        "Mean difference": float(value["mean_ic_difference"]),
        "Upper 95% interval": float(value["confidence_interval_upper"]),
    }])
    base = alt.Chart(frame).encode(
        x=alt.X("Lower 95% interval:Q", title="Mean daily IC difference"),
        x2="Upper 95% interval:Q",
        y=alt.Y("Measure:N", title=""),
        tooltip=["Measure:N", "Mean difference:Q", "Lower 95% interval:Q", "Upper 95% interval:Q"],
    )
    interval = base.mark_rule(color="#356fa5", strokeWidth=5)
    point = alt.Chart(frame).mark_point(color="#a43c35", size=100).encode(
        x=alt.X("Mean difference:Q", title="Mean daily IC difference"),
        y=alt.Y("Measure:N", title=""),
        tooltip=["Measure:N", "Mean difference:Q"],
    )
    st.altair_chart((interval + point).properties(title="Paired mean difference and 95% interval", height=100), width="stretch")


def scientific_results(run: dict[str, Any] | None) -> None:
    st.title("Scientific Results")
    if not run:
        st.info("Start the research demonstration to create a fresh set of results.")
        return
    experiments = run["session"]["experiments"]
    st.write("Four experiments evaluated signal association, a within-date randomization null, descriptive volatility subgroups and a paired comparison. Values below come from this session's persisted outputs.")
    st.subheader("1. Momentum and next-day returns")
    first = experiments[0]
    cols = st.columns(4)
    cols[0].metric("Mean Pearson IC", _fmt(_find_metric(first, "mean_ic")))
    cols[1].metric("Mean Rank IC", _fmt(_find_metric(first, "mean_rank_ic")))
    cols[2].metric("Eligible dates", f"{int(_find_metric(first, 'n_observations') or 0):,}")
    cols[3].metric("Evaluated rows", f"{int(_find_metric(first, 'rows_evaluated') or 0):,}")
    daily = _frame_for_role(run, first, "daily_ic_series")
    if daily is not None:
        st.line_chart(daily.set_index("date")[[name for name in ("ic", "rank_ic") if name in daily.columns]], x_label="Date", y_label="Daily information coefficient")
    st.caption("Each daily IC is a cross-sectional correlation. A positive average describes the direction of association; it does not alone establish statistical evidence.")
    st.subheader("2. Within-date permutation inference")
    second = experiments[1]
    permutation = next(item for item in _step_results(second) if item.get("experiment_type") == "stats.permutation_test")
    cols = st.columns(4)
    cols[0].metric("Observed mean IC", _fmt(permutation.get("observed_mean_ic")))
    cols[1].metric("Permutations", f"{int(permutation.get('permutations', 0)):,}")
    cols[2].metric("Two-sided p-value", _fmt_p(permutation.get("permutation_p_value")))
    cols[3].metric("Null mean / SD", f"{_fmt(permutation.get('null_mean'))} / {_fmt(permutation.get('null_std'), 4)}")
    null_summary = __import__("pandas").DataFrame({
        "Mean IC": [permutation.get("observed_mean_ic"), permutation.get("null_mean")],
    }, index=["Observed", "Permutation null mean"])
    st.bar_chart(null_summary, x_label="Reference", y_label="Mean daily IC")
    st.caption("The p-value compares the observed statistic with the generated within-date permutation null, conditional on its exchangeability assumption. It is not the probability that the null is true. The individual draws are not persisted, so no histogram is shown.")
    st.subheader("3. Association across existing volatility regimes")
    third = experiments[2]
    subgroup = _frame_for_role(run, third, "summary")
    if subgroup is not None and not subgroup.empty:
        chart_data = subgroup.set_index("group")[["mean_ic", "mean_rank_ic"]].rename(columns={"mean_ic": "Pearson IC", "mean_rank_ic": "Rank IC"})
        st.bar_chart(chart_data, x_label="Existing volatility regime", y_label="Mean daily IC")
        st.dataframe(subgroup.rename(columns={"group": "Regime", "mean_ic": "Mean Pearson IC", "mean_rank_ic": "Mean Rank IC", "dates": "Dates", "observations": "Rows"}).style.format({"Mean Pearson IC": "{:.4f}", "Mean Rank IC": "{:.4f}"}), width="stretch", hide_index=True)
        st.write("Observed Pearson IC means: " + "; ".join(f"{row['group']} volatility {_fmt(row['mean_ic'])}" for _, row in subgroup.iterrows()) + ".")
    st.caption("This is a descriptive subgroup summary. No between-regime significance test is performed, and the comparison is not causal.")
    st.subheader("4. Momentum compared with reversal")
    fourth = experiments[3]
    paired = next(item["comparison"] for item in _step_results(fourth) if isinstance(item.get("comparison"), dict))
    cols = st.columns(4)
    cols[0].metric("Momentum mean IC", _fmt(paired["mean_ic_left"]))
    cols[1].metric("Reversal mean IC", _fmt(paired["mean_ic_right"]))
    cols[2].metric("Momentum minus reversal", _fmt(paired["mean_ic_difference"]))
    cols[3].metric("Paired two-sided p", _fmt_p(paired["p_value_two_sided"]))
    _paired_interval_chart(paired)
    st.write(f"The paired estimate uses {int(paired['n_common_dates']):,} common dates. HAC standard error: {_fmt(paired['hac_standard_error'], 6)}. Direction: momentum minus reversal.")
    signal_artifacts = _artifacts(run, fourth, "daily_ic_series")
    if signal_artifacts:
        series = []
        for artifact in signal_artifacts:
            frame = load_artifact_frame(run, artifact)
            identity = json.dumps((artifact.get("scientific_metadata") or {}).get("scientific_parameters", {})).lower()
            series.append(frame.set_index("date")["ic"].rename("Reversal IC" if "reversal" in identity else "Momentum IC"))
        import pandas as pd

        st.line_chart(pd.concat(series, axis=1).sort_index(), x_label="Date", y_label="Daily information coefficient")
        st.caption("The series show both signals on their shared evaluation dates. The interval above summarizes the paired difference.")
    st.subheader("What this demonstration establishes")
    st.write("The software compiled and executed the declared methods on a bundled synthetic panel, persisted their outputs and independently reproduced the numerical checks.")
    st.warning("These results do not establish real-market predictiveness, profitability, causality, external generalization or reliable live autonomous scientific reasoning.")
    verification = run["verification"]
    passed = bool(verification.get("all_checks_passed"))
    st.success(f"Independent numerical verification: {'PASS' if passed else 'FAIL'} | {len(verification.get('checks', []))} checks") if passed else st.error(f"Independent numerical verification failed ({len(verification.get('checks', []))} checks).")
    with st.expander("Full precision verification results"):
        st.dataframe(verification.get("checks", []), width="stretch", hide_index=True)
    _downloads(run)


def _downloads(run: dict[str, Any]) -> None:
    session = run["session"]
    folder: Path = run["directory"]
    with st.expander("Reports and exports"):
        for label, filename, mime in [
            ("Markdown report", "report.md", "text/markdown"),
            ("Standalone HTML report", "report.html", "text/html"),
            ("Session record", "session.json", "application/json"),
            ("Runtime objects", "runtime_objects.json", "application/json"),
            ("Execution trace", "trace.json", "application/json"),
            ("Prepared model boundary", "demo_model_boundary.json", "application/json"),
            ("Independent verification", "independent_verification.json", "application/json"),
            ("Captured console output", "frontend_console.log", "text/plain"),
        ]:
            path = folder / filename
            if path.is_file():
                st.download_button(label, path.read_bytes(), file_name=filename, mime=mime, key=f"download-{filename}-{session['research_session_id']}")
        st.download_button("Download sanitized report bundle", export_zip(run), file_name=f"{session['research_session_id']}-research.zip", mime="application/zip", type="primary")


def _model_interactions(run: dict[str, Any]) -> None:
    st.subheader("Model interactions")
    st.caption("Every response below is prepared/simulated. The prompts and outputs are the actual saved model-boundary records from this run.")
    for index, call in enumerate(run["calls"]):
        label = _model_call_title(call)
        with st.expander(f"{label} | Experiment {call.get('stage', '?')}"):
            st.text_area("System message", call.get("system", ""), height=120, key=f"tech-system-{index}")
            st.text_area("Human message", call.get("human", ""), height=180, key=f"tech-human-{index}")
            st.json(call.get("response", {}), expanded=False)
            if label == "LLM1B operational correction":
                st.caption("This call is classified from its operational-correction system instruction and missing-signal validation context; it uses the ResearchDesign schema.")
            elif call.get("demonstration_decision_rationale"):
                st.caption("Prepared rationale: " + call["demonstration_decision_rationale"])


def _intermediate_objects(run: dict[str, Any]) -> None:
    st.subheader("Intermediate objects")
    for index, experiment in enumerate(run["session"]["experiments"]):
        with st.expander(f"Experiment {index + 1}: {experiment['plan']['name']}"):
            design = _design_for(experiment)
            st.markdown("**Signal expressions**")
            expressions = _signal_expressions(design)
            if expressions:
                for name, expression in expressions.items():
                    st.write(f"`{name} = {_expression_text(expression)}`")
                    try:
                        st.json(SignalExpression.model_validate(expression).model_dump(mode="json"), expanded=False)
                    except Exception as exc:
                        st.warning(f"Signal expression validation failed: {exc}")
            else:
                st.write("This design selects an existing declared signal feature.")
            st.markdown("**Canonical ResearchDesign**")
            st.json(design, expanded=False)
            st.markdown("**Compiled ExperimentPlan and dependency bindings**")
            st.json(experiment["plan"], expanded=False)


def _execution_evidence(run: dict[str, Any]) -> None:
    st.subheader("Execution and evidence")
    operation_registry = build_default_executor()._operation_registry
    for index, experiment in enumerate(run["session"]["experiments"]):
        st.markdown(f"### Experiment {index + 1}: {experiment['plan']['name']}")
        st.write("Execution outcome: " + experiment.get("execution_status", "unknown"))
        rows = []
        for step in experiment["plan"].get("steps", []):
            definition = operation_registry.get(step.get("operation"))
            rows.append({
                "Operation": step.get("operation"),
                "Purpose": step.get("description", ""),
                "Outcome": experiment.get("execution_status"),
                "Dependencies": ", ".join(step.get("depends_on", [])) or "Dataset/input artifact",
                "Output types": json.dumps(dict(definition.output_types)) if definition else "Not declared",
            })
        st.dataframe(rows, width="stretch", hide_index=True)
        with st.expander("Persisted numerical outputs"):
            st.json(experiment.get("metrics", {}), expanded=False)
        with st.expander("Evidence records"):
            ids = set(experiment.get("evidence_ids", []))
            st.json([item for item in run["session"].get("evidence", []) if item.get("evidence_id") in ids], expanded=False)
        with st.expander("Artifact previews"):
            for artifact in experiment.get("output_artifacts", []):
                metadata = artifact.get("scientific_metadata") or {}
                st.write(f"{metadata.get('semantic_role', 'Artifact')} | {metadata.get('structural_type', 'unknown type')}")
                try:
                    frame = load_artifact_frame(run, artifact)
                    st.dataframe(frame.head(8), width="stretch", hide_index=True)
                except (ValueError, OSError, ImportError):
                    st.caption("No bounded table preview is available for this artifact.")


def _research_memory(run: dict[str, Any]) -> None:
    st.subheader("Research memory")
    session = run["session"]
    decisions = session.get("decisions", [])
    strategy_count = sum(item.get("origin") == "interpretation" for item in decisions)
    initial_count = sum(item.get("origin") != "interpretation" for item in decisions)
    st.write("The graph state coordinates the current run. The session record and lifecycle store the durable research history.")
    cols = st.columns(4)
    cols[0].metric("Initial lifecycle decisions", initial_count)
    cols[1].metric("Interpretation strategy decisions", strategy_count)
    cols[2].metric("Evidence records", len(session.get("evidence", [])))
    cols[3].metric("Scientific interpretations", len(session.get("scientific_interpretations", [])))
    st.caption(f"There are {len(decisions)} total persisted decisions: {initial_count} initial lifecycle decision(s) and {strategy_count} interpretation-origin strategy decisions.")
    with st.expander("ResearchSessionRecord"):
        st.json(session, expanded=False)
    with st.expander("Representative AdaptiveResearchState snapshot"):
        st.json(run["trace"].get("workflow_state", {}), expanded=False)
    for label, key in [
        ("Hypotheses", "hypotheses"),
        ("Evidence", "evidence"),
        ("ScientificInterpretationRecord", "scientific_interpretations"),
        ("Research decisions", "decisions"),
    ]:
        with st.expander(label):
            st.json(session.get(key, []), expanded=False)
    history = Path(run["directory"]) / "lifecycle.sqlite"
    if history.is_file():
        with st.expander("Read-only SQLite lifecycle chronology"):
            try:
                with sqlite3.connect(f"file:{history.as_posix()}?mode=ro", uri=True) as connection:
                    records = connection.execute(
                        "SELECT version, event, created_at FROM history WHERE session_id = ? ORDER BY version",
                        (session["research_session_id"],),
                    ).fetchall()
                st.dataframe([{"Version": version, "Event": event, "Created at": created} for version, event, created in records], width="stretch", hide_index=True)
            except sqlite3.Error as exc:
                st.warning(f"Read-only lifecycle history is unavailable: {exc}")


def _technical_inspector(run: dict[str, Any] | None, job: dict[str, Any] | None) -> None:
    st.title("Technical Inspector")
    sections = ["Model interactions", "Intermediate objects", "Execution and evidence", "Research memory", "Logs and exports"]
    section = st.selectbox("Technical section", sections, key="technical_section")
    if job and job["status"] in {"RUNNING", "QUEUED", "VERIFYING"}:
        _show_run_progress(job)
        with st.expander("Captured output so far"):
            st.code("\n".join(job.get("logs", [])[-200:]) or "No subprocess output yet.", language="text")
    if not run:
        st.info("Detailed run objects appear here after a successful fresh demonstration.")
        return
    if section == "Model interactions":
        _model_interactions(run)
    elif section == "Intermediate objects":
        _intermediate_objects(run)
    elif section == "Execution and evidence":
        _execution_evidence(run)
    elif section == "Research memory":
        _research_memory(run)
    else:
        st.subheader("Logs and exports")
        with st.expander("Captured UTF-8 subprocess output"):
            st.code("\n".join(run.get("console_output", [])), language="text")
        _downloads(run)


job = _sync_job()
run = _current_run()
if job and job["status"] == "FAILED":
    st.error("The demonstration failed and its execution lock has been released. You can start a fresh run from Research Overview.")
    with st.expander("Failure details and captured logs"):
        st.code(job.get("error") or "No error detail was returned.")
        st.code("\n".join(job.get("logs", [])[-100:]) or "No subprocess output was captured.", language="text")
if job:
    st.sidebar.caption(f"Research job: {job['status'].lower()} | {job['stage']}")
if st.sidebar.button(
    "Clear completed session",
    disabled=bool(job and job["status"] in {"RUNNING", "QUEUED", "VERIFYING"}),
):
    if run:
        cleanup_run(run)
    st.session_state.pop("active_run", None)
    st.session_state.pop("last_runtime", None)
    st.session_state.pop("demo_job", None)
    st.rerun()

if page == "Research Overview":
    research_overview(run, job)
elif page == "Research Journey":
    research_journey(run, job)
elif page == "Agent Architecture":
    agent_architecture()
elif page == "Scientific Results":
    scientific_results(run)
else:
    _technical_inspector(run, job)
