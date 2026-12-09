"""Explicitly simulated model boundary for the university workflow demonstration."""
from __future__ import annotations

import json
import html
import math
import re
import time
from typing import Any
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from quant_agent.schemas.research_design import ResearchDesign


OBJECTIVE = (
    "Investigate the predictive usefulness of short-term quantitative signals, determine whether "
    "their predictive association is statistically supported under appropriate assumptions, "
    "investigate its dependence on market conditions, and compare alternative signals."
)


def _json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def _messages(value: Any) -> list[tuple[str, str]]:
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                result.append((str(item[0]), str(item[1])))
        if result:
            return result
    messages = value.to_messages() if hasattr(value, "to_messages") else []
    return [(getattr(message, "type", ""), str(getattr(message, "content", ""))) for message in messages]


def _find_packet(messages: list[tuple[str, str]], key: str) -> dict[str, Any]:
    for role, content in messages:
        if role != "human":
            continue
        for obj in _json_objects(content):
            if key in obj:
                return obj
    raise ValueError(f"simulated provider could not find required runtime field {key!r}")


def _leaf(feature: str) -> dict[str, Any]:
    return {"kind": "feature", "feature": feature}


class UniversityDemoModel:
    """Runnable-compatible prepared responses that consume real graph context."""

    def __init__(self) -> None:
        self.stage = 1
        self.calls: list[dict[str, Any]] = []
        self.hypothesis_id: str | None = None

    def with_structured_output(self, schema: Any, **_: Any) -> RunnableLambda:
        schema_name = schema.__name__ if isinstance(schema, type) else str(schema.get("title", ""))
        return RunnableLambda(lambda prompt: self._respond(schema, schema_name, prompt))

    def _respond(self, schema: Any, name: str, prompt: Any) -> dict[str, Any]:
        messages = _messages(prompt)
        system = "\n".join(content for role, content in messages if role == "system")
        human = "\n".join(content for role, content in messages if role == "human")
        if schema is ResearchDesign or name == "ResearchDesign":
            payload = self._design(system, human)
        elif name == "LLM2AScientificInterpretation":
            payload = self._interpretation(_find_packet(messages, "allowed_hypothesis_ids"))
        elif name == "LLM2BResearchStrategyDecision":
            packet = _find_packet(messages, "available_capabilities")
            payload = self._strategy(packet)
        elif name == "ResearchFinalSynthesis":
            payload = self._synthesis(_find_packet(messages, "experiments"))
        else:
            raise ValueError(f"unsupported simulated structured schema: {name}")
        rationale = self._rationale(name)
        self.calls.append({"schema": name, "stage": self.stage, "system": system, "human": human,
                           "response": payload, "label": "SIMULATED PREPARED DECISION",
                           "demonstration_decision_rationale": rationale})
        if name == "ResearchDesign":
            print(f"[DEMO DECISION RATIONALE] {rationale}")
        if schema is ResearchDesign or name == "ResearchDesign":
            # Preserve the provider wire boundary: canonical code reads raw JSON,
            # normalizes it, then validates/converts it to ResearchDesign.
            return {"raw": AIMessage(content=json.dumps(payload, ensure_ascii=False)),
                    "parsed": payload, "parsing_error": None}
        return {"raw": AIMessage(content=json.dumps(payload, ensure_ascii=False)),
                "parsed": payload, "parsing_error": None}

    def _rationale(self, schema_name: str) -> str:
        if schema_name == "ResearchDesign":
            return {
                1: "Start with the declared five-day momentum feature, then summarize daily IC uncertainty without inventing a p-value.",
                2: "Use the registered within-date permutation null and its fixed seed to evaluate the unresolved inferential question.",
                3: "Describe daily IC by the dataset's existing volatility_state labels; do not claim a between-regime significance test.",
                4: "Construct reversal as the negative three-day return and compare momentum minus reversal on common dates.",
            }.get(self.stage, "No prepared rationale is available for this planning stage.")
        if schema_name == "LLM2AScientificInterpretation":
            return "Assess only current persisted outputs and cite invocation-local evidence and metric references."
        if schema_name == "LLM2BResearchStrategyDecision":
            return "Continue only to the prepared next question linked to the current uncertainty, or stop after the declared four-question scope."
        return "Final report synthesis is disabled in favor of the persisted accepted interpretation."

    def _design(self, system: str, human: str) -> dict[str, Any]:
        # Stage is selected by the accepted strategy call and checked against actual
        # accumulated context, not advanced merely because a model call occurred.
        lower = human.lower()
        if self.stage > 1 and not any(word in lower for word in ("permutation", "volatility regime", "compare", "reversal")):
            raise ValueError("follow-up ResearchDesign request lacks the accepted strategy context")
        question = {
            1: "Does five-day momentum exhibit positive predictive association with next-day returns?",
            2: "Is the observed mean momentum IC unusual under a within-date permutation null?",
            3: "How does five-day momentum predictive association vary across the existing volatility regimes?",
            4: "How does five-day momentum compare with short-term reversal on common evaluation dates?",
        }.get(self.stage)
        if question is None:
            raise ValueError("no prepared design is available for this graph iteration")
        hypothesis = {
            1: "Five-day momentum has a positive mean daily information coefficient with next-day returns.",
            2: "The observed mean momentum IC differs from the within-date permutation null.",
            3: "The descriptive daily momentum IC varies across the dataset's existing volatility regimes.",
            4: "The mean daily momentum IC differs from the short-term reversal IC on common dates.",
        }[self.stage]
        signal = _leaf("momentum_5d")
        if self.stage == 1 and "Make one operational ResearchDesign correction" not in system:
            return {"version": 1, "question": "Does momentum_5d exhibit positive predictive association with next-day returns?", "hypothesis": hypothesis,
                    "signal": None, "signal_definitions": {}, "feature_transforms": [],
                    "memory_references": [], "analyses": [
                        {"template": "predictive_association", "parameters": {"min_observations": 3},
                         "label": "momentum_eval", "inputs": {"panel": "@dataset", "signal": "@signal"}},
                        {"template": "ic_statistics_inference", "parameters": {}, "label": "ic_stats",
                         "inputs": {"ic_observations": "momentum_eval.ic_observations"}},
                    ], "name": "Momentum association and IC statistics"}
        if "Make one operational ResearchDesign correction" in system:
            return {"version": 1, "question": "Does momentum_5d exhibit positive predictive association with next-day returns?", "hypothesis": hypothesis,
                    "signal": None, "signal_definitions": {"momentum_5d": signal}, "feature_transforms": [],
                    "memory_references": [], "analyses": [
                        {"template": "predictive_association", "parameters": {"min_observations": 3},
                         "label": "momentum_eval", "inputs": {"panel": "@dataset", "signal": "@signal:momentum_5d"}},
                        {"template": "ic_statistics_inference", "parameters": {}, "label": "ic_stats",
                         "inputs": {"ic_observations": "momentum_eval.ic_observations"}},
                    ], "name": "Momentum association and IC statistics"}
        if self.stage == 2:
            analyses = [{"template": "permutation_inference", "parameters": {"n_permutations": 500, "random_seed": 42},
                         "label": "momentum_permutation", "inputs": {"panel": "@dataset", "signal": "@signal"}}]
            return self._base(question, hypothesis, signal, analyses, "Momentum within-date permutation inference")
        if self.stage == 3:
            analyses = [{"template": "conditional_association", "parameters": {"group_column": "volatility_state", "min_observations": 3},
                         "label": "volatility_conditional", "inputs": {"panel": "@dataset", "signal": "@signal"}}]
            return self._base(question, hypothesis, signal, analyses, "Momentum by volatility regime")
        if self.stage == 4:
            analyses = [
                {"template": "predictive_association", "parameters": {"min_observations": 3}, "label": "momentum_eval",
                 "inputs": {"panel": "@dataset", "signal": "@signal:momentum"}},
                {"template": "predictive_association", "parameters": {"min_observations": 3}, "label": "reversal_eval",
                 "inputs": {"panel": "@dataset", "signal": "@signal:reversal"}},
                {"template": "compare_ic_evaluations", "parameters": {"max_lag": 5}, "label": "paired_comparison",
                 "inputs": {"left": "momentum_eval.ic_observations", "right": "reversal_eval.ic_observations"}},
            ]
            return {"version": 1, "question": question, "hypothesis": hypothesis, "signal": None,
                    "signal_definitions": {"momentum": _leaf("momentum_5d"), "reversal": {
                        "kind": "unary", "operator": "negate", "children": [_leaf("return_3d")] }},
                    "feature_transforms": [], "memory_references": [], "analyses": analyses,
                    "name": "Momentum versus reversal paired IC comparison"}
        raise ValueError("invalid demo stage")

    @staticmethod
    def _base(question: str, hypothesis: str, signal: dict[str, Any], analyses: list[dict[str, Any]], name: str) -> dict[str, Any]:
        return {"version": 1, "question": question, "hypothesis": hypothesis, "signal": signal,
                "signal_definitions": {}, "feature_transforms": [], "memory_references": [],
                "analyses": analyses, "name": name}

    def _interpretation(self, packet: dict[str, Any]) -> dict[str, Any]:
        ids = packet["allowed_hypothesis_ids"]
        if not ids:
            raise ValueError("demo requires persisted active hypothesis identifiers")
        self.hypothesis_id = ids[-1]
        evidence = packet["evidence"]
        evidence_ref = evidence[0]["evidence_ref"]
        metric_refs = evidence[0]["metric_refs"]
        metrics = evidence[0]["metrics"]
        selected = metric_refs[0] if metric_refs else None
        claim = f"Observed persisted evidence from the executed {packet['methodology']['selected_templates'][0]['identifier']} experiment."
        limitations = ["Synthetic panel only; no real-market, profitability, causal, or external-generalization claim."]
        uncertainty = "Does the current experiment's inferential or conditional result support a broader conclusion?"
        if self.stage == 1:
            uncertainty = "Is the positive descriptive momentum association unusual under a within-date permutation null?"
        elif self.stage == 2:
            uncertainty = "Does the descriptive momentum association vary across observed volatility regimes?"
        elif self.stage == 3:
            uncertainty = "How does momentum compare with short-term reversal on the same evaluation dates?"
        else:
            uncertainty = "Would independent real-market data reproduce these synthetic-panel comparisons?"
        return {"hypothesis_assessments": [{"hypothesis_id": hypothesis_id,
                 "assessment": ("provisionally_supported" if self.stage == 1 else "inconclusive" if self.stage == 2 else "mixed")
                 if hypothesis_id == ids[-1] else "untested",
                 "rationale": ("This experiment provides method-bounded evidence for its active hypothesis." if hypothesis_id == ids[-1]
                               else "This later experiment does not retest the earlier hypothesis."),
                 "evidence_refs": [evidence_ref] if hypothesis_id == ids[-1] else []} for hypothesis_id in ids],
                "findings": [{"claim": claim, "evidence_refs": [evidence_ref], "metric_refs": [selected] if selected else [],
                              "limitations": limitations, "nature": "qualified_interpretation"}],
                "uncertainties": [{"question": uncertainty, "why_unresolved": "The current experiment does not directly answer this next question.",
                                   "evidence_refs": [evidence_ref]}], "limitations": limitations}

    def _strategy(self, packet: dict[str, Any]) -> dict[str, Any]:
        iteration = int(packet["iteration"])
        uncertainties = packet["interpretation"]["uncertainties"]
        evidence = packet["interpretation"]["evidence"]
        limitations = packet["interpretation"]["limitations"]
        if iteration < 4:
            self.stage = iteration + 1
            question = {
                1: "Is the momentum association unusual under a within-date permutation null?",
                2: "How does momentum association vary across existing volatility regimes?",
                3: "How does five-day momentum compare with short-term reversal on common dates?",
            }[iteration]
            capability = {1: "permutation_inference", 2: "conditional_association", 3: "compare_ic_evaluations"}[iteration]
            cols = {item["identity"]: item["resource_ref"] for item in packet["available_resources"]}
            resource_names = ["momentum_5d", "future", "Date"] if iteration == 1 else (
                ["momentum_5d", "volatility_state", "future", "Date"] if iteration == 2 else
                ["momentum_5d", "return_3d", "future", "Date"])
            caps = {item["identifier"]: item["capability_ref"] for item in packet["available_capabilities"]}
            return {"decision": "continue", "next_question": question,
                    "motivating_uncertainty_refs": [uncertainties[0]["uncertainty_ref"]],
                    "motivating_evidence_refs": [evidence[0]["evidence_ref"]],
                    "relevant_limitation_refs": ["L1"] if limitations else [],
                    "relevant_capability_refs": [caps[capability]],
                    "required_available_resource_refs": [cols[name] for name in resource_names],
                    "expected_information": "Reduce one unresolved uncertainty using the declared trusted method and current synthetic dataset.",
                    "decision_rationale": "This prepared demonstration choice follows the accepted uncertainty and cites the current evidence; it is not live model reasoning."}
        self.stage = 4
        cols = {item["identity"]: item["resource_ref"] for item in packet["available_resources"]}
        caps = {item["identifier"]: item["capability_ref"] for item in packet["available_capabilities"]}
        return {"decision": "stop", "next_question": None, "motivating_uncertainty_refs": [],
                "motivating_evidence_refs": [item["evidence_ref"] for item in evidence[:1]],
                "relevant_limitation_refs": ["L1"] if limitations else [],
                "relevant_capability_refs": [], "required_available_resource_refs": [],
                "expected_information": "The four-experiment demonstration scope is complete.",
                "decision_rationale": "The planned synthetic-data questions have been executed and persisted. Stop this bounded demonstration; real-market validation and broader methods remain unresolved."}

    @staticmethod
    def _synthesis(packet: dict[str, Any]) -> dict[str, Any]:
        ids = packet.get("evidence_ids", [])
        return {"verdict": "inconclusive", "summary": "Offline demonstration finalized from four actual trusted executions over a synthetic panel; prepared model responses were used only at inference boundaries.",
                "economic_viability": "not_evaluated", "evidence_ids": ids,
                "supporting_evidence_ids": ids, "contradicting_evidence_ids": [],
                "limitations": ["Prepared decisions are not live inference.", "Synthetic data does not establish real-market validity.", "No profitability or causal analysis was performed."],
                "uncertainty": ["Independent real-market replication remains outstanding."]}


def _svg_line(values: list[float], title: str, color: str = "#275dad") -> str:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return ""
    width, height, pad = 760, 300, 42
    lo, hi = min(finite), max(finite)
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    pts = []
    for i, value in enumerate(finite):
        x = pad + (width - 2 * pad) * i / max(1, len(finite) - 1)
        y = height - pad - (height - 2 * pad) * (value - lo) / (hi - lo)
        pts.append(f"{x:.1f},{y:.1f}")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">'
            f'<rect width="100%" height="100%" fill="white"/><text x="{pad}" y="24" font-size="17">{html.escape(title)}</text>'
            f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#777"/>'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>'
            f'<text x="{pad}" y="{height-8}" font-size="12">{lo:.4g}</text>'
            f'<text x="{width-pad-65}" y="{height-8}" font-size="12">{hi:.4g}</text></svg>')


def _svg_group(rows: list[dict[str, Any]], metric: str, title: str) -> str:
    values = [(str(row["group"]), float(row[metric])) for row in rows if row.get(metric) is not None]
    if not values:
        return ""
    width, height = 760, 300
    low = min(0.0, *(value for _, value in values))
    high = max(0.0, *(value for _, value in values))
    span = high - low or 1.0
    top, bottom = 55, 240
    zero_y = bottom - (0.0 - low) / span * (bottom - top)
    bars = []
    bar_width = min(100, 450 / len(values))
    for index, (label, value) in enumerate(values):
        x = 150 + index * (500 / len(values))
        y_value = bottom - (value - low) / span * (bottom - top)
        y, h = min(zero_y, y_value), abs(zero_y - y_value)
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{max(h,1):.1f}" fill="#3873b8"/><text x="{x:.1f}" y="265" font-size="13">{html.escape(label)}</text><text x="{x:.1f}" y="{y-6:.1f}" font-size="12">{value:.4f}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="32" y="28" font-size="17">{html.escape(title)}</text><line x1="100" y1="{zero_y:.1f}" x2="710" y2="{zero_y:.1f}" stroke="#555"/>{"".join(bars)}</svg>'


def _svg_permutation(observed: float, null_mean: float, null_std: float, p_value: float) -> str:
    low, high = null_mean - null_std, null_mean + null_std
    x0, x1, y = 90, 700, 145
    span = max(abs(observed), abs(low), abs(high), 1e-9) * 1.15
    coord = lambda value: x0 + (value + span) / (2 * span) * (x1 - x0)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 230"><rect width="100%" height="100%" fill="white"/>'
            f'<text x="32" y="28" font-size="17">Permutation summary (null mean ± 1 SD; not the full null distribution)</text>'
            f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#555"/><line x1="{coord(low):.1f}" y1="{y}" x2="{coord(high):.1f}" y2="{y}" stroke="#789" stroke-width="12"/>'
            f'<line x1="{coord(null_mean):.1f}" y1="{y-20}" x2="{coord(null_mean):.1f}" y2="{y+20}" stroke="#345" stroke-width="3"/>'
            f'<line x1="{coord(observed):.1f}" y1="{y-32}" x2="{coord(observed):.1f}" y2="{y+32}" stroke="#bd3a32" stroke-width="4"/>'
            f'<text x="32" y="198" font-size="13">Observed mean IC {observed:.5f}; permutation p = {p_value:.6g}; null mean {null_mean:.5f}, SD {null_std:.5f}</text></svg>')


def _svg_paired_comparison(result: dict[str, Any]) -> str:
    low, high = float(result["confidence_interval_lower"]), float(result["confidence_interval_upper"])
    mean = float(result["mean_ic_difference"])
    x0, x1, y = 95, 700, 125
    span = max(abs(low), abs(high), 1e-9) * 1.15
    coord = lambda value: x0 + (value + span) / (2 * span) * (x1 - x0)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 220"><rect width="100%" height="100%" fill="white"/>'
            f'<text x="32" y="28" font-size="17">Paired difference: momentum minus reversal</text><line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#555"/>'
            f'<line x1="{coord(low):.1f}" y1="{y}" x2="{coord(high):.1f}" y2="{y}" stroke="#3873b8" stroke-width="8"/>'
            f'<line x1="{coord(mean):.1f}" y1="{y-20}" x2="{coord(mean):.1f}" y2="{y+20}" stroke="#bd3a32" stroke-width="4"/>'
            f'<text x="32" y="185" font-size="13">Mean {mean:.5f}; 95% normal CI [{low:.5f}, {high:.5f}], n={result["n_common_dates"]}, p={result["p_value_two_sided"]:.6g}</text></svg>')


def write_demo_artifacts(output_dir: Path, session: Any, calls: list[dict[str, Any]], lifecycle: Any) -> None:
    """Export actual persisted records, prepared model traces, plots and standalone HTML."""
    import pandas as pd

    (output_dir / "demo_model_boundary.json").write_text(
        json.dumps(calls, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    actual = {"session": session.model_dump(mode="json"), "workflow_mode": "offline simulated inference; real execution",
              "inference_calls": len(calls), "network_requests": 0, "experiments": []}
    visualizations = []
    for experiment in session.experiments:
        details = {"experiment_id": experiment.experiment_id, "question": experiment.plan.research_question,
                   "status": experiment.execution_status, "metrics": experiment.metrics,
                   "evidence_ids": experiment.evidence_ids, "artifact_ids": [], "artifacts": []}
        for ref in experiment.output_artifacts:
            details["artifact_ids"].append(ref.artifact_id)
            try:
                frame = lifecycle.store.load_frame(ref)
            except Exception:
                continue
            if isinstance(frame, pd.DataFrame):
                record = {"artifact_id": ref.artifact_id, "columns": list(map(str, frame.columns)),
                          "rows": len(frame), "sample": frame.head(5).to_dict(orient="records")}
                if len(frame) <= 10:
                    record["all_rows"] = frame.to_dict(orient="records")
                details["artifacts"].append(record)
                if {"group", "mean_ic", "mean_rank_ic"}.issubset(frame.columns):
                    rows = frame.to_dict(orient="records")
                    visualizations.extend([
                        _svg_group(rows, "mean_ic", "Mean Pearson IC by volatility regime"),
                        _svg_group(rows, "mean_rank_ic", "Mean Rank IC by volatility regime"),
                    ])
                for column in ("ic", "rank_ic", "mean_ic", "mean_rank_ic"):
                    if column in frame and pd.api.types.is_numeric_dtype(frame[column]):
                        visualizations.append(_svg_line(frame[column].dropna().tolist(),
                            f"{experiment.plan.name}: {column}"))
                        break
        for step_result in (experiment.metrics.get("step_results", {}) or {}).values():
            if step_result.get("experiment_type") == "stats.permutation_test":
                visualizations.append(_svg_permutation(
                    float(step_result["observed_mean_ic"]), float(step_result["null_mean"]),
                    float(step_result["null_std"]), float(step_result["permutation_p_value"])))
            comparison = step_result.get("comparison")
            if isinstance(comparison, dict) and comparison.get("inference_status") == "estimable":
                visualizations.append(_svg_paired_comparison(comparison))
        actual["experiments"].append(details)
    (output_dir / "runtime_objects.json").write_text(json.dumps(actual, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report = (output_dir / "report.md").read_text(encoding="utf-8")
    report = report.replace("# Adaptive Research Session", "# University Research Workflow Demonstration\n\n> Offline simulation: prepared structured decisions; all listed scientific computations and persistence were executed by trusted application code.")
    report += "\n## Demonstration interpretation boundary\n\nLLM1, LLM2A and LLM2B responses were prepared demonstration fixtures. They are not live model reasoning. The numerical results, validation, execution, evidence, lifecycle records and routing were produced by the application.\n"
    report += "\nThe registered permutation operation returns the observed mean IC, two-sided permutation p-value, permutation count, seed, null mean and null standard deviation. It does not expose the full null distribution, so no null histogram is presented. The volatility regime summary is descriptive and does not test between-regime differences. In the final comparison, the compiled left operand is momentum and the right operand is reversal; the reported paired difference is momentum minus reversal.\n"
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    rendered = "\n".join(visualizations) or "<p>Persisted output artifacts did not contain plottable numeric series.</p>"
    html_doc = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                "<title>University Research Workflow Demonstration</title><style>body{font:16px/1.55 system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#172033}h1,h2{color:#123c70}.notice{padding:1rem;background:#fff4ce;border-left:4px solid #b7791f}pre{white-space:pre-wrap;background:#f3f5f8;padding:1rem}svg{max-width:100%;height:auto;margin:1rem 0;border:1px solid #ddd}</style><body>"
                f"<h1>University Research Workflow Demonstration</h1><p class='notice'>Prepared simulated inference responses; trusted numerical operations, validation, lifecycle persistence and adaptive routing ran locally.</p>"
                f"<h2>Persisted research report</h2><pre>{html.escape(report)}</pre><h2>Plots from persisted artifacts</h2>{rendered}"
                f"<h2>Session</h2><p>{html.escape(session.research_session_id)} — {len(session.experiments)} experiment records</p></body></html>")
    (output_dir / "report.html").write_text(html_doc, encoding="utf-8")
    (output_dir / "plots").mkdir(exist_ok=True)
    for index, svg in enumerate(visualizations, 1):
        (output_dir / "plots" / f"plot-{index:02d}.svg").write_text(svg, encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({"demo_mode": True, "simulated_inference_calls": len(calls),
                     "network_inference_requests": 0, "html_report": str((output_dir / "report.html").resolve()),
                     "runtime_objects": str((output_dir / "runtime_objects.json").resolve()),
                     "model_trace": str((output_dir / "demo_model_boundary.json").resolve()),
                     "plot_files": [str(path.resolve()) for path in sorted((output_dir / "plots").glob("*.svg"))]})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
