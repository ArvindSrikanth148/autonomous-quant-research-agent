"""Opt-in live and offline replay entry point for bounded adaptive research."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.model_provider import GroqTaskBudget, GroqUsageLedger, create_chat_model
from quant_agent.research.plan_validator import validate_plan
from quant_agent.research.research_lifecycle import (
    ResearchLifecycle,
    ResearchLifecycleError,
    ResearchSessionStore,
)
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.research_records import (
    DatasetColumnDescription,
    DatasetReference,
    ResearchSessionRecord,
    StoppingRule,
)

DEFAULT_OBJECTIVE = (
    "Investigate predictive usefulness and robustness of short-term signals in this dataset. "
    "Formulate and test meaningful hypotheses, investigate relevant uncertainties "
    "emerging from the evidence, "
    "and identify what conclusions can and cannot be supported."
)
DEFAULT_MODEL = "openai/gpt-oss-120b"
APP_ROOT = Path(__file__).resolve().parents[3]
MAX_EXPERIMENTS = 3
# Phase 3F.8 continuation: the first authorized session consumed three attempts.
MAX_INFERENCE_ATTEMPTS = 11
MAX_TASK_TOKENS = 80_000
PREFERRED_COMPLETION_TOKENS = 4000
MODEL_MAX_COMPLETION_TOKENS = 65_536
OBSERVED_TOKENS_PER_MINUTE = 8000


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m quant_agent.research.run",
        description="Run one bounded adaptive research session or replay a saved session offline.",
    )
    parser.add_argument("--mode", choices=("live", "replay", "demo"), required=True)
    parser.add_argument("--dataset", type=Path, default=APP_ROOT / "data" / "demo_panel.csv")
    parser.add_argument("--objective", default=DEFAULT_OBJECTIVE)
    parser.add_argument("--max-experiments", type=int)
    parser.add_argument("--provider", choices=("groq",), default="groq")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--session-id")
    parser.add_argument("--output-dir", type=Path, default=APP_ROOT / ".local_runs" / "research_sessions")
    parser.add_argument("--session-file", type=Path, help="Required for replay: saved session.json")
    parser.add_argument("--verbose", action="store_true", help="Show full demo objects and execution details")
    parser.add_argument("--interactive", action="store_true", help="Pause at major demo stages")
    return parser


def _load_dataset(path: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    dataset_path = path.resolve()
    metadata_path = dataset_path.with_name(f"{dataset_path.stem}.metadata.json")
    if not dataset_path.is_file() or not metadata_path.is_file():
        raise ValueError(f"dataset CSV and metadata sidecar are required: {dataset_path}")
    raw = dataset_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if digest != metadata.get("byte_sha256"):
        raise ValueError("dataset byte digest does not match its metadata sidecar")
    frame = pd.read_csv(dataset_path, parse_dates=[metadata["timestamp_column"]])
    required = {
        metadata["timestamp_column"],
        metadata["target_column"],
        *metadata["feature_columns"],
    }
    if metadata.get("entity_column"):
        required.add(metadata["entity_column"])
    if not required.issubset(frame.columns):
        raise ValueError(
            f"dataset is missing declared columns: {sorted(required - set(frame.columns))}"
        )
    if len(frame) != metadata["rows"]:
        raise ValueError("dataset row count differs from its metadata sidecar")
    frame.attrs["prediction_horizon"] = metadata["prediction_horizon"]
    return frame, metadata, digest


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if re.search(r"api.?key|authorization|secret|credential", str(key), re.I)
            else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._-]+", r"\1[REDACTED]", value)
    return value


def _session_json(session: ResearchSessionRecord) -> dict[str, Any]:
    return _redact(session.model_dump(mode="json"))


def _disable_hosted_tracing() -> None:
    """Keep prompts and provider traces inside the local session artifacts."""
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING"] = "false"


def _write_outputs(
    output_dir: Path,
    session: ResearchSessionRecord,
    *,
    dataset: dict[str, Any],
    dataset_digest: str,
    provider: str,
    model_name: str,
    usage: GroqUsageLedger | None,
    task_budget: GroqTaskBudget | None = None,
    workflow_state: dict[str, Any] | None = None,
    replay: bool = False,
    replay_results: list[dict[str, Any]] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = _session_json(session)
    (output_dir / "session.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    experiments = snapshot.get("experiments", [])
    decisions = snapshot.get("decisions", [])
    hypotheses_by_id = {
        item["hypothesis_id"]: item["statement"] for item in snapshot.get("hypotheses", [])
    }
    attempts = usage.attempts if usage else 0
    tokens = usage.total_tokens if usage and usage.reported_usage else None
    terminal_status = (workflow_state or {}).get("status") or session.lifecycle_status
    terminal_reason = (
        session.stopping_reason
        or (workflow_state or {}).get("stop_reason")
        or (workflow_state or {}).get("error")
        or session.lifecycle_status
    )
    report_path = output_dir / "report.md"
    lines = [
        "# Adaptive Research Session",
        "",
        f"- Session: `{session.research_session_id}`",
        f"- Mode: {'offline replay' if replay else 'offline simulated inference demo' if provider.startswith('prepared simulation') else 'live'}",
        f"- Objective: {session.objective}",
        f"- Dataset: `{dataset['dataset_id']}` ({dataset['rows']} rows; "
        f"synthetic={dataset.get('synthetic', False)})",
        f"- Dataset SHA-256: `{dataset_digest}`",
        f"- Provider/model: {provider} / `{model_name}`",
        f"- Executed experiments: {len(experiments)}",
        f"- Inference attempts: {attempts}",
        f"- Provider-reported total tokens: {tokens if tokens is not None else 'unavailable'}",
        "- Conservatively reserved task tokens: "
        f"{task_budget.reserved_tokens if task_budget else 'not applicable'}",
        f"- Workflow status: {terminal_status}",
        f"- Termination: {terminal_reason}",
        "",
        "## Experiments",
        "",
    ]
    for index, experiment in enumerate(experiments, start=1):
        hypothesis_statements = [
            hypotheses_by_id[hypothesis_id]
            for hypothesis_id in experiment.get("hypothesis_ids", [])
            if hypothesis_id in hypotheses_by_id
        ]
        lines.extend(
            [
                f"### Experiment {index}: {experiment['plan']['name']}",
                "",
                f"- Question: {experiment['plan']['research_question']}",
                f"- Status: {experiment['execution_status']}",
                *([f"- Hypothesis: {statement}" for statement in hypothesis_statements]),
                f"- Trusted operations: {', '.join(experiment['trusted_operation_ids'])}",
                f"- Evidence IDs: {', '.join(experiment['evidence_ids']) or 'none'}",
                *(
                    [f"- Execution failure: {experiment['failure_details']}"]
                    if experiment.get("failure_details")
                    else []
                ),
                "- Metrics: `"
                f"{json.dumps(experiment.get('metrics') or {}, ensure_ascii=False, default=str)}`",
                "",
            ]
        )
    lines.extend(["## Scientific interpretations (LLM2A)", ""])
    for item in session.scientific_interpretations:
        lines.extend([
            f"### Iteration {item.graph_iteration + 1}: `{item.interpretation_id}`",
            "",
            f"Experiment: `{item.experiment_id}`; evidence: {', '.join(item.evidence_ids)}",
            "",
            "Findings:",
            *([f"- {finding.get('claim', '')}" for finding in item.findings] or ["- No findings recorded."]),
            "Hypothesis assessments:",
            *([f"- {assessment.get('hypothesis_id')}: {assessment.get('assessment')} — {assessment.get('rationale')}" for assessment in item.hypothesis_assessments] or ["- None recorded."]),
            "Uncertainties:",
            *([f"- {uncertainty.get('question')}: {uncertainty.get('why_unresolved')}" for uncertainty in item.uncertainties] or ["- None recorded."]),
            "Limitations:",
            *([f"- {limitation}" for limitation in item.limitations] or ["- None recorded."]),
            "",
        ])
    lines.extend(["## Research strategy decisions (LLM2B)", ""])
    for decision in decisions:
        if decision.get("origin") == "interpretation":
            payload = decision.get("interpretation_payload") or {}
            lines.extend(
                [
                    f"### Iteration {decision.get('graph_iteration')}: {decision.get('decision')}",
                    "",
                    decision.get("rationale", ""),
                    "",
                    f"Next question: {decision.get('next_research_question', '')}",
                    f"Cited evidence: {', '.join(decision.get('evidence_ids', []))}",
                    f"Assessment fields retained: {', '.join(sorted(payload.keys()))}",
                    "",
                ]
            )
    if session.final_report:
        lines.extend(
            ["## Final report", "", session.final_report.summary, "", "### Limitations", ""]
        )
        lines.extend([f"- {item}" for item in session.final_report.limitations])
        lines.extend(["", "### Unresolved questions", ""])
        lines.extend([f"- {item}" for item in session.final_report.uncertainty])
        lines.extend(["", f"Stopping reason: {session.final_report.stopping_reason}", ""])
    elif terminal_status == "failed":
        lines.extend(
            [
                "## Failure details",
                "",
                str(
                    (workflow_state or {}).get("error", "The workflow failed before finalization.")
                ),
                "",
                "No scientific conclusion is drawn from this failed session. The terminal "
                "lifecycle status and provider request trace are retained for diagnosis.",
                "",
            ]
        )
    if replay_results is not None:
        lines.extend(
            ["## Replay results", "", json.dumps(replay_results, indent=2, ensure_ascii=False), ""]
        )
    if task_budget is not None:
        lines.extend(
            [
                "## Request budget allocations",
                "",
                "```json",
                json.dumps(task_budget.allocations, indent=2),
                "```",
                "",
            ]
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "session_id": session.research_session_id,
        "mode": "replay" if replay else "live",
        "objective": session.objective,
        "dataset": dataset | {"byte_sha256": dataset_digest},
        "provider": provider,
        "model": model_name,
        "inference_attempts": attempts,
        "provider_reported_tokens": {
            "prompt": usage.input_tokens if usage and usage.reported_usage else None,
            "completion": usage.output_tokens if usage and usage.reported_usage else None,
            "total": tokens,
        },
        "task_budget_reservations": task_budget.allocations if task_budget else None,
        "task_tokens_reserved": task_budget.reserved_tokens if task_budget else None,
        "experiments_executed": len(experiments),
        "workflow_status": terminal_status,
        "termination_reason": terminal_reason,
        "report": str(report_path.resolve()),
        "session_record": str((output_dir / "session.json").resolve()),
        "trace": str((output_dir / "trace.json").resolve()),
        "replay_results": replay_results,
        "workflow_terminal_status": (workflow_state or {}).get("status"),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(_redact(manifest), indent=2), encoding="utf-8"
    )
    trace = {
        "planning_traces": [item.get("planning_trace", {}) for item in experiments],
        "scientific_interpretations": snapshot.get("scientific_interpretations", []),
        "research_strategy_decisions": [item for item in decisions if item.get("origin") == "interpretation"],
        "actions": snapshot.get("actions", []),
        "workflow_state": _redact(workflow_state or {}),
    }
    (output_dir / "trace.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_path


def _render_progress(
    node_update: dict[str, Any], experiment_count: int, *, demo: bool = False, verbose: bool = False
) -> None:
    for node, state in node_update.items():
        if node == "plan":
            print(f"[{'SIMULATED LLM1' if demo else 'SCIENTIFIC PLANNING'}] Experiment proposal {experiment_count + 1} completed.")
            try:
                trace = json.loads(state.get("planning_trace_json", "{}"))
                design = trace.get("research_design", {})
                if design:
                    print(f"[QUESTION] {design.get('question', '')}")
                    if design.get("hypothesis"):
                        print(f"[HYPOTHESIS] {design['hypothesis']}")
                    signals = []
                    if design.get("signal") is not None:
                        signals.append({"name": "primary", "expression": design["signal"]})
                    signals.extend(
                        {"name": name, "expression": expression}
                        for name, expression in design.get("signal_definitions", {}).items()
                    )
                    print(f"[SIGNAL] {json.dumps(signals, ensure_ascii=False)}")
                    print(f"[TEMPLATES] {', '.join(trace.get('selected_templates', []))}")
                if state.get("current_plan_json"):
                    plan = json.loads(state["current_plan_json"])
                    steps = plan.get("steps", [])
                    print(f"[COMPILED] [COMPILED DAG] {len(steps)} trusted operations: " + " -> ".join(step.get("operation", "?") for step in steps))
                    if verbose:
                        print("[RESEARCH DESIGN OBJECT] " + json.dumps(design, indent=2, ensure_ascii=False))
                        print("[EXPERIMENT PLAN OBJECT] " + json.dumps(plan, indent=2, ensure_ascii=False, default=str))
                if trace.get("operational_correction_events"):
                    event = trace["operational_correction_events"][0]
                    print("[OPERATIONAL CORRECTION] Real compiler rejection routed to bounded LLM1B correction.")
                    print(f"  Trigger: {event.get('trigger')}")
                    print(f"  Selected feature: {event.get('selected_feature')}; science preserved: {event.get('scientific_projection_preserved')}")
                    if verbose:
                        print("[ORIGINAL DESIGN] " + json.dumps(trace.get("original_research_design", {}), indent=2, ensure_ascii=False))
                        print("[CORRECTED DESIGN] " + json.dumps(event.get("corrected_design", {}), indent=2, ensure_ascii=False))
                if trace.get("normalization_events"):
                    print(
                        "[REFERENCE NORMALIZATION] "
                        f"{len(trace['normalization_events'])} deterministic representation fix(es) applied."
                    )
                if trace.get("methodology_revision_events"):
                    print("[METHODOLOGY REVISION] A bounded scientific revision was recorded.")
            except (TypeError, ValueError):
                pass
        elif node == "validate":
            print("[VALIDATE] PlanValidator accepted the compiled ExperimentPlan.")
        elif node == "execute":
            print(
                "[EXECUTE] Trusted execution status: "
                f"{state.get('last_execution_status', 'unknown')}."
            )
            summary = state.get("execution_summary", {})
            if summary:
                metrics = json.dumps(
                    summary.get("metrics", {}), ensure_ascii=False, default=str
                )
                print(
                    f"[RESULTS] {metrics}"
                )
                print(f"[EVIDENCE] {', '.join(summary.get('evidence_ids', [])) or 'none'}")
        elif node == "interpret_evidence":
            try:
                record = json.loads(state.get("scientific_interpretation_json", "{}"))
                print("[SIMULATED LLM2A] Scientific interpretation" if demo else "[SCIENTIFIC INTERPRETATION — LLM2A]")
                print(f"Findings: {len(record.get('findings', []))}; hypothesis assessments: {len(record.get('hypothesis_assessments', []))}")
                print(f"Uncertainties: {len(record.get('uncertainties', []))}; limitations: {len(record.get('limitations', []))}")
                for finding in record.get("findings", []):
                    print(f"  Finding: {finding.get('claim', '')}")
                for uncertainty in record.get("uncertainties", []):
                    print(f"  Unresolved: {uncertainty.get('question', '')}")
                print(f"Persisted interpretation: {record.get('interpretation_id', 'unavailable')}")
            except (TypeError, ValueError):
                print("[SCIENTIFIC INTERPRETATION — LLM2A] Structured response was unavailable; see the saved trace.")
        elif node == "select_research_direction":
            try:
                decision = json.loads(state.get("interpretation_json", "{}"))
                print("[SIMULATED LLM2B] Research strategy" if demo else "[RESEARCH STRATEGY — LLM2B]")
                print(f"Decision: {decision.get('decision', 'unavailable')}")
                print(f"Question: {decision.get('next_research_question', '')}")
                print(f"Motivation: {decision.get('rationale', '')[:400]}")
            except (TypeError, ValueError):
                print("[RESEARCH STRATEGY — LLM2B] Structured response was unavailable; see the saved trace.")
        elif node == "interpret":
            try:
                decision = json.loads(state.get("interpretation_json", "{}"))
                print(
                    f"[INTERPRETATION] {decision.get('decision', 'unavailable')}: "
                    f"{decision.get('rationale', '')[:500]}"
                )
                if decision.get("next_research_question"):
                    print(f"[NEXT QUESTION] {decision['next_research_question']}")
            except (TypeError, ValueError):
                print("[INTERPRETATION] Structured response was unavailable; see the saved trace.")
        elif node in {"stop", "finish", "finalize_failure"}:
            print(
                f"[SESSION] {state.get('status', node)}: "
                f"{state.get('stop_reason', state.get('error', ''))}"
            )


def _run_live(args: argparse.Namespace, output_dir: Path) -> int:
    demo_mode = args.mode == "demo"
    if not demo_mode:
        load_dotenv(Path.cwd() / ".env", override=False)
        _disable_hosted_tracing()
    if not demo_mode and (args.provider != "groq" or args.model != DEFAULT_MODEL):
        raise ValueError(f"This pilot is frozen to Groq model {DEFAULT_MODEL}")
    if not demo_mode and not os.environ.get("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is unavailable from the local environment")
    # The provider adapter writes sanitized request/response records before parsing.
    os.environ["QUANT_AGENT_PROVIDER_TRACE_DIR"] = str((output_dir / "provider_traces").resolve())
    frame, dataset_meta, digest = _load_dataset(args.dataset)
    usage = None if demo_mode else GroqUsageLedger()
    task_budget = None if demo_mode else GroqTaskBudget(
        max_attempts=MAX_INFERENCE_ATTEMPTS,
        max_reserved_tokens=MAX_TASK_TOKENS,
        protected_future_tokens=22_000,
        max_completion_tokens=PREFERRED_COMPLETION_TOKENS,
        tokens_per_minute=OBSERVED_TOKENS_PER_MINUTE,
        on_wait=lambda seconds, purpose: print(
            f"[RATE LIMIT] Waiting {math.ceil(seconds)}s before the next {purpose} request."
        ),
    )
    if demo_mode:
        from quant_agent.research.university_demo import UniversityDemoModel
        model = UniversityDemoModel()
    else:
        model = create_chat_model(
            provider="groq",
            model=args.model,
            num_predict=MODEL_MAX_COMPLETION_TOKENS,
            usage_ledger=usage,
            task_budget=task_budget,
        )
    session_id = args.session_id or f"research-{uuid4().hex}"
    now = datetime.now(UTC)
    dataset_reference = DatasetReference(
        dataset_id=dataset_meta["dataset_id"],
        artifact_uri=str(args.dataset.resolve()),
        metadata={
            key: dataset_meta[key]
            for key in (
                "synthetic",
                "prediction_horizon",
                "timestamp_column",
                "entity_column",
                "target_column",
                "byte_sha256",
            )
        },
        schema_description=[
            DatasetColumnDescription(
                name=str(column),
                logical_type=str(frame[column].dtype),
                role=(
                    "timestamp"
                    if column == dataset_meta["timestamp_column"]
                    else "identifier"
                    if column == dataset_meta.get("entity_column")
                    else "target"
                    if column == dataset_meta["target_column"]
                    else "feature"
                    if column in dataset_meta["feature_columns"]
                    else "metadata"
                ),
                nullable=bool(frame[column].isna().any()),
            )
            for column in frame.columns
        ],
        quality_assessment_status="not_assessed",
        quality_findings=[],
        provenance_status="verified",
        provenance_note="Frozen synthetic demonstration CSV; checksum verified against sidecar.",
    )
    session = ResearchSessionRecord(
        research_session_id=session_id,
        objective=args.objective,
        dataset_references=[dataset_reference],
        hypotheses=[],
        assumptions=[],
        uncertainties=[],
        limitations=["The deterministic synthetic panel does not establish real-market behavior."],
        unresolved_questions=[],
        remaining_execution_budget=args.max_experiments,
        stopping_rules=[StoppingRule(kind="max_experiments", threshold=args.max_experiments)],
        stopping_conditions=[
            f"Stop at the model's decision, a safety failure, or the "
            f"{args.max_experiments}-experiment ceiling."
        ],
        created_at=now,
        updated_at=now,
    )
    store = ResearchSessionStore(output_dir / "lifecycle.sqlite", output_dir / "artifacts")
    lifecycle = ResearchLifecycle(store, build_default_executor())
    try:
        existing = lifecycle.get(session_id)
    except ResearchLifecycleError:
        lifecycle.initialize(session)
    else:
        if (
            existing.lifecycle_status != "active"
            or existing.objective != args.objective
            or existing.dataset_references[0].dataset_id != dataset_meta["dataset_id"]
            or existing.experiments
        ):
            raise ValueError("the selected session ID already contains incompatible research state")
    service = ResearchRequestService(
        lifecycle,
        model,
        planning_mode="research_design",
        max_repair_attempts=0,
        **({"max_research_design_context_chars": 16000,
            "max_research_design_prompt_bytes": 40000} if demo_mode else {}),
    )
    context = ExecutionContext(
        dataset=frame,
        dataset_id=dataset_meta["dataset_id"],
        feature_columns=list(dataset_meta["feature_columns"]),
        target_column=dataset_meta["target_column"],
        timestamp_column=dataset_meta["timestamp_column"],
        entity_column=dataset_meta["entity_column"],
        metadata={
            "synthetic": dataset_meta["synthetic"],
            "prediction_horizon": dataset_meta["prediction_horizon"],
            "byte_sha256": digest,
        },
    )
    print("[OFFLINE DEMO] Prepared model decisions are simulated; trusted computations execute normally." if demo_mode else f"Research objective: {args.objective}")
    print(f"Research objective: {args.objective}")
    print(f"Dataset: {dataset_meta['dataset_id']} ({dataset_meta['rows']} rows; synthetic)")
    print(
        f"Target and horizon: {dataset_meta['target_column']} / "
        f"{dataset_meta['prediction_horizon']}"
    )
    print(f"Experiment ceiling: {args.max_experiments}")
    with _sqlite_saver(output_dir / "checkpoints.sqlite") as checkpointer:
        graph = _build_graph(
            service,
            model,
            checkpointer,
            strategist_model=model,
            allow_initial_hypothesis_generation=True,
            use_accepted_interpretation_for_final_report=True,
        )
        request = {
            "session_id": session_id,
            "objective": args.objective,
            "context": "Use the declared synthetic panel and its verified dataset metadata.",
            "hypothesis_ids": [],
            "assumptions": [],
            "max_iterations": args.max_experiments,
        }
        config = {"configurable": {"thread_id": session_id}}
        final_state: dict[str, Any] = {}
        count = 0
        for update in graph.stream(
            request, config, context={"execution_context": context}, stream_mode="updates"
        ):
            if "execute" in update:
                execution = update["execute"]
                experiment_id = execution.get("last_experiment_id")
                if experiment_id:
                    persisted = lifecycle.get(session_id)
                    record = next(
                        (
                            item
                            for item in persisted.experiments
                            if item.experiment_id == experiment_id
                        ),
                        None,
                    )
                    if record is not None:
                        execution["execution_summary"] = {
                            "metrics": record.metrics,
                            "evidence_ids": list(record.evidence_ids),
                        }
            _render_progress(update, count, demo=demo_mode, verbose=args.verbose)
            if demo_mode and args.interactive and any(
                node in update for node in ("plan", "validate", "execute", "interpret_evidence", "select_research_direction")
            ):
                input("[PRESENTATION PAUSE] Press Enter to continue...")
            if "execute" in update and update["execute"].get("last_execution_status") in {
                "succeeded",
                "partial",
            }:
                count += 1
            for node_value in update.values():
                if isinstance(node_value, dict):
                    final_state.update(node_value)
    final_session = lifecycle.get(session_id)
    report_path = _write_outputs(
        output_dir,
        final_session,
        dataset=dataset_meta,
        dataset_digest=digest,
        provider="prepared simulation (offline)" if demo_mode else "groq-free-tier",
        model_name="prepared-structured-responses" if demo_mode else args.model,
        usage=usage,
        task_budget=task_budget,
        workflow_state=final_state,
    )
    if demo_mode:
        from quant_agent.research.university_demo import write_demo_artifacts
        write_demo_artifacts(output_dir, final_session, model.calls, lifecycle)
    print(f"[FINAL REPORT] {report_path.resolve()}")
    print(f"[SESSION ID] {session_id}")
    if demo_mode:
        print(f"[SIMULATED INFERENCE] {len(model.calls)} prepared structured responses; network/API calls=0.")
    else:
        reported_tokens = usage.total_tokens if usage.reported_usage else "unavailable"
        print(
            f"[ACCOUNTING] attempts={usage.attempts}; provider_tokens={reported_tokens}; "
            f"reserved={task_budget.reserved_tokens}"
        )
    if not demo_mode and (usage.attempts > MAX_INFERENCE_ATTEMPTS or task_budget.reserved_tokens > MAX_TASK_TOKENS):
        raise RuntimeError("the session exceeded its configured inference or task-token ceiling")
    return 0 if final_session.lifecycle_status in {"stopped", "completed"} else 1


def _sqlite_saver(path: Path):
    from quant_agent.research.adaptive_research_graph import sqlite_checkpointer

    return sqlite_checkpointer(path)


def _build_graph(service: ResearchRequestService, model: Any, checkpointer: Any, **options: Any):
    from quant_agent.research.adaptive_research_graph import build_adaptive_research_graph

    return build_adaptive_research_graph(service, model, checkpointer=checkpointer, **options)


def _run_replay(args: argparse.Namespace, output_dir: Path) -> int:
    if args.session_file is None:
        raise ValueError("--session-file is required in replay mode")
    session_path = args.session_file.resolve()
    saved = json.loads(session_path.read_text(encoding="utf-8"))
    session = ResearchSessionRecord.model_validate(saved)
    frame, dataset_meta, digest = _load_dataset(args.dataset)
    if session.dataset_references[0].dataset_id != dataset_meta["dataset_id"]:
        raise ValueError("replay dataset identity differs from the recorded session")
    print("[REPLAY MODE]")
    print("Scientific decisions are loaded from a recorded research session.")
    print("Numerical experiments are recomputed using the trusted execution engine.")
    print("No live LLM inference is being performed.")
    context = ExecutionContext(
        dataset=frame,
        dataset_id=dataset_meta["dataset_id"],
        feature_columns=dataset_meta["feature_columns"],
        target_column=dataset_meta["target_column"],
        timestamp_column=dataset_meta["timestamp_column"],
        entity_column=dataset_meta["entity_column"],
        metadata={"synthetic": True},
    )
    executor = build_default_executor()
    results: list[dict[str, Any]] = []
    for experiment in session.experiments:
        if any("scientific_artifact_" in json.dumps(step.inputs) for step in experiment.plan.steps):
            results.append(
                {
                    "experiment_id": experiment.experiment_id,
                    "status": "not_replayed_artifact_payload_unavailable",
                }
            )
            continue
        validate_plan(
            experiment.plan,
            executor._operation_registry,
            dataset=frame,
            feature_columns=dataset_meta["feature_columns"],
            timestamp_column=dataset_meta["timestamp_column"],
            target_column=dataset_meta["target_column"],
        )
        run = executor.execute_plan(experiment.plan, context)
        results.append(
            {
                "experiment_id": experiment.experiment_id,
                "status": run.status,
                "outputs": _json_safe(run.outputs),
            }
        )
    report_path = _write_outputs(
        output_dir,
        session,
        dataset=dataset_meta,
        dataset_digest=digest,
        provider="offline replay",
        model_name=DEFAULT_MODEL,
        usage=None,
        replay=True,
        replay_results=results,
    )
    print(f"[REPLAY REPORT] {report_path.resolve()}")
    return 0


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return json.loads(value.to_json(orient="records", date_format="iso"))
    if isinstance(value, pd.Series):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_experiments is None:
        args.max_experiments = 5 if args.mode == "demo" else 2
    experiment_limit = 5 if args.mode == "demo" else MAX_EXPERIMENTS
    if not 1 <= args.max_experiments <= experiment_limit:
        parser.error(f"--max-experiments must be between 1 and {experiment_limit} for {args.mode} mode")
    if args.mode == "demo" and args.objective == DEFAULT_OBJECTIVE:
        from quant_agent.research.university_demo import OBJECTIVE
        args.objective = OBJECTIVE
    if len(args.objective.strip()) < 10:
        parser.error("--objective must contain at least 10 non-whitespace characters")
    output_dir = args.output_dir.resolve()
    try:
        if args.mode == "demo":
            if output_dir.exists() and any(output_dir.iterdir()):
                raise ValueError(f"demo output directory already exists and is non-empty: {output_dir}")
            return _run_live(args, output_dir)
        if args.mode == "live":
            return _run_live(args, output_dir)
        return _run_replay(args, output_dir)
    except Exception as exc:
        print(f"[STOPPED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
