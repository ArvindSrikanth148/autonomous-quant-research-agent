"""Run a bounded Ollama-backed adaptive research demonstration on synthetic data."""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from quant_agent.research.adaptive_research_graph import (
    build_adaptive_research_graph,
    sqlite_checkpointer,
)
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.model_provider import create_chat_model
from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.research.research_tracing import build_research_trace_config
from quant_agent.schemas.research_records import (
    DatasetReference,
    HypothesisRecord,
    ResearchSessionRecord,
)

OBJECTIVE = (
    "Investigate whether short-term reversal predicts future equity returns. Evaluate predictive "
    "strength, attempt falsification, assess robustness, and determine what the available evidence supports."
)


def _synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261102)
    dates = pd.bdate_range("2020-01-01", periods=90)
    entities = [f"SYNTH{index:02d}" for index in range(24)]
    prior = rng.normal(0.0, 0.02, size=(len(dates), len(entities)))
    signal = -prior
    future = 0.65 * signal + rng.normal(0.0, 0.018, size=prior.shape)
    return pd.DataFrame(
        [
            {
                "timestamp": date,
                "entity": entity,
                "reversal_signal": signal[date_index, entity_index],
                "prior_return": prior[date_index, entity_index],
                "future_return": future[date_index, entity_index],
                "sector": "A" if entity_index < len(entities) // 2 else "B",
            }
            for date_index, date in enumerate(dates)
            for entity_index, entity in enumerate(entities)
        ]
    )


def run_demo(
    run_dir: Path, *, model_name: str | None = None, provider: str | None = None
) -> dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_id = "synthetic-reversal-20261102"
    execution_context = ExecutionContext(
        dataset=_synthetic_panel(),
        dataset_id=dataset_id,
        feature_columns=["reversal_signal", "prior_return"],
        target_column="future_return",
        timestamp_column="timestamp",
        entity_column="entity",
        metadata={"synthetic": True, "seed": 20261102},
    )
    session_id = f"demo-{uuid4().hex}"
    selected_provider = (provider or os.environ.get("LLM_PROVIDER", "ollama")).lower()
    model = create_chat_model(provider=selected_provider, model=model_name)
    selected_model = model_name or os.environ.get(
        "GEMINI_MODEL" if selected_provider == "gemini" else "OLLAMA_MODEL",
        "gemini-3.6-flash" if selected_provider == "gemini" else "qwen3:8b",
    )
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(run_dir / "research.sqlite", run_dir / "artifacts"),
        build_default_executor(),
    )
    now = datetime.now(UTC)
    hypothesis = HypothesisRecord(
        hypothesis_id=f"reversal-{uuid4().hex}",
        statement=(
            "In the synthetic equity-like panel, securities with lower prior returns have higher "
            "next-period returns."
        ),
        status="testing",
        economic_mechanism="Temporary order-flow pressure may partially reverse in the next period.",
        prediction="The reversal signal has positive cross-sectional association with future returns.",
        falsification_criteria=["No positive association under a suitable inferential test."],
        horizon="one generated business-day observation",
        universe="24 deterministic synthetic entities",
    )
    lifecycle.initialize(
        ResearchSessionRecord(
            research_session_id=session_id,
            objective=OBJECTIVE,
            dataset_references=[
                DatasetReference(
                    dataset_id=dataset_id,
                    metadata={"synthetic": True, "seed": 20261102},
                    quality_assessment_status="assessed",
                    quality_findings=["Deterministic synthetic reversal relation; not real-market data."],
                    provenance_status="verified",
                    provenance_note="Generated locally using NumPy seed 20261102.",
                )
            ],
            hypotheses=[hypothesis],
            assumptions=["All observations are synthetic."],
            uncertainties=[],
            limitations=["No historical point-in-time universe or execution-cost data are present."],
            unresolved_questions=[],
            remaining_execution_budget=5,
            stopping_conditions=["Stop at evidence-based model decision or five-iteration bound."],
            created_at=now,
            updated_at=now,
        )
    )
    service = ResearchRequestService(
        lifecycle,
        model,
        max_tool_calls=3,
        max_repair_attempts=4,
        planning_mode="research_design",
    )
    graph = build_adaptive_research_graph(service, model)
    request = {
        "session_id": session_id,
        "objective": OBJECTIVE,
        "context": (
            "Use this deterministic synthetic panel only. reversal_signal is the negative of prior "
            "generated period return, and future_return uses a positive coefficient on that signal "
            "plus seeded noise. Select falsification and robustness analyses dynamically from the "
            "trusted registry. Do not claim real-market profitability."
        ),
        "hypothesis_ids": [hypothesis.hypothesis_id],
        "assumptions": hypothesis.assumptions,
        "max_iterations": 5,
    }
    thread_id = f"adaptive-demo-{uuid4().hex}"
    with sqlite_checkpointer(run_dir / "graph_checkpoints.sqlite") as checkpointer:
        graph = build_adaptive_research_graph(service, model, checkpointer=checkpointer)
        result = graph.invoke(
            request,
            {
                **build_research_trace_config(
                    session_id=session_id,
                    objective=OBJECTIVE,
                    dataset_id=dataset_id,
                    hypothesis_ids=[hypothesis.hypothesis_id],
                    remaining_budget=5,
                ),
                "configurable": {"thread_id": thread_id},
            },
            context={"execution_context": execution_context},
        )
    session = lifecycle.validate_session(session_id)
    report = {
        "provider": selected_provider,
        "model": selected_model,
        "graph_status": result.get("status"),
        "error": result.get("error"),
        "stopping_reason": session.stopping_reason,
        "experiments": [
            {
                "experiment_id": item.experiment_id,
                "objective": item.objective,
                "operation_ids": item.trusted_operation_ids,
                "status": item.execution_status,
                "metrics": item.metrics,
                "evidence_ids": item.evidence_ids,
            }
            for item in session.experiments
        ],
        "evidence": [item.model_dump(mode="json") for item in session.evidence],
        "decisions": [
            item.model_dump(mode="json")
            for item in session.decisions
            if item.origin == "interpretation"
        ],
        "final_report": session.final_report.model_dump(mode="json")
        if session.final_report
        else None,
    }
    trace_path = run_dir / "adaptive_research_report.json"
    trace_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Report: {trace_path.resolve()}")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if result.get("status") not in {"completed", "stopped"} or session.final_report is None:
        raise RuntimeError(f"adaptive demonstration did not complete: {result.get('error')}")
    operation_sets = {tuple(sorted(item.trusted_operation_ids)) for item in session.experiments}
    if len(session.experiments) < 2 or len(operation_sets) < 2:
        raise RuntimeError(
            "adaptive demonstration requires at least two experiments with distinct "
            "trusted operation combinations"
        )
    return report


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(".local_runs") / "adaptive-demo")
    parser.add_argument("--provider", choices=("ollama", "gemini"), default=os.environ.get("LLM_PROVIDER", "ollama"))
    parser.add_argument("--model", default=None, help="Explicit model identifier; no automatic model substitution")
    args = parser.parse_args()
    run_demo(args.run_dir, model_name=args.model, provider=args.provider)


if __name__ == "__main__":
    main()
