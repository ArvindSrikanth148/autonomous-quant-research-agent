# Development and Testing

## Phase 3F.8 decomposition verification

LLM2A and LLM2B are exercised through the actual adaptive graph in the mocked HTTPX CLI integration; this verifies stage ordering, provider schema names, independent interpretation persistence and follow-up routing without contacting Groq. After adding a regression for the model-facing signal/panel binding syntax, the targeted run passed **87 tests, 1 skipped**. The skip is the lifecycle artifact symlink test, unavailable because this Windows environment lacks symlink privilege. A separate focused run for ResearchDesign compiler, request service, plan intent, state records and bindings passed **54 tests**. `compileall`, focused Ruff E9 and `git diff --check` passed. These deterministic checks do not establish live model reliability.

The CLI accepts `--mode live|replay`, `--dataset`, `--objective`, `--max-experiments` (1–3), `--provider groq`, `--model`, `--session-id`, `--output-dir` and `--session-file`. Phase 3F.8 uses the three-stage LLM1 / LLM2A / LLM2B boundary, the Groq free tier, `openai/gpt-oss-120b`, temperature 0 and medium reasoning. The live CLI disables provider retries. `GROQ_API_KEY` is loaded from the ignored local `.env`; presence was checked without displaying the value. See the Phase 3F.8 command and the actual live status in [Evaluation and Findings](EVALUATION_AND_FINDINGS.md).

## Phase 3F.7 focused verification

The final focused regression command covering provider budget, ResearchDesign composition, request service, adaptive graph, lifecycle and actual HTTPX CLI integration passed **102 tests, 1 skipped**. The skip is a Windows symlink privilege limitation. Phase 3F.7 adds date-interval compatibility checks, same/overlapping/disjoint paired-resource controls, bounded methodology-revision tracing, and no-LLM2 routing for failure without numerical results.

`--max-experiments` counts execution attempts, not successful outcomes; rejected plans do not count. The supported live cap is three attempts. The Phase 3F.7 live command made three provider requests and executed one experiment; the LLM2 repair response failed Groq schema validation. The saved traces and limits are documented in Evaluation and Findings.

## Phase 3F.6 live CLI boundary

The frozen demonstration input is `data/demo_panel.csv` with verified metadata in `data/demo_panel.metadata.json`; it is synthetic, not market data. Live requests require `GROQ_API_KEY` in an ignored local `.env`; the live CLI uses the Groq free-tier endpoint and `openai/gpt-oss-120b`, temperature 0, medium reasoning effort and HTTPX without retries. Request-aware allocation targets up to 4,000 planner tokens, with a 2,800-token minimum, 3,600 for interpretation and dynamically lowers output allowance to fit serialized input/schema under the observed 8,000 TPM limit while retaining a future-interpretation reserve. Never print credentials or copy them into traces.

To inspect the supported arguments and launch a live session, use the PowerShell command in the README. `--max-experiments` accepts 1–3 and counts actual execution attempts, including failed attempts; rejected plans do not consume this execution budget. The live command performs inference; replay does not. Reports, manifests, session records and provider traces are written under `.local_runs`.

Latest targeted verification (2026-12-07): **152 passed, 1 skipped** across provider/budget, ResearchDesign, request-service, adaptive graph, execution and CLI integration tests. The skipped lifecycle symlink test requires a Windows privilege not available in the test environment. Mocked provider responses are regression controls only and are never a live fallback. The latest live evaluation did not complete a successful experiment; see [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

## Setup

Use Python 3.11 and the project virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The default deterministic suite needs no provider key, Ollama server or external research data. Optional configuration belongs in an ignored local `.env` file or the calling environment; never store credentials in source or evaluation traces. `.env.example` lists names and descriptions only. Project 1 uses the vendored `vendor/project1_engine` by default; `QUANT_PROJECT1_ROOT` can point to another checkout.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit -q
.\.venv\Scripts\python.exe -m pytest tests\integration -q
.\.venv\Scripts\python.exe -m pytest tests\e2e -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
```

The suite is organized by layer: unit tests cover schemas, transforms, statistical operations and execution rules; integration tests cover service, lifecycle, graph and Project 1 composition; end-to-end tests cover trusted multi-step workflows. `tests/evaluation/test_phase3f4b_interface_simplification.py` and `tests/evaluation/test_phase3f5_evidence_driven_reasoning.py` are deterministic evaluation regressions. Evaluation helpers and frozen traces under `tests/.pytest-phase3*`/`tests/.pytest-phase3f*` are deliberate research artifacts, not ordinary pytest caches.

Run both retained evaluation preflights without any provider access:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\evaluation\test_phase3f4b_interface_simplification.py tests\evaluation\test_phase3f5_evidence_driven_reasoning.py -q
```

## Application and optional providers

Run the deterministic workflow test with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\e2e\test_research_pipeline.py -q
```

The adaptive demo can use an already installed Ollama model or the configured Gemini provider; it does not download models and does not automatically fall back between providers. Live smoke tests are opt-in with `RUN_OLLAMA_SMOKE=1`. Groq planning harnesses can submit requests; inspect each harness and its frozen protocol before running. No provider call is needed for the tests above. The Phase 3F.6 CLI is opt-in and its live path is currently blocked: Groq rejected the strict ResearchDesign schema's ambiguous signal-operator `anyOf` before model generation. One attempted request reported zero tokens; do not retry without a separate evaluation authorization. The CLI disables hosted tracing and provider retries. See [Evaluation and findings](EVALUATION_AND_FINDINGS.md).

## Phase 3F.6 CLI commands

The frozen synthetic panel is `data/demo_panel.csv`; the matching metadata/digest is `data/demo_panel.metadata.json`. Put `GROQ_API_KEY` in ignored `.env` or the environment. Never print it or commit it. Live pilot settings are fixed to Groq free tier and `openai/gpt-oss-120b`, medium reasoning, temperature 0, non-streaming HTTPX, no retries, and a two-experiment ceiling. The current provider schema defect must be corrected and any new inference separately authorized before the live command is run again.

```powershell
.\.venv\Scripts\python.exe -m quant_agent.research.run --help
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode live --provider groq --model openai/gpt-oss-120b --max-experiments 2 --output-dir .local_runs/phase3f6-demo
.\.venv\Scripts\python.exe -m quant_agent.research.run --mode replay --dataset data/demo_panel.csv --session-file .local_runs/phase3f6-demo/session.json --output-dir .local_runs/phase3f6-replay
Get-Content .local_runs/phase3f6-demo/report.md
```

Replay uses recorded plans and trusted operations without a model request. Current zero-experiment failure output can be replayed as a failed record, but it is not a live-research demonstration. Reports and manifests are written under the selected ignored `.local_runs` directory.

## Evaluation hygiene

- Keep prompts, schemas, rubrics, raw responses, token records and provenance together for a live evaluation.
- Separate accepted model generations from scripted/reference fixtures, offline counterfactuals and transport/provider errors.
- Verify generated numbers independently; never infer missing statistics.
- Keep evaluation-only schemas/adapters out of production imports.
- Use `tests/.pytest-<purpose>` only for intentional saved traces. Pytest temporary bases should be created under the system temp directory (pytest's default) or a clearly disposable path.
- Update [Scientific capabilities](SCIENTIFIC_CAPABILITIES.md) when a trusted method becomes available and [Evaluation and findings](EVALUATION_AND_FINDINGS.md) only with evidence-backed outcomes.

## Phase 3F.8 continuation verification

The continuation regression command covered provider/schema handling, LLM2A/LLM2B contracts, nested metric paths, adaptive graph, lifecycle, actual saved Phase 3F.8 response normalization, ResearchDesign compilation, and the mocked HTTPX CLI workflow:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_phase3f8_interpretation_strategy_contracts.py tests/unit/test_model_provider.py tests/unit/test_research_intelligence.py tests/unit/test_research_knowledge.py tests/integration/test_adaptive_research_graph.py tests/integration/test_research_lifecycle.py tests/integration/test_phase3f6_live_cli_httpx_integration.py tests/integration/test_research_request_service.py tests/integration/test_research_design_compiler.py tests/unit/test_research_plan_intent.py tests/unit/test_research_state_records.py tests/unit/test_research_design_bindings.py -q --tb=short
```

Result: **149 passed, 1 skipped**; the skipped symlink test requires a Windows privilege unavailable in this environment. `compileall`, focused Ruff E9 and `git diff --check` passed. The suite includes a regression for operational correction after methodology revision, using the revised design as its preservation baseline. The two live sessions are recorded under `.local_runs/phase3f8-correction-live-01/` and `-02/`; they do not demonstrate a complete adaptive loop. The tested command and actual outcome are in [Evaluation and findings](EVALUATION_AND_FINDINGS.md). Do not rerun the same session IDs or overwrite their artifacts.
