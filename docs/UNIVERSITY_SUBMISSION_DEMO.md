# University Submission Demo

## What the application demonstrates

This is an offline, bounded walkthrough of the adaptive research implementation. Prepared responses simulate LLM1 planning, LLM1B operational correction, LLM2A evidence interpretation and LLM2B research strategy. ResearchDesign parsing, correction eligibility, compilation, preflight validation, trusted numerical operations, evidence persistence, decision validation and LangGraph routing execute through the application. The result demonstrates software integration; it does not establish live model reliability or autonomous scientific reasoning.

The bundled panel is synthetic: 3,600 rows, 150 dates, 24 entities from 2023-01-01 to 2023-05-30. Its declared target is `future` (one-day horizon). Features include `momentum_5d`, `return_3d`, `reversal_3d` and `realized_volatility`; `volatility_state` has low, mid and high labels. The prepared workflow runs four experiments, accepts four evidence interpretations and four strategy decisions, and stops with one of five execution slots remaining. Five of the six default templates are used; temporal partitioning is explored in the architecture catalog but is not part of this scenario.

## Local setup and launch

Python 3.11 is the tested target. From a fresh clone of the `demo/university-submission` branch:

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[demo]"
python -m streamlit run streamlit_app.py
```

Linux / macOS shell:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[demo]'
python -m streamlit run streamlit_app.py
```

The Streamlit page is offline-only and requires no API secrets. Press **Start Research Demonstration** on **Research Overview** to launch a fresh actual LangGraph session. The frontend creates a unique ID and private temporary directory, runs the bounded demo CLI using the active Python interpreter, then runs the independent numerical verifier. Use **Refresh progress** during execution to check the latest workflow output; navigation does not interrupt the session-owned background run. A failed run clears the active result; an older successful result is never shown as if it belonged to a failed execution. Each browser session owns its own temporary session folder and lifecycle databases. Completed runtime values are read from the run manifest.

The portable CLI remains available independently:

```powershell
python -m quant_agent.research.run --mode demo --session-id university-demo-cli-01 --output-dir .local_runs/university-demo-cli-01
python scripts/verify_university_demo.py .local_runs/university-demo-cli-01
python -m quant_agent.research.run --help
```

```bash
python -m quant_agent.research.run --mode demo --session-id university-demo-cli-01 --output-dir .local_runs/university-demo-cli-01
python scripts/verify_university_demo.py .local_runs/university-demo-cli-01
```

Defaults resolve the bundled dataset and standard output directory from the installed application root, not the shell's current directory. Explicit relative paths are interpreted from the current directory. The adapter prefers the vendored Project 1 engine and current Python interpreter; no separate Project 1 checkout is required for this workflow.

## Inspect a run

The application has five pages:

1. **Research Overview** starts a new workflow with **Start Research Demonstration** and reports actual session status, experiment/evidence/decision counts, persisted runtime and remaining budget.
2. **Research Journey** follows each question, its current hypothesis, methods, persisted results, interpretation and strategy decision.
3. **Agent Architecture** explains the workflow and derives the six-template and operation-registry inventories from the instantiated trusted registries.
4. **Scientific Results** presents actual session metrics and plots, independent verification checks and report downloads.
5. **Technical Inspector** displays saved model-boundary messages and prepared responses, canonical ResearchDesign, SignalExpression, ExperimentPlan, dependencies, correction/validation details, operations, artifacts, interpretations, history and logs.

The standalone report and full session artifacts are generated in the temporary run folder. The frontend verifies artifact paths remain inside that session's artifact directory and checks their content digest before loading Parquet. Downloads use an explicit allowlist; databases, credentials, checkpoints and unrelated local files are excluded.

## Results and limits

The last independently verified local run completed in 16.982 seconds. Across three fresh local sessions, numerical results matched. Representative outputs from those actual runs were:

| Result | Value |
|---|---:|
| Mean daily Pearson IC / Rank IC | 0.1134357333 / 0.1084437781 |
| Eligible dates / evaluated rows | 145 / 3,480 |
| IC standard error / t statistic | 0.0169936692 / 6.6751760401 |
| Within-date permutations / seed / two-sided p | 500 / 42 / 0.0019960080 |
| Low / mid / high regime mean Pearson IC | 0.0020534356 / 0.0878256370 / 0.2466282387 |
| Paired common dates | 145 |
| Momentum minus reversal mean IC | 0.2107859310 |
| Paired HAC SE / p value | 0.0271201606 / 7.7075739223e-15 |
| Paired 95% normal interval | [0.1576313929, 0.2639404691] |

The app does not use these reference values as data: it reads each new run's persisted numerical outputs and independently verifies them against the bundled CSV. The verifier makes **20 numerical comparisons** for each fresh run. The permutation operation does not persist individual draws, so the application shows its observed statistic and null summary, not a fabricated distribution. Regime analysis is descriptive and does not test differences between groups. The paired comparison is momentum minus reversal, using common dates and the operation's Bartlett Newey-West HAC uncertainty with a large-sample normal approximation. Synthetic data cannot establish real-market predictiveness, profitability, causality or generalization.

The first experiment exercises a real compiler rejection (`Signal definitions are missing for ['@signal']`) and the bounded operational correction pathway. The demo-specific correction fixes only the representation; existing scientific preservation validation still runs before execution.

## Streamlit Community Cloud preparation

Repository: `ArvindSrikanth148/autonomous-quant-research-agent`
Branch: `demo/university-submission`
Entrypoint: `streamlit_app.py`
Python target: 3.11
Dependencies: root `requirements.txt` (`-e .[demo]`) and the project metadata in `pyproject.toml`.

Create a new Community Cloud app from those repository coordinates, choose Python 3.11 in Advanced settings, and deploy. No secrets or API credentials are needed. The branch uses the prepared offline model boundary; it does not expose live provider controls. Community Cloud runs on Linux and has ephemeral local storage. The application creates per-run temporary state and does not promise that sessions persist across app restarts. No public URL is claimed until deployment is performed and tested.

Official platform guidance: [dependency files and Python versions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization), and [deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Reproducibility checks

```powershell
python scripts/verify_university_demo.py <session-output-directory>
python -m pytest tests/unit/test_streamlit_app.py tests/unit/test_university_demo.py tests/unit/test_research_design_bindings.py -q
python -m compileall -q src streamlit_app.py scripts
python -m ruff check --select E9,F streamlit_app.py src/quant_agent/research/demo_frontend.py src/quant_agent/research/run.py
```

For the prior verified local execution artifacts, see the ignored `.local_runs/university-submission-demo-20261208-04/` directory when available. A fresh clone does not require that history to launch the app.

## Branch and research-development boundary

The `demo/university-submission` branch is prepared for a repeatable presentation. The `master` branch retains the actual live-provider research-development work. Both share the trusted scientific computation architecture; the demo branch replaces only model responses in its public frontend. A successful offline demonstration is not a successful live adaptive research session. No credentials are bundled, and no telemetry is enabled by the app configuration.

## Frontend verification update

The isolated frontend was exercised with Streamlit `AppTest`, including navigation across all five pages and a fresh click-through workflow. The test run completed four experiments, recorded 13 prepared model-boundary responses, one operational correction, four evidence records, four accepted interpretations, four strategy decisions, and an accepted stop with one budget slot remaining. The independent verifier passed all 20 numeric checks. The final focused suite completed with **10 passed**.

The final accepted frontend-triggered offline run completed in **17.782 seconds** on 2026-12-09. Session: `university-web-20261209-132521-e08cbb18b3` (research: 14.578 seconds; independent verification: 3.204 seconds). Its HTML and Markdown reports and full artifacts are in that run's private temporary session folder. It produced the same synthetic results as the three prior verified sessions; the application reads the values from each run's persisted records. The 20-check independent verification passed. No inference request was made. A separate CLI execution from the repository root completed all four experiments; the independent verifier passed all checks for session `portability-check-20261209`.

The clean Python 3.11 environment installed the root `requirements.txt` successfully, `pip check` found no broken requirements, and Streamlit 1.68.0 plus the research package and vendored adapter imported successfully. Python compilation and focused Ruff `E9,F` checks passed. A full Ruff style pass is not clean: the existing app/helper sources contain line-length and formatting findings; these do not affect compilation or the tests. The initial install attempt was blocked by sandbox network permissions; the approved retry completed normally.

The app health endpoint returned HTTP 200 locally. Interactive browser inspection could not run because the available computer-use runtime rejected the installed Node.js 22.20.0 (it requires 22.22.0 or newer). WSL enumeration was denied by the host, so Linux execution and Community Cloud deployment remain unverified. No deployment URL is claimed.

### Public branch file inventory

The reviewed submission set consists of `streamlit_app.py`, `src/quant_agent/**` (including the offline demo provider and runner), the vendored `vendor/project1_engine/**`, `data/demo_panel.csv` and its metadata sidecar, `scripts/verify_university_demo.py`, root `pyproject.toml` and `requirements.txt`, `.streamlit/config.toml`, the README, the six selectively allowed documentation files, and the three selectively allowed unit tests. The bundled `.gitignore` rules retain the broad documentation and test exclusions while opening only those reviewed files; the synthetic demo panel is the only file opened under `data/`.

The inventory excludes `.env`, virtual environments, `.local_runs`, SQLite/checkpoint files, generated reports, caches, model weights, private provider traces, and the checkpoint archive. `.env` is absent and ignored, and is not tracked by Git. The isolated `.venv-frontend-check` was created only for verification and is ignored. No files were staged, committed, or pushed. Review `git status` before publication because the demo worktree contains pre-existing changes from earlier authorized demo preparation.

## Final frontend corrections and verification (2026-12-09)

The completed-run page loader previously discarded timing values persisted in `manifest.json`, and the UI formatted missing values as zero. It now reads and validates the three manifest durations; absent or malformed values display **Unavailable**. The worker result and persisted stopped-session plus passed-verifier state must agree before the job is marked successful. A terminal-state guard prevents later Streamlit reruns from changing `SUCCEEDED` or `FAILED` back to `RUNNING`. The execution lock remains released by the worker's `finally` block, and the completed result remains available for inspection or explicit clearing.

The final AppTest also checks the first correction's model-boundary schema label (`LLM1B`), shows the hypothesis selected by each experiment's ResearchDesign separately from earlier hypotheses, and displays concise investigation motivations derived from that session's stored estimates and uncertainty. The Agent Architecture page now uses a compact explanatory Graphviz diagram with the LLM1B correction route and continue/stop feedback loop. Progress remains manually refreshed; the instruction is visible while a job runs.

Final focused verification: **10 passed** across `test_streamlit_app.py`, `test_university_demo.py` and `test_research_design_bindings.py`; compilation, Ruff `E9,F`, `pip check` and `git diff --check` passed. The AppTest started a fresh background demonstration and exercised navigation during execution and after completion. Session `university-web-20261209-132521-e08cbb18b3` completed four successful experiments, recorded 13 prepared boundary responses, one LLM1B correction, four evidence records, four accepted interpretations, four interpretation-origin strategy decisions and five total decisions. The final strategy stopped with one execution slot remaining. Independent verification passed all 20 checks; live inference requests: zero. Persisted frontend durations were 14.578 seconds for research execution, 3.204 seconds for independent verification and 17.782 seconds end to end. These are local run measurements, not benchmark constants.
