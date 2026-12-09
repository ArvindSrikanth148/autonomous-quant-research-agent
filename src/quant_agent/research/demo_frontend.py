"""Safe presentation helpers for the fixed university demonstration."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from typing import Any
from uuid import uuid4

APP_ROOT = Path(__file__).resolve().parents[3]
DATASET = APP_ROOT / "data" / "demo_panel.csv"
VERIFIER = APP_ROOT / "scripts" / "verify_university_demo.py"
RUN_TIMEOUT_SECONDS = 360
VERIFY_TIMEOUT_SECONDS = 90
_DEMO_RUN_LOCK = threading.Lock()
_DEMO_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="university-demo")


class DemoRunError(RuntimeError):
    """Raised when the bounded offline CLI demo cannot finish successfully."""


def load_json(path: Path, *, expected: type | tuple[type, ...] = dict) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, expected):
        raise ValueError(f"Unexpected artifact structure in {path.name}")
    return value


def validate_run(directory: Path) -> dict[str, Any]:
    """Load actual outputs and fail closed on incomplete/mismatched sessions."""
    required = (
        "session.json",
        "trace.json",
        "runtime_objects.json",
        "demo_model_boundary.json",
        "independent_verification.json",
        "report.md",
        "report.html",
        "manifest.json",
    )
    absent = [name for name in required if not (directory / name).is_file()]
    if absent:
        raise ValueError(f"This run is incomplete; missing: {', '.join(absent)}")
    session = load_json(directory / "session.json")
    trace = load_json(directory / "trace.json")
    runtime = load_json(directory / "runtime_objects.json")
    calls = load_json(directory / "demo_model_boundary.json", expected=list)
    verification = load_json(directory / "independent_verification.json")
    manifest = load_json(directory / "manifest.json")
    console_path = directory / "frontend_console.log"
    if session.get("research_session_id") != directory.name:
        raise ValueError("Session identifier does not match its isolated output directory")
    if runtime.get("session", {}).get("research_session_id") != directory.name:
        raise ValueError("Runtime export belongs to a different session")
    if verification.get("session_id") != directory.name:
        raise ValueError("Verification results belong to a different session")
    if not isinstance(trace.get("workflow_state"), dict):
        raise ValueError("Workflow trace is missing its recorded graph state")
    return {
        "directory": directory,
        "manifest": manifest,
        "session": session,
        "trace": trace,
        "runtime": runtime,
        "calls": calls,
        "verification": verification,
        "console_output": console_path.read_text(encoding="utf-8").splitlines()
        if console_path.is_file()
        else [],
    }


def _verified_timing(manifest: dict[str, Any], key: str) -> float | None:
    """Return a persisted nonnegative duration, or None when it is unavailable."""
    import math

    timing = manifest.get("frontend_timing_seconds")
    value = timing.get(key) if isinstance(timing, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def load_artifact_frame(run: dict[str, Any], artifact: dict[str, Any]):
    """Read one persisted Parquet output after root, identity and digest checks."""
    import pandas as pd

    if artifact.get("retained") is not True or not artifact.get("uri"):
        raise ValueError("This scientific artifact is not marked as retained")
    root = (Path(run["directory"]) / "artifacts").resolve()
    candidate = (root / str(artifact["uri"])).resolve()
    if (
        root not in candidate.parents
        or candidate.suffix.lower() != ".parquet"
        or not candidate.is_file()
    ):
        raise ValueError(
            "Artifact reference is missing or resolves outside its session artifact directory"
        )
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if artifact.get("content_digest") and digest != artifact["content_digest"]:
        raise ValueError("Artifact content digest does not match the persisted descriptor")
    return pd.read_parquet(candidate)


def _safe_child_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        environment.pop(key, None)
    environment.update(
        {
            "PYTHONPATH": str(APP_ROOT / "src"),
            "LANGCHAIN_TRACING_V2": "false",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING": "false",
            "LANGCHAIN_ENDPOINT": "",
            "LANGCHAIN_API_KEY": "",
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
    )
    environment.pop("PROJECT1_ROOT", None)
    environment.pop("QUANT_PROJECT1_ROOT", None)
    return environment


def run_fresh_demo(progress_callback=None) -> dict[str, Any]:
    """Serialize fixed offline runs and release the slot on every terminal path."""
    if not _DEMO_RUN_LOCK.acquire(timeout=RUN_TIMEOUT_SECONDS):
        raise DemoRunError("Timed out while waiting for an execution slot.")
    try:
        if progress_callback:
            progress_callback("[FRONTEND] Research execution started")
        return _run_fresh_demo(progress_callback)
    finally:
        _DEMO_RUN_LOCK.release()


def start_demo_job(*, runner=None) -> dict[str, Any]:
    """Start one independent offline run without tying it to a Streamlit render."""
    events: queue.Queue[str] = queue.Queue()
    future: Future = _DEMO_JOB_EXECUTOR.submit(
        runner or run_fresh_demo, progress_callback=events.put
    )
    return {
        "future": future,
        "events": events,
        "logs": [],
        "status": "QUEUED",
        "started_at": time.monotonic(),
        "finished_at": None,
        "run": None,
        "error": None,
        "experiment_number": 0,
        "question": None,
        "stage": "Waiting for an execution slot",
    }


def refresh_demo_job(job: dict[str, Any]) -> dict[str, Any]:
    """Synchronize queued process output and real Future state for the UI."""
    events: queue.Queue[str] = job["events"]
    while True:
        try:
            line = events.get_nowait()
        except queue.Empty:
            break
        job["logs"].append(line)
        if len(job["logs"]) > 2000:
            del job["logs"][:-2000]
        if line.startswith("[QUESTION]"):
            job["question"] = line.partition("]")[2].strip()
        elif "Experiment proposal " in line and "completed" in line:
            match = re.search(r"Experiment proposal (\d+) completed", line)
            if match:
                job["experiment_number"] = int(match.group(1))
            job["stage"] = "Scientific planning complete"
        elif line.startswith("[COMPILED]"):
            job["stage"] = "Compilation complete"
        elif line.startswith("[VALIDATE]"):
            job["stage"] = "Validation complete"
        elif line.startswith("[EXECUTE]"):
            job["stage"] = "Numerical execution complete"
        elif line.startswith("[EVIDENCE]"):
            job["stage"] = "Evidence persisted"
        elif line.startswith("[SIMULATED LLM2A]"):
            job["stage"] = "Evidence interpretation accepted"
        elif line.startswith("[SIMULATED LLM2B]"):
            job["stage"] = "Research strategy accepted"
        elif line.startswith("[SESSION]"):
            job["stage"] = "Research session stopped"
        elif line == "[FRONTEND] Independent verification started":
            job["status"] = "VERIFYING"
            job["stage"] = "Independent numerical verification"
        elif line == "[FRONTEND] Research execution started":
            job["status"] = "RUNNING"
            job["stage"] = "Starting the research workflow"

    future: Future = job["future"]
    if future.done() and job["status"] not in {"SUCCEEDED", "FAILED"}:
        job["finished_at"] = time.monotonic()
        try:
            job["run"] = future.result()
            run = job["run"]
            verification = run.get("verification", {})
            session = run.get("session", {})
            if (
                run.get("directory")
                and session.get("lifecycle_status") == "stopped"
                and verification.get("all_checks_passed") is True
            ):
                job["status"] = "SUCCEEDED"
                job["stage"] = "Research and verification complete"
            else:
                job["status"] = "FAILED"
                job["error"] = "The worker returned without a verified terminal session."
        except Exception as exc:
            job["status"] = "FAILED"
            job["error"] = f"{type(exc).__name__}: {exc}"
    elif not future.done() and not future.running():
        job["status"] = "QUEUED"
        job["stage"] = "Waiting for another bounded run to finish"
    elif job["status"] not in {"VERIFYING", "QUEUED", "SUCCEEDED", "FAILED"}:
        job["status"] = "RUNNING"
    return job


def _run_fresh_demo(progress_callback=None) -> dict[str, Any]:
    """Run one fixed, fresh demonstration with this interpreter and isolated disk state."""
    if not DATASET.is_file() or not DATASET.with_suffix(".metadata.json").is_file():
        raise DemoRunError("The bundled synthetic dataset or its metadata sidecar is missing.")
    session_id = f"university-web-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:10]}"
    root = Path(tempfile.mkdtemp(prefix=f"{session_id}-"))
    output = root / session_id
    command = [
        sys.executable,
        "-u",
        "-m",
        "quant_agent.research.run",
        "--mode",
        "demo",
        "--dataset",
        str(DATASET),
        "--session-id",
        session_id,
        "--output-dir",
        str(output),
    ]
    started = time.monotonic()
    process = None
    lines: list[str] = []
    try:
        process = subprocess.Popen(
            command,
            cwd=APP_ROOT,
            env=_safe_child_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="strict",
            bufsize=1,
        )
        assert process.stdout is not None
        output_queue: Queue[str | None] = Queue()
        reader_errors: list[Exception] = []

        def collect_output() -> None:
            assert process is not None and process.stdout is not None
            try:
                for output_line in process.stdout:
                    output_queue.put(output_line)
            except Exception as exc:
                reader_errors.append(exc)
            finally:
                output_queue.put(None)

        reader = threading.Thread(target=collect_output, daemon=True)
        reader.start()
        while True:
            if time.monotonic() - started > RUN_TIMEOUT_SECONDS:
                process.kill()
                raise DemoRunError(
                    f"The demonstration exceeded {RUN_TIMEOUT_SECONDS} seconds and was stopped."
                )
            try:
                line = output_queue.get(timeout=0.25)
            except Empty:
                if process.poll() is not None:
                    break
                continue
            if line is None:
                break
            if line:
                cleaned = line.rstrip()
                lines.append(cleaned)
                if progress_callback:
                    progress_callback(cleaned)
        code = process.wait(timeout=5)
        reader.join(timeout=5)
        research_finished = time.monotonic()
        (output / "frontend_console.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if reader_errors:
            raise DemoRunError(
                f"Subprocess output was not valid UTF-8: {type(reader_errors[0]).__name__}"
            ) from reader_errors[0]
        if code != 0:
            tail = "\n".join(lines[-12:])
            raise DemoRunError(f"The demonstration exited with code {code}.\n{tail}")
        if progress_callback:
            progress_callback("[FRONTEND] Independent verification started")
        verification_started = time.monotonic()
        verify = subprocess.run(
            [sys.executable, str(VERIFIER), str(output), "--dataset", str(DATASET)],
            cwd=APP_ROOT,
            env=_safe_child_environment(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=VERIFY_TIMEOUT_SECONDS,
            check=False,
        )
        verification_finished = time.monotonic()
        if verify.returncode != 0:
            raise DemoRunError(
                "Independent numerical verification failed.\n" + verify.stderr[-4000:]
            )
        research_runtime = research_finished - started
        verification_runtime = verification_finished - verification_started
        total_runtime = verification_finished - started
        manifest_path = output / "manifest.json"
        manifest = load_json(manifest_path)
        manifest["frontend_timing_seconds"] = {
            "research_execution": research_runtime,
            "independent_verification": verification_runtime,
            "end_to_end": total_runtime,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        run = validate_run(output)
        run["runtime_seconds"] = total_runtime
        run["research_runtime_seconds"] = research_runtime
        run["verification_runtime_seconds"] = verification_runtime
        run["console_output"] = lines
        run["verifier_output"] = verify.stdout
        run["temporary_root"] = root
        return run
    except DemoRunError:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        shutil.rmtree(root, ignore_errors=True)
        raise
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        shutil.rmtree(root, ignore_errors=True)
        raise DemoRunError(
            f"The research run could not be validated: {type(exc).__name__}: {exc}"
        ) from exc


def _sanitize(value: Any, app_root: Path) -> Any:
    if isinstance(value, dict):
        return {
            str(k): _sanitize(v, app_root)
            for k, v in value.items()
            if not re.search(r"api.?key|authorization|secret|credential", str(k), re.I)
        }
    if isinstance(value, list):
        return [_sanitize(v, app_root) for v in value]
    if isinstance(value, str):
        result = re.sub(r"(?i)Bearer\s+[A-Za-z0-9._-]+", "Bearer [REDACTED]", value)
        result = re.sub(
            r"(?i)((?:GROQ|GEMINI|GOOGLE|OPENAI)_API_KEY\s*[=:]\s*)\S+",
            r"\1[REDACTED]",
            result,
        )
        result = result.replace(str(app_root), "<application-root>")
        result = re.sub(r"[A-Za-z]:\\(?:[^\s\"']+\\?)*", "<local-path>", result)
        return re.sub(r"(?<![\w])/(?:home|tmp|Users|var/tmp)/[^\s\"']+", "<local-path>", result)
    return value


def export_zip(run: dict[str, Any]) -> bytes:
    """Create a strict allowlist ZIP, excluding databases and arbitrary paths."""
    directory: Path = run["directory"]
    include = [
        "report.md",
        "report.html",
        "session.json",
        "runtime_objects.json",
        "trace.json",
        "demo_model_boundary.json",
        "frontend_console.log",
        "independent_verification.md",
        "independent_verification.json",
    ]
    buffer = tempfile.SpooledTemporaryFile(max_size=8_000_000)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in include:
            path = directory / name
            if not path.is_file():
                continue
            if path.suffix == ".json":
                payload = _sanitize(load_json(path, expected=(dict, list)), APP_ROOT)
                archive.writestr(
                    name, json.dumps(payload, indent=2, ensure_ascii=False, default=str)
                )
            else:
                text = path.read_text(encoding="utf-8")
                text = _sanitize(text, APP_ROOT)
                archive.writestr(name, text)
        plots = directory / "plots"
        if plots.is_dir():
            for path in plots.glob("*.svg"):
                if path.is_file() and path.parent == plots:
                    archive.write(path, f"plots/{path.name}")
    buffer.seek(0)
    return buffer.read()


def cleanup_run(run: dict[str, Any]) -> None:
    """Remove only this browser session's completed temporary directory."""
    session_id = run.get("session", {}).get("research_session_id")
    raw_root = run.get("temporary_root")
    if not isinstance(session_id, str) or not session_id or not raw_root:
        return
    root = Path(raw_root).resolve()
    if root != Path(root.anchor) and root.is_dir() and root.name.startswith(session_id + "-"):
        shutil.rmtree(root, ignore_errors=True)
