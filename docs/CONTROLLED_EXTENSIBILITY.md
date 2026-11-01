# Custom operation lifecycle specification

**Status:** Phase 2 complete for the supported declarative form.
**Updated:** 2026-10-23

## Lifecycle and state transitions

`OperationExtensionManager` is the control plane around the existing `OperationRegistry` and `ExperimentExecutor`. It does not add a second plan runtime.

| State | Entry/action | Visible to plans? | Failure behavior |
|---|---|---:|---|
| Proposed | `propose(candidate)` validates ID, implementation form, schemas, test case shape and duplicate name; it stores an owned snapshot. | No | Raises `ExtensionRejected`; nothing is staged. |
| Staged | Candidate is held in process memory by operation ID. | No | `validate` can be retried. |
| Validated | `validate(name)` calls `ProcessSandboxRunner` by default (or an explicitly configured runner); the report is tied to the staged snapshot. | No | Worker errors, timeouts, malformed reports, or any false gate prevent promotion. |
| Promoted | `promote(name)` rechecks the candidate and report, builds a runtime-validated handler using the fixed interpreter, and registers an `OperationDefinition`. | Yes, after `registry.install_on(executor)` | Duplicate registry IDs or failed checks leave it unpromoted. |
| Executed | The normal `ExperimentExecutor` preflights plan input names, resolves `$ref` values, invokes the registered handler, validates its result, and can pass outputs to later operations. | Yes | Runtime validation and handler errors propagate with step/plan context. |

Promotion removes the staged candidate and its report. A candidate cannot be promoted before a passing report. The report is a deployment assertion, not cryptographic proof that a sandbox exists; the deployment must supply and secure the runner.

## Supported and unsupported implementation forms

The only promotable custom form is the data-only `series_affine` descriptor:

```json
{"kind":"series_affine","input":"values","scale":"scale","offset":"offset","output":"result"}
```

It takes one pandas Series and two finite numeric inputs, and returns `values * scale + offset` as a Series named by `output`. The descriptor is checked against the input/output schemas and interpreted by fixed package code. It cannot import modules, call arbitrary functions, access files/network/process state, or execute source text. Plans compose with upstream and downstream operations through ordinary `$ref` references; dependencies inside a candidate are not supported or needed.

Python callables/source strings, bytecode, imports, arbitrary expression trees, unrecognized DSL kinds, and candidate-declared dependencies are not supported for promotion. Legacy executor handlers registered directly outside this manager retain their existing compatibility behavior; that does not make them eligible as agent-authored extensions.

## Definition and runtime validation

Names must be namespaced identifiers. Input/output schemas use a deliberately small object-schema subset: `string`, `number`, `integer`, `boolean`, `array`, `object`, and `x-python-type` `dataframe`/`series`. Unsupported keywords and types are rejected. `required` names must exist in `properties`; `additionalProperties` is boolean and defaults to false. Runtime checks validate required/unknown input keys, pandas types, numeric finiteness, output mapping shape, and output schema. The supported DSL additionally checks that its referenced fields have compatible Series/numeric schema declarations.

The current schema checks are not a general JSON Schema implementation and are not a security sandbox. `$ref` output field/type compatibility is checked at runtime by the consumer handler, because the general plan validator does not carry types across DAG edges.

The candidate includes test cases with expected outputs. The built-in `ProcessSandboxRunner` sends only bounded JSON to a separate Python process, starts it in a temporary working directory with a minimal environment, and enforces a wall-clock timeout. The worker imports no application modules and cannot receive Python code or pandas objects. It checks input/output schemas, executes the fixed `series_affine` descriptor, and compares results both to declared expectations and to a separate scalar `Decimal` reference. The runner reports success only after receiving a valid response from a different PID. Test doubles still verify gate mechanics only; process isolation and reference validation are demonstrated by tests using the actual worker.

## Registration, persistence, and restart behavior

`OperationRegistry`, staging, and promotion are process-local and in-memory. `OperationRegistry.install_on(executor)` installs that registry's current definitions into the executor. No extension database, package writer, or startup loader exists, so promoted custom registrations do **not** survive process restart. This matches the current explicit allowlist architecture: a deployment must explicitly rebuild/register approved operations at startup. Persistence is not implemented because no storage format, approval authority, or deployment lifecycle was specified; serializing Python handlers would also violate the supported declarative boundary. The built-in Project 1 and Project 2 operation population remains unchanged.

## Security boundaries and limitations

- The manager never executes a candidate-provided Python handler in the trusted executor. In fact, callable candidates are rejected before staging.
- Schema validation only checks data shape. It does not isolate computation, prove an implementation correct, or establish independent research references.
- The process worker runs under the same OS account and retains that account's ambient permissions; it is not a container, restricted token, seccomp profile, or network/filesystem sandbox. This is acceptable for the current fixed data-only DSL because candidate code is never executed. Do not expand the DSL to executable code without adding a stronger OS security boundary.
- The declarative interpreter is the only currently supported promoted form. It is intentionally narrow and is not a general custom-calculation language.
- Promotion is an in-memory allowlist update. Production deployment must control which manager/registry is exposed and how approved definitions are reconstructed after restart.
- Financial validity, temporal alignment, leakage, statistical assumptions, multiple testing, market data provenance and realistic transaction costs remain outside this lifecycle guarantee.

## Verification coverage

`tests/unit/test_operation_extensions.py` covers valid proposal/validation/promotion, a real `ExperimentExecutor` plan with upstream `signal.evaluate` → custom affine transform → downstream `stats.correlation` references, malformed schemas/definitions, missing and wrong runtime inputs, duplicate IDs, invalid dependencies, failed validation/promotion, unsupported Python/form kinds, mutation after proposal, timeout/crash handling, actual child-process identity, independent reference rejection, and runtime error propagation. The tests use the real `ProcessSandboxRunner` for success, reference mismatch, timeout, and worker launch failure. Other lifecycle tests use doubles only for simple promotion-gate mechanics.

## Phase 2 exit-gate verdict

The tested `series_affine` candidate completes the proposal → isolated process validation → promotion → registry installation → real experiment plan → upstream/downstream `$ref` lifecycle. Callable/source-based candidates, validation mismatches, timeouts, and worker failures cannot be promoted. Phase 2 is complete for this constrained form. The child process provides process separation, timeout, temporary working directory, and reduced environment; it does not restrict same-user filesystem/network permissions. Arbitrary candidate code remains unsupported.
