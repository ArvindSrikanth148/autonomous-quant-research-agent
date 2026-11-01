# Repository layout and ownership

This is the cleaned, single-root layout of the merged repository.

- `src/quant_agent/` is the one authoritative Project 2 package. It uses the latest implementation previously under `p2/src/quant_agent/`.
- `vendor/project1_engine/src/` is the bundled Project 1 quantitative engine used by the bridge. Do not edit a second copy elsewhere.
- `tests/` is the single Project 2 test suite. Where the old and updated trees had the same test path, the updated `p2/tests/` version was retained. Root-only tests were preserved.
- `docs/` contains implementation notes previously nested under `p2/`.
- `pyproject.toml` at the repository root is the single package/test configuration.

The former nested `p2/` directory was removed from this cleaned distribution to avoid duplicate source trees, duplicate test suites, and competing project configurations.

## Development

From the repository root, create/activate a Python 3.11 virtual environment, install `.[dev]`, and run `python -m pytest -v`.

## Important boundary

This cleanup consolidates code ownership; it does not claim that the autonomous planner, production sandbox, or all financial operations have passed full real-data end-to-end verification. Review test results and integration configuration before treating any capability as production-ready.
