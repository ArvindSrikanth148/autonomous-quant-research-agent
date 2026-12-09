import pytest

from quant_agent.research.operation_registry import (
    OperationDefinition,
    OperationRegistry,
    build_builtin_registry,
)


def _handler(context, inputs):
    return {"value": inputs["value"]}


def test_register_and_lookup_operation() -> None:
    registry = OperationRegistry()
    registry.register(OperationDefinition("test.echo", _handler, frozenset({"value"})))
    assert registry.get("test.echo").handler is _handler
    assert registry.names() == ("test.echo",)


def test_duplicate_registration_rejected() -> None:
    registry = OperationRegistry()
    definition = OperationDefinition("test.echo", _handler)
    registry.register(definition)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(definition)


def test_unregistered_operation_rejected() -> None:
    with pytest.raises(ValueError, match="not allowlisted"):
        OperationRegistry().get("os.execute")


def test_input_contract_rejects_missing_and_unknown_keys() -> None:
    registry = OperationRegistry()
    registry.register(OperationDefinition("test.echo", _handler, frozenset({"value"})))
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs("test.echo", {})
    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs("test.echo", {"value": 1, "shell": True})


def test_builtin_registry_contains_safe_operation_families() -> None:
    registry = build_builtin_registry()
    names = registry.names()
    assert "signal.evaluate" in names
    assert "stats.cross_sectional_ic" in names
    assert "validation.temporal_split" in names
    assert "stats.permutation_test" in names
