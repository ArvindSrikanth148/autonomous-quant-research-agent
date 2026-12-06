"""Safe parser from a bounded mathematical notation to SignalExpression."""
from __future__ import annotations

import ast
import math
import re
from typing import Any

from quant_agent.schemas.signal import SignalExpression


class ExpressionTranslationError(ValueError):
    """Formula is invalid, unsupported, or references an unavailable feature."""


_UNARY = {"negate": "negate", "absolute": "absolute", "abs": "absolute",
          "log": "log", "rank": "rank", "zscore": "zscore"}
_ROLLING = {"mean": "mean", "std": "std", "sum": "sum", "min": "min", "max": "max"}
_BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,99}$")


def translate_signal_formula(
    formula: str,
    *,
    available_features: set[str] | None = None,
    max_nodes: int = 64,
    max_depth: int = 16,
) -> SignalExpression:
    """Parse a Python-like expression using only the explicit safe grammar.

    No Python evaluation is used. Rolling calls use ``mean(expr, window)`` (and
    the corresponding ``std/sum/min/max`` names), with an integer window 2..252.
    """
    if not isinstance(formula, str) or not formula.strip() or len(formula) > 500:
        raise ExpressionTranslationError("formula must be non-empty and at most 500 characters")
    try:
        parsed = ast.parse(formula.strip(), mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ExpressionTranslationError(f"formula syntax is invalid: {exc.msg if isinstance(exc, SyntaxError) else exc}") from exc
    count = 0
    allowed = available_features

    def convert(node: ast.AST, depth: int) -> dict[str, Any]:
        nonlocal count
        count += 1
        if count > max_nodes or depth > max_depth:
            raise ExpressionTranslationError("formula exceeds the configured expression complexity limit")
        if isinstance(node, ast.Name):
            if not _NAME.fullmatch(node.id):
                raise ExpressionTranslationError(f"invalid feature identifier {node.id!r}")
            if allowed is not None and node.id not in allowed:
                raise ExpressionTranslationError(f"feature {node.id!r} is unavailable from the dataset or declared transforms")
            return {"kind": "feature", "feature": node.id}
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
            if not math.isfinite(float(value)) or abs(float(value)) > 1_000_000_000:
                raise ExpressionTranslationError("numeric constants must be finite and within the SignalExpression range")
            return {"kind": "constant", "value": value}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return {"kind": "unary", "operator": "negate", "children": [convert(node.operand, depth + 1)]}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return convert(node.operand, depth + 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return {"kind": "binary", "operator": _BINARY[type(node.op)],
                    "children": [convert(node.left, depth + 1), convert(node.right, depth + 1)]}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id.lower()
            if name in _UNARY and len(node.args) == 1:
                return {"kind": "unary", "operator": _UNARY[name], "children": [convert(node.args[0], depth + 1)]}
            if name in _ROLLING and len(node.args) == 2:
                operand, window_node = node.args
                if not isinstance(window_node, ast.Constant) or type(window_node.value) is not int or not 2 <= window_node.value <= 252:
                    raise ExpressionTranslationError("rolling window must be an integer literal in [2, 252]")
                return {"kind": "rolling", "operator": _ROLLING[name],
                        "children": [convert(operand, depth + 1)], "window": window_node.value}
            raise ExpressionTranslationError(f"unsupported function or arity: {name}")
        if isinstance(node, ast.Call):
            raise ExpressionTranslationError("only allowlisted named functions without keyword arguments are supported")
        raise ExpressionTranslationError(f"unsupported expression syntax: {type(node).__name__}")

    return SignalExpression.model_validate(convert(parsed.body, 1))
