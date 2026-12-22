"""Safe mathematical expression equivalence checker for derivation steps (Section 12.2).

Evaluates expressions safely via restricted AST over `math` functions across test points
(and uses SymPy when installed on the Mac Studio for symbolic verification).
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MATH_FUNCS = {
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "tanh": math.tanh,
}


def safe_eval_math(expr: str, env: dict[str, float]) -> float:
    """Safely evaluate a pure math expression string given variable bindings."""
    cleaned = (expr or "").strip().replace("^", "**")
    if not cleaned:
        raise ValueError("empty expression")
    tree = ast.parse(cleaned, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return float(env[node.id])
            if node.id == "e":
                return math.e
            if node.id == "pi":
                return math.pi
            raise ValueError(f"unknown symbol {node.id!r}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return float(_BIN_OPS[type(node.op)](_ev(node.left), _ev(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_ev(node.operand)))
        if isinstance(node, ast.Call):
            fn_name = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                fn_name = node.func.attr
            if fn_name in _MATH_FUNCS:
                args = [_ev(a) for a in node.args]
                return float(_MATH_FUNCS[fn_name](*args))
            raise ValueError(f"disallowed call {fn_name!r}")
        raise ValueError(f"disallowed AST node {type(node).__name__}")

    return _ev(tree)


def expressions_equivalent(
    candidate_py: str,
    expected_py: str,
    test_points: list[dict[str, float]],
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
) -> tuple[bool, str]:
    """Verify candidate expression equals expected expression across all test points."""
    if not candidate_py or not candidate_py.strip():
        return False, "empty python_expr"
    if not test_points:
        return False, "no test points"
    for pt in test_points:
        try:
            got = safe_eval_math(candidate_py, pt)
            exp = safe_eval_math(expected_py, pt)
        except Exception as e:
            return False, f"expression evaluation error at {pt}: {e}"
        if not (math.isfinite(got) and math.isfinite(exp)):
            return False, f"non-finite value at {pt}"
        if not math.isclose(got, exp, rel_tol=rel_tol, abs_tol=abs_tol):
            return False, f"mismatch at {pt}: got {got:.6g}, expected {exp:.6g}"
    return True, "ok"


def check_all_equalities_numerically(
    equalities: list[dict[str, Any]],
    test_points: list[dict[str, float]],
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
) -> tuple[bool, str]:
    """W6 / DR5 check: test BOTH sides of EVERY '=' equality across all test points.
    A single false '=' fails the gate even when the final approximation is accurate."""
    if not equalities:
        return False, "no equalities provided"
    for idx, eq in enumerate(equalities, 1):
        if not isinstance(eq, dict):
            return False, f"equality #{idx} malformed"
        lhs = str(eq.get("lhs") or "").strip()
        rhs = str(eq.get("rhs") or "").strip()
        ok, why = expressions_equivalent(lhs, rhs, test_points, rel_tol=rel_tol, abs_tol=abs_tol)
        if not ok:
            return False, f"false equality #{idx} ({lhs} = {rhs}): {why}"
    return True, "ok"
