"""Shared two-layer SymPy oracle helpers for `rsym` differential tests.

Layer A: `rsym` internal canonical structural invariants (`expr.verify_invariants()`).
Layer B1: `to_sympy(evaluate=False)` structural sanity check (catches bogus shapes SymPy
          would otherwise silently auto-simplify under `evaluate=True`!).
Layer B2: Semantic equivalence against SymPy 1.14 (exact `expand(diff) == 0` or 5-point
          complex numeric spot-check within IEEE-754 `f64` bounds).
"""

from __future__ import annotations

import cmath
import math
import os

import pytest
import sympy
from sympy import Add, Mul, Pow, S

TOTAL_FUZZ_EXAMPLES = int(os.environ.get("RSYM_FUZZ_EXAMPLES", "120"))
FUZZ_PER_TEST = max(1, math.ceil(TOTAL_FUZZ_EXAMPLES / 4))

# Fixed well-conditioned complex probe points away from common branch cuts & poles.
PROBE_POINTS = (
    {"x": 1.3 + 0.4j, "y": 2.1 - 0.7j, "z": 0.8 + 1.5j},
    {"x": 0.7 - 1.1j, "y": 1.6 + 0.3j, "z": 2.4 - 0.2j},
    {"x": 2.5 + 0.9j, "y": 0.6 + 1.2j, "z": 1.1 - 0.8j},
    {"x": 1.9 - 0.5j, "y": 1.2 - 1.3j, "z": 0.9 + 0.4j},
    {"x": 0.4 + 0.8j, "y": 2.3 + 0.5j, "z": 1.7 - 0.6j},
)


def assert_raw_sympy_canonical(raw) -> None:
    """Layer B1: inspect `to_sympy(evaluate=False)` for unsimplified bogus nodes."""
    stack = [raw]
    visited: set[int] = set()
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in visited:
            continue
        visited.add(nid)

        if isinstance(node, Add):
            for arg in node.args:
                assert not isinstance(arg, Add), f"nested Add in raw tree: {raw!r}"
                assert arg is not S.Zero, f"bare Zero inside Add: {raw!r}"
                stack.append(arg)
        elif isinstance(node, Mul):
            for arg in node.args:
                assert not isinstance(arg, Mul), f"nested Mul in raw tree: {raw!r}"
                assert arg is not S.One, f"exact One inside Mul: {raw!r}"
                assert arg is not S.Zero, f"exact Zero inside Mul: {raw!r}"
                stack.append(arg)
        elif isinstance(node, Pow):
            b, e = node.args
            assert e is not S.Zero, f"Pow(_, 0) in raw tree: {raw!r}"
            assert e is not S.One, f"Pow(_, 1) in raw tree: {raw!r}"
            assert not (b is S.ImaginaryUnit and e.is_Integer), f"Pow(I, int) in raw tree: {raw!r}"
            stack.append(b)
            stack.append(e)


def assert_symbolic_eq(rsym_expr, sympy_expected) -> None:
    """Exact symbolic comparison using `evaluate=False` raw export."""
    rsym_expr.verify_invariants()
    raw = rsym_expr.to_sympy(evaluate=False)
    assert_raw_sympy_canonical(raw)
    if sympy_expected is sympy.nan:
        assert raw is sympy.nan, f"expected nan, got {raw!r}"
        return
    if sympy_expected in (sympy.oo, -sympy.oo, sympy.zoo):
        assert raw == sympy_expected, f"expected {sympy_expected!r}, got {raw!r}"
        return
    assert raw == sympy_expected, f"exact mismatch: rsym_raw={raw!r} != sympy={sympy_expected!r}"


def assert_numeric_eq(
    rsym_expr,
    expected: float,
    *,
    rel_tol: float = 1e-12,
    abs_tol: float = 0.0,
) -> None:
    """Assert IEEE-754 `f64` numeric equivalence within documented `f64` bounds."""
    rsym_expr.verify_invariants()
    raw = rsym_expr.to_sympy(evaluate=False)
    if math.isnan(expected):
        assert raw is sympy.nan, f"expected nan, got {raw!r}"
        return
    if math.isinf(expected):
        target = sympy.oo if expected > 0 else -sympy.oo
        assert raw == target, f"expected {target!r}, got {raw!r}"
        return
    got_f = float(raw)
    assert math.isclose(got_f, expected, rel_tol=rel_tol, abs_tol=abs_tol), (
        f"float mismatch: rsym={got_f!r} != expected={expected!r}"
    )


def _eval_complex(expr, vals: dict[str, complex]) -> complex | None:
    try:
        v = complex(expr.subs(vals).evalf(25))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not (math.isfinite(v.real) and math.isfinite(v.imag)):
        return None
    if abs(v) > 1e100:
        return None
    return v


def _reeval_sympy(node):
    if isinstance(node, Add):
        return Add(*(_reeval_sympy(a) for a in node.args))
    if isinstance(node, Mul):
        return Mul(*(_reeval_sympy(a) for a in node.args))
    if isinstance(node, Pow):
        return Pow(_reeval_sympy(node.args[0]), _reeval_sympy(node.args[1]))
    return node


def _flatten_int_pows(node):
    """Flatten `(b**e1)**n -> b**(e1*n)` for exact integer `n` (valid in associative rings).

    Compensates for SymPy 1.14 leaving `(-(A*A))**2` as `(A**2)**2` instead of `A**4`.
    """
    if isinstance(node, Add):
        return Add(*(_flatten_int_pows(a) for a in node.args))
    if isinstance(node, Mul):
        return Mul(*(_flatten_int_pows(a) for a in node.args))
    if isinstance(node, Pow):
        b = _flatten_int_pows(node.args[0])
        e = _flatten_int_pows(node.args[1])
        if isinstance(b, Pow) and e.is_Integer:
            return Pow(b.args[0], b.args[1] * e)
        return Pow(b, e)
    return node


def verify_against_sympy(
    rsym_expr,
    sympy_expected,
    *,
    check_structural: bool = False,
    allow_numeric_spotcheck: bool = True,
) -> None:
    """Two-layer oracle check combining invariants, raw AST sanity, and SymPy equivalence."""
    # Layer A
    rsym_expr.verify_invariants()
    # Layer B1
    raw = rsym_expr.to_sympy(evaluate=False)
    assert_raw_sympy_canonical(raw)

    if check_structural:
        assert raw == sympy_expected, f"structural mismatch: raw={raw!r} != expected={sympy_expected!r}"
        return

    if sympy_expected is sympy.nan:
        assert raw is sympy.nan, f"expected nan, got {raw!r}"
        return
    if sympy_expected in (sympy.oo, -sympy.oo, sympy.zoo):
        assert raw == sympy_expected, f"expected {sympy_expected!r}, got {raw!r}"
        return

    # Fast exact identity check first.
    if raw == sympy_expected:
        return

    # Check non-finite expressions structurally (canonical arg order may differ in raw Add/Mul).
    if any(c in raw.atoms() or c in sympy_expected.atoms() for c in (sympy.oo, -sympy.oo, sympy.zoo, sympy.nan)):
        assert _reeval_sympy(raw) == sympy_expected, (
            f"non-finite mismatch: raw={raw!r} != expected={sympy_expected!r}"
        )
        return

    # Exact expansion check works cleanly for commutative & non-commutative small trees.
    if not allow_numeric_spotcheck or not raw.is_commutative or not sympy_expected.is_commutative:
        diff = sympy.expand(raw - sympy_expected)
        if diff != 0:
            diff = sympy.expand(_flatten_int_pows(raw) - _flatten_int_pows(sympy_expected))
        assert diff == 0, f"symbolic mismatch: raw={raw!r}, expected={sympy_expected!r}, diff={diff!r}"
        return

    # Layer B2: 5-point complex spot-check for fast commutative & float fuzzing.
    checked = 0
    for pts in PROBE_POINTS:
        v_raw = _eval_complex(raw, pts)
        v_exp = _eval_complex(sympy_expected, pts)
        if v_raw is None or v_exp is None:
            continue
        checked += 1
        assert cmath.isclose(v_raw, v_exp, rel_tol=1e-7, abs_tol=1e-9), (
            f"numeric mismatch at {pts}: raw={raw!r} ({v_raw}) != expected={sympy_expected!r} ({v_exp})"
        )
    if checked == 0:
        diff = sympy.expand(raw - sympy_expected)
        assert diff == 0, f"fallback mismatch: raw={raw!r} != expected={sympy_expected!r}"


@pytest.fixture
def ctx():
    import rsym

    return rsym.Context()
