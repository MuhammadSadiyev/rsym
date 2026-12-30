"""Shared SymPy oracle helpers for `rsym` differential tests.

Oracle precision policy (ADR-001 Rev 5):
- Exact types (`Int`, `BigInt`, `Rat`, `BigRat`, `Const`, `Symbol`) are checked for exact
  symbolic equality against SymPy.
- IEEE-754 `f64` floats have a 53-bit significand (~15–17 decimal digits); `-0.0` is
  canonicalized to `+0.0`, all NaN payloads map to `Const(NaN)`, and `±inf` map to
  `Const(Inf)` / `Const(NegInf)`. Numeric checks compare within `f64` tolerance.
"""

from __future__ import annotations

import math

import pytest
import sympy


def assert_symbolic_eq(rsym_expr, sympy_expected) -> None:
    """Assert exact symbolic equivalence between an `rsym.Expr` and a SymPy expression."""
    got = rsym_expr.to_sympy()
    if sympy_expected is sympy.nan:
        assert got is sympy.nan, f"expected nan, got {got!r}"
        return
    if sympy_expected in (sympy.oo, -sympy.oo, sympy.zoo):
        assert got == sympy_expected, f"expected {sympy_expected!r}, got {got!r}"
        return
    assert got == sympy_expected, f"exact mismatch: rsym={got!r} != sympy={sympy_expected!r}"


def assert_numeric_eq(rsym_expr, expected: float, *, rel_tol: float = 1e-12, abs_tol: float = 0.0) -> None:
    """Assert IEEE-754 `f64` numeric equivalence within documented `f64` bounds."""
    got = rsym_expr.to_sympy()
    if math.isnan(expected):
        assert got is sympy.nan, f"expected nan, got {got!r}"
        return
    if math.isinf(expected):
        target = sympy.oo if expected > 0 else -sympy.oo
        assert got == target, f"expected {target!r}, got {got!r}"
        return
    got_f = float(got)
    assert math.isclose(got_f, expected, rel_tol=rel_tol, abs_tol=abs_tol), (
        f"float mismatch: rsym={got_f!r} != expected={expected!r}"
    )


@pytest.fixture
def ctx():
    import rsym

    return rsym.Context()
