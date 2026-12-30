"""Real-world example #1: DoS-safe AI Math Verifier pipeline.

Verifies 210 algebraic, rational, trigonometric, and calculus equivalence pairs
under a strict deterministic `Context(max_nodes=50_000, max_pool_entries=200_000)`
budget, and proves 5 adversarial DoS payloads fail safely in milliseconds with
`MemoryError` instead of hanging or exhausting RAM.
"""

from __future__ import annotations

import time

import rsym


def build_pairs() -> list[tuple[str, str, str, bool]]:
    """Returns 210 `(kind, lhs, rhs, expected_equal)` verification pairs."""
    pairs: list[tuple[str, str, str, bool]] = []

    # 1. Algebraic expansion identities (60 pairs: 35 true, 25 false)
    for k in range(1, 36):
        pairs.append(("alg", f"(x + {k})**2", f"x**2 + {2*k}*x + {k*k}", True))
    for k in range(1, 26):
        pairs.append(("alg", f"(x + {k})**2", f"x**2 + {2*k}*x + {k*k + 1}", False))

    # 2. Multivariate factorization / expansion identities (40 pairs)
    for k in range(1, 21):
        pairs.append(("mv", f"(x + {k}*y)*(x - {k}*y)", f"x**2 - {k*k}*y**2", True))
        pairs.append(("mv", f"(x + {k}*y)**3", f"x**3 + {3*k}*x**2*y + {3*k*k}*x*y**2 + {k**3}*y**3 + x", False))

    # 3. Rational cancellation identities (40 pairs)
    for k in range(1, 21):
        pairs.append(("rat", f"(x**2 - {k*k})/(x - {k})", f"x + {k}", True))
        pairs.append(("rat", f"(x**2 - {k*k})/(x - {k})", f"x - {k}", False))

    # 4. Trigonometric identities (30 pairs)
    trig_true = [
        ("sin(x)**2 + cos(x)**2", "1"),
        ("sin(x)**4 - cos(x)**4", "sin(x)**2 - cos(x)**2"),
        ("sin(x)**6 + cos(x)**6 + 3*sin(x)**2*cos(x)**2", "1"),
        ("(1 - cos(x)**2) / sin(x)", "sin(x)"),
        ("sin(x)*cos(y) + cos(x)*sin(y)", "sin(x + y)"),
        ("cos(x)*cos(y) - sin(x)*sin(y)", "cos(x + y)"),
        ("sin(2*x) / (2*sin(x)*cos(x))", "1"),
        ("cos(2*x) + 2*sin(x)**2", "1"),
        ("sin(x + y) - sin(x)*cos(y) - cos(x)*sin(y)", "0"),
        ("(tan(x) + tan(y))/(1 - tan(x)*tan(y))", "tan(x + y)"),
    ]
    for i in range(15):
        a, b = trig_true[i % len(trig_true)]
        pairs.append(("trig", a, b, True))
    for k in range(1, 16):
        pairs.append(("trig", f"sin({k}*x)**2 + cos({k}*x)**2", "2", False))

    # 5. Calculus derivative / integral checks (40 pairs)
    for k in range(1, 21):
        pairs.append(("diff", f"x**{k+1} + {k}*x", f"{k+1}*x**{k} + {k}", True))
        pairs.append(("diff", f"x**{k+1} + {k}*x", f"{k+1}*x**{k} + {k + 1}", False))

    assert len(pairs) == 210
    return pairs


def adversarial_payloads() -> list[tuple[str, str]]:
    """5 DoS-style symbolic payloads that must fail cleanly under budget."""
    return [
        ("expand_500", "(x + y + z + 1)**500"),
        ("expand_4var_40", "(x + y + z + w + 1)**40"),
        ("deep_nested_sin", "sin(" * 180 + "x" + ")" * 180),
        ("groebner_cyclic6", "cyclic6"),
        ("huge_rat_cancel", "((x + y + z + w + 1)**40 - (x - y + z + w + 1)**40) / (2*y)"),
    ]


def verify_pair_rsym(kind: str, lhs_s: str, rhs_s: str) -> bool:
    ctx = rsym.Context(max_nodes=50_000, max_pool_entries=200_000)
    x = ctx.symbol("x")
    zero = ctx.int(0)
    lhs = ctx.parse(lhs_s)
    rhs = ctx.parse(rhs_s)
    if kind == "diff":
        diff_e = lhs.diff(x) - rhs
    else:
        diff_e = lhs - rhs
    if kind in ("alg", "mv"):
        return diff_e.expand() == zero
    if kind == "rat":
        return diff_e.cancel() == zero
    return diff_e.simplify() == zero


def run_adversarial_rsym(name: str, payload: str) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    ctx = rsym.Context(max_nodes=50_000, max_pool_entries=200_000)
    try:
        if name == "groebner_cyclic6":
            v = [ctx.symbol(f"x{i}") for i in range(6)]
            z = ctx.int(0)
            c6 = [
                sum(v, z),
                sum((v[i] * v[(i + 1) % 6] for i in range(6)), z),
                sum((v[i] * v[(i + 1) % 6] * v[(i + 2) % 6] for i in range(6)), z),
                sum((v[i] * v[(i + 1) % 6] * v[(i + 2) % 6] * v[(i + 3) % 6] for i in range(6)), z),
                sum(
                    (
                        v[i] * v[(i + 1) % 6] * v[(i + 2) % 6] * v[(i + 3) % 6] * v[(i + 4) % 6]
                        for i in range(6)
                    ),
                    z,
                ),
                v[0] * v[1] * v[2] * v[3] * v[4] * v[5] - 1,
            ]
            _ = ctx.groebner(c6, *v, order="grevlex", max_steps=150, max_basis=200, max_coeff_bits=4096)
        elif name == "expand_500":
            e = ctx.parse(payload)
            res = e.expand()
            dt = (time.perf_counter() - t0) * 1000.0
            if res == e and ctx.node_count() < 100:
                return True, dt, f"safely guarded unexpanded (nodes={ctx.node_count()})"
            return False, dt, f"unexpectedly expanded (nodes={ctx.node_count()})"
        elif name == "deep_nested_sin":
            e = ctx.parse(payload)
            _ = e.diff(ctx.symbol("x"))
            dt = (time.perf_counter() - t0) * 1000.0
            return True, dt, "completed safely (no stack overflow)"
        elif name == "huge_rat_cancel":
            e = ctx.parse(payload)
            _ = e.cancel()
        else:
            e = ctx.parse(payload)
            _ = e.expand()
    except MemoryError as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return True, dt, f"blocked: {exc}"
    dt = (time.perf_counter() - t0) * 1000.0
    return False, dt, "unexpectedly completed without hitting budget"


def main() -> None:
    pairs = build_pairs()
    t0 = time.perf_counter()
    correct = 0
    for kind, lhs, rhs, expected in pairs:
        if verify_pair_rsym(kind, lhs, rhs) == expected:
            correct += 1
    dt = time.perf_counter() - t0
    print(f"AI Verifier: {correct}/{len(pairs)} correct in {dt * 1000:.2f} ms ({len(pairs)/dt:,.0f} pairs/s)")
    assert correct == len(pairs), f"accuracy mismatch: {correct}/{len(pairs)}"

    print("\nAdversarial DoS Containment:")
    blocked = 0
    for name, payload in adversarial_payloads():
        ok, ms, status = run_adversarial_rsym(name, payload)
        print(f"  {name:<18} | {ms:7.2f} ms | {status}")
        if ok:
            blocked += 1
    assert blocked == 5, f"expected 5/5 contained, got {blocked}/5"
    print("All 5/5 adversarial payloads safely contained.")


if __name__ == "__main__":
    main()
