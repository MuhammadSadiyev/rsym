# rsym

High-performance, arena-backed symbolic mathematics engine written in Rust with `PyO3` (`abi3-py39`) Python bindings.

`rsym` is designed around deterministic performance, compact memory layout, strict SymPy 1.14 oracle verification, and **built-in DoS safety** (explicit node, pool, step, basis, and coefficient-bit budgets).

---

## Architecture

- **Compact hash-consed arena (`rsym-core`):**
  - `size_of::<ExprNode>() == 24 B`, `size_of::<ExprMeta>() == 16 B`, `size_of::<ExprId>() == 4 B` (compile-time asserted).
  - Zero per-node `Arc`/`Vec` heap allocations: `Add`, `Mul`, `Pow`, and `NaryFn` store flat spans into reusable arena pools.
  - O(1) structural equality via `ExprId(u32)` and canonical `Ord` on `ExprId` (recursive `default_sort_key` only runs in the printer).
  - Zero pool leaks on cache hits (scratch buffers are queried before pushing to arena pools).
- **Compiler-enforced safepoint GC (`rsym-py`):**
  - `Arena::gc` never runs during `intern*` or inner algorithms — only at explicit `ctx.gc()` or top-level PyO3 safepoints.
  - `crates/rsym-py/src/ctx_state.rs` keeps `maybe_safepoint_gc` strictly private inside `mod inner`, making GC-before-root unrepresentable at compile time.
  - Deadlock-free two-lock design: `Expr::drop` only pushes slots into `pending_frees` and never acquires the main `Arena` mutex. Zero Python C-API calls occur while holding the `Arena` lock.
- **Deterministic DoS budgets:**
  - `Context(max_nodes=..., max_pool_entries=...)` bounds total nodes and flat-pool entries.
  - `groebner(..., max_steps=..., max_basis=..., max_coeff_bits=...)` bounds Buchberger steps, basis size, and integer coefficient bit length.
- **L1-tiled chunked bytecode VM (`CompiledExpr`):**
  - Liveness-based register reuse over `[f64; 64]` L1d-resident tiles with `rayon` multi-threading and zero-copy NumPy `f64` input buffers (GIL released).
- **Strictly acyclic 10-crate workspace DAG:**
  ```text
  rsym-core
    └─ rsym-polys (bit-packed u64/u128/flat polys, Monagan-Pearce div, DupFp/ZZ/QQ, Wang factor, Gröbner)
         ├─ rsym-matrices (domain-lifted Bareiss, Berkowitz, eigen, jacobian/hessian, CSR sparse)
         ├─ rsym-calculus (formal Laurent-Puiseux-Log series, Gruntz 1996 limits)
         └─ rsym-simplify (Fu trigsimp, assumption-safe powsimp/logcombine, radsimp, collect)
              └─ rsym-solvers (sets, linsolve, Cardano/Ferrari, VCA CRootOf, solve/solveset, nonlinsolve)
                   └─ rsym-integrate (Hermite, Lazard-Rioboo-Trager, Risch, heurisch, definite)
                        └─ rsym-ode (1st-order 5 classes, nth-order linear + VOP, Cauchy-Euler, ICS, checkodesol)
                             ├─ rsym (unified Rust facade crate + prelude + doc-tests)
                             └─ rsym-py (8-module PyO3 binding -> python/rsym/__init__.py + __init__.pyi + py.typed)
  ```

---

## Quick Start

### Python (`pip` / `maturin develop --release`)

```python
import numpy as np
import rsym

ctx = rsym.Context(max_nodes=100_000, max_pool_entries=500_000)
x, y = ctx.symbol("x"), ctx.symbol("y")

# Polynomial expansion, factoring, rational simplification
expr = ((x + y + 1) ** 3).expand()
print(expr.diff(x).factor())  # 3*(x + y + 1)**2

# Formal series & Gruntz limits
f = (ctx.tan(ctx.sin(x)) - ctx.sin(ctx.tan(x))) / x**7
print(ctx.limit(f, x, 0, "+"))  # 1/30

# Integration & ODEs
print(ctx.integrate(1 / (x**4 + 1), x))
y_fn = ctx.Function("y")
yx = y_fn(x)
yp = ctx.Derivative(yx, x)
y2 = ctx.Derivative(yx, x, 2)
ode = y2 + yx - ctx.cos(x)
sol = ctx.dsolve(ode, yx, ics={y_fn(0): 1, yp.subs(x, 0): 0})
assert ctx.checkodesol(ode, sol, yx)  # Eq(y(x), (1/2)*x*sin(x) + cos(x))

# L1-tiled batch evaluation over NumPy arrays
vm = (ctx.sin(x) + 0.25 * y**2).compile([x, y])
xs = np.linspace(-1.0, 1.0, 100_000)
ys = np.linspace(0.0, 2.0, 100_000)
out = vm.eval_batch([xs, ys], parallel=True)
```

Full PEP 484/561 typing support is bundled in `python/rsym/__init__.pyi` and `py.typed` (verified 1-to-1 against runtime exports by `tests/oracle/test_stubs.py`).

### Rust (`crates/rsym`)

```rust
use rsym::prelude::*;

let ctx = Context::new();
let x = ctx.symbol("x");
let expr = ctx.parse("(x + 1)**3")?.expand()?;
let deriv = expr.diff(&x)?.factor()?;
assert_eq!(deriv.to_string(), "3*(x + 1)**2");
```

---

## Verified Benchmarks (Cold `Context`, Release Build)

All benchmarks construct a fresh `rsym.Context()` per iteration, clear SymPy's `@cacheit`, and verify mathematical correctness against SymPy 1.14 / `mpmath` / NumPy.

### Phase 1 Unified Suite ([`benches/bench_all.py`](benches/bench_all.py), single uncontended run — 18/18 PASS)

Environment: Python 3.12.16, SymPy 1.14.0, SymEngine 0.16.0, NumPy 2.6.0, `gnu` target (`sizeof(ExprNode)=24 B`, `sizeof(ExprMeta)=16 B`).

| Benchmark | `rsym` | Speedup / Reference | Status |
|---|---:|---:|:---:|
| B1 `parse_large` (41 KB) | 1.17 ms (33.6 MB/s) | **328.6× SE / 27,074× SP** | PASS |
| B2a `expand_poly` `(x+y+z+1)^20` | 1.42 ms | **6.66× SE / 725× SP** | PASS |
| B2b `expand_poly` `(x+y+z+w+1)^15` | 2.04 ms | **10.42× SE / 1,092× SP** | PASS |
| B3 `expand_noncomm` `(A+B+C)^8` | 12.47 ms | **251× SP** (SE comm-only) | PASS |
| B4 `diff_dag` `n=15` | 0.107 ms | **1.10× SE / SP TIMEOUT** | PASS |
| B4 `diff_dag` `n=50` | 0.340 ms | **2.52× SE / SP TIMEOUT** | PASS |
| B4 `diff_dag` `n=200` | 1.338 ms | **2.47× SE / SP TIMEOUT** | PASS |
| B5a `subs_large` numeric | 2.64 ms | **2.49× SE / 912× SP** | PASS |
| B5b `subs_large` symbolic | 20.68 ms | **1.68× SE / 302× SP** | PASS |
| B6-ZZ `mul` / `try_div_exact` (4-var) | 0.22 / 0.94 ms | **119.1× / 96.7× SP** (target ≥50×) | PASS |
| B6-QQ `mul` / `try_div_exact` (4-var) | 0.28 / 1.23 ms | **367.4× / 76.7× SP** (target ≥50×) | PASS |
| B7a `eval_batch` libm (`10^6` pts, 1T / 12T) | 511.5 / 168.5 ms (3.04×) | 1T: **2.20× NP / 1.12× SE-llvm**; 12T: **6.7× NP / 3.4× SE-llvm** | PASS |
| B7b `eval_batch` pure-arith SIMD (`10^6` pts, 1T / 12T) | 37.1 / 6.3 ms (5.88×) | 1T: **11.11× NP / 8.11× SE-llvm**; 12T: **65.3× NP / 47.7× SE-llvm** | PASS |
| B8 RSS `(x+y+z+w+1)^15` & GC-200 | +0.83 MB / GC +0.00 MB (`dnodes=0`) | SP +5.62 MB | PASS |

### Phase 2C–4C Summary (recorded per phase)

| Phase | Workload | `rsym` | Competitor | Speedup |
|---|---|---:|---:|---:|
| Phase 2C | `Cyclic-5` reduced Gröbner (`grevlex`) | — | SymPy `sp.groebner` | **307.9×** |
| Phase 2C | `Noon-3` / `Katsura-5` (`grevlex`) | — | SymPy `sp.groebner` | **124.7× / 89.3×** |
| Phase 3A | `6-DOF` Jacobian | — | SymPy `sp.Matrix` | **476×** |
| Phase 3A | `INV 8×8` symbolic matrix | 45 ms | SymPy `DomainMatrix(ZZ)` | **11×–367×** (suite range) |
| Phase 3B | `exp(sin(x))` series (`n=15` / `n=25`) | — / 0.205 ms | SymPy `rs_series` | **54×–244×** (suite range) |
| Phase 3B | 6 Gruntz 1996 killer limits | 34.7 ms | SymPy 1.14 | **75.3×** |
| Phase 3C | 3D Euler `R * R.T` Fu `trigsimp` | — | SymPy 1.14 | **241.6×** |
| Phase 4A | `CRootOf` `evalf(30)` | — | SymPy 1.14 | **43×** |
| Phase 4B | `1/(x^4 + 1)` real LRT integration | — | SymPy 1.14 | **97.7×** |
| Phase 4B | `1/(2 + cos(x))` on `[0, 2π]` | — | SymPy 1.14 | **163.4×** |
| Phase 4C | `1st linear y'+2xy=x*exp(-x^2)` | 0.548 ms | 630.790 ms (SymPy) | **1,150.4×** |
| Phase 4C | `1st exact (2xy+3x^2)+(x^2+2y)y'=0`\* | 2.398 ms | 946.438 ms (SymPy) | **394.7×** |
| Phase 4C | `2nd resonant + ICS y''+y=cos(x)` | 3.211 ms | 306.826 ms (SymPy) | **95.5×** |
| Phase 4C | `2nd VOP y''+y=tan(x)` | 6.645 ms | 875.440 ms (SymPy) | **131.7×** |
| Phase 4C | `Cauchy-Euler x^2y''-2xy'+2y=x^3` | 2.117 ms | 1,117.300 ms (SymPy) | **527.9×** |

\*SymPy's default `sp.dsolve` classifier hung >120s on this exact ODE; `hint="1st_exact"` was passed to SymPy for a fair measurement.

### Phase 5 Real-World End-to-End Benchmarks ([`benches/bench_realworld.py`](benches/bench_realworld.py))

#### #1 — DoS-Safe AI Math Verifier (`210` pairs + `5` adversarial payloads)
- **Throughput:** `rsym` = **21.53 ms** (**9,754 pairs/s**, **210/210** exact) vs SymPy 1.14 = **4,931.35 ms** (**43 pairs/s**, **208/210** — `sp.simplify` alone misses `sin(x)^6 + cos(x)^6 + 3*sin(x)^2*cos(x)^2 - 1 == 0`) → **229.0× faster**.
- **Adversarial containment (`Context(max_nodes=50_000, max_pool_entries=200_000)`):** **5/5 safely contained**:
  - `(x+y+z+1)**500`: `0.06 ms` (guarded unexpanded, `nodes=8`)
  - `(x+y+z+w+1)**40`: `18.92 ms` (`MemoryError: node budget exceeded`, down from 463 ms)
  - `(x+y+z+w+1)**100`: `15.09 ms` (`MemoryError: node budget exceeded`, prevented in `PolyZZ`)
  - 180-deep nested `sin(...)`: `4.21 ms` (iterative diff, no stack overflow)
  - `Cyclic-6` Gröbner (`max_steps=150, max_coeff_bits=4096`): `3.49 ms` (`MemoryError: polynomial work budget exceeded`)
  - `((x+y+z+w+1)**40 - (x-y+z+w+1)**40)/(2*y)`: `16.08 ms` (`MemoryError: polynomial work budget exceeded`, down from 1,101 ms)

#### #2 — 3-DOF Planar Robot Euler–Lagrange Dynamics (`100,000` trajectory points)
Accuracy vs SymPy + NumPy: `max_abs_err = 4.263e-14`, `M * M_inv` residual `= 1.110e-15`.

| Stage | `rsym` (1T) | `rsym` (MT) | SymPy + NumPy | MT Speedup |
|---|---:|---:|---:|---:|
| Symbolic + `simplify` + `M.inv()` | 69.46 ms | 80.06 ms | 63,532.51 ms | **793.6×** |
| Compile / `lambdify` | 0.07 ms | 0.15 ms | 709.71 ms | **4,602.6×** |
| 100K trajectory eval | 77.09 ms | 25.51 ms | 79.85 ms | **3.1×** |
| **End-to-end total** | **146.63 ms** | **105.73 ms** | **64,322.07 ms** | **608.4×** |

---

## v0.1 Limitations

`rsym` v0.1 intentionally focuses on a fast, verified symbolic core. The following are **not** yet implemented:

- **No PDEs, Laplace, or Fourier transforms.**
- **No Meijer-G or hypergeometric / special-function integration** (non-elementary integrals return unevaluated `Integral(...)` quickly).
- **`solveset` on periodic equations** (e.g., `sin(x) - 1/2 = 0` over `Reals`) raises `NotImplementedError` rather than returning an incomplete `FiniteSet`, because infinite `ImageSet` is not yet implemented (`solve` still returns principal roots).
- **`Matrix.eigenvals` / `eigenvects`** return exact eigenvalues for degree 1 and 2 characteristic factors only; irreducible degree ≥ 3 factors raise `NotImplementedError`.
- **Trigonometric identities inside `DomainMatrix`** (`sin(x)^2 + cos(x)^2 - 1`) are treated as independent generators during `det`/`inv`/`rref` until `.simplify()` is called.
- **Floating-point precision** is IEEE-754 `Float64` only (exact arbitrary precision is provided for `ZZ`, `QQ`, and `CRootOf.evalf(prec)`).

---

## Development & Verification

```bash
# Strict Rust lints & all unit + facade doc-tests
cargo clippy --workspace --exclude rsym-py --all-targets -- -D warnings
cargo test --workspace --exclude rsym-py

# Build & install Python extension in editable mode
maturin develop --release

# Fast default oracle + stub verification (< 60s)
pytest tests/oracle -q

# Heavy differential fuzzing against SymPy 1.14
RSYM_FUZZ_EXAMPLES=1000 pytest tests/oracle -q
```

## License

Repository: <https://github.com/MuhammadSadiyev/rsym>

Dual-licensed under `MIT OR Apache-2.0`.
