"""Week 4 Oracle & Torture Tests: L1-Tiled Chunked VM (B7) and Safepoint Arena::gc (B8)."""

from __future__ import annotations

import gc
import os
import sys

import numpy as np
import pytest
import rsym
import sympy as sp


def get_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("psapi")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        assert ok, "GetProcessMemoryInfo failed"
        return pmc.WorkingSetSize / (1024 * 1024)

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", encoding="ascii") as f:
                parts = f.read().split()
            return (int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)
        except OSError:
            pass

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        # macOS reports ru_maxrss in bytes.
        return rss / (1024 * 1024)
    return rss / 1024.0


def test_compiled_expr_matches_sympy_numpy():
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    expr = (
        ctx.sin(x**2 - y)
        + ctx.cos(x * y)
        + ctx.exp(-0.2 * y)
        + ctx.log(x + 2.0)
        + ctx.sqrt(x + 1.5)
        + ctx.atan2(y, x + 2.0)
        + ctx.Min(x, y)
        + ctx.Max(x**3, y**(-2))
        + (x + 1.1) ** 0.7
    )
    compiled = expr.compile([x, y])

    sx, sy = sp.symbols("x y")
    sp_expr = expr.to_sympy(evaluate=False)
    ref_fn = sp.lambdify((sx, sy), sp_expr, modules=["numpy"])

    xs = np.linspace(0.5, 2.5, 10_003, dtype=np.float64)
    ys = np.linspace(0.4, 2.1, 10_003, dtype=np.float64)
    ref = np.asarray(ref_fn(xs, ys), dtype=np.float64)

    out_1t = compiled.eval_batch([xs, ys], parallel=False)
    out_par = compiled.eval_batch([xs, ys], parallel=True)
    assert out_1t.dtype == np.float64
    assert out_par.dtype == np.float64
    assert np.max(np.abs(out_1t - ref)) <= 1e-12
    assert np.max(np.abs(out_par - ref)) <= 1e-12
    assert abs(compiled.eval(float(xs[7]), float(ys[7])) - float(ref[7])) <= 1e-12

    # Non-contiguous slice, float32, Python list, empty array
    out_strided = compiled.eval_batch([xs[::2], ys[::2]], parallel=True)
    assert np.max(np.abs(out_strided - ref[::2])) <= 1e-12

    out_f32 = compiled.eval_batch([xs[:128].astype(np.float32), ys[:128].astype(np.float32)])
    ref_f32 = np.asarray(ref_fn(xs[:128].astype(np.float32).astype(np.float64), ys[:128].astype(np.float32).astype(np.float64)))
    assert np.max(np.abs(out_f32 - ref_f32)) <= 1e-12

    out_list = compiled.eval_batch([xs[:10].tolist(), ys[:10].tolist()])
    assert np.max(np.abs(out_list - ref[:10])) <= 1e-12

    out_empty = compiled.eval_batch([np.array([], dtype=np.float64), np.array([], dtype=np.float64)])
    assert out_empty.shape == (0,)


def test_eval_batch_array_interface_safety_fallbacks():
    """Verify every UB guard in `try_array_interface_f64` falls back cleanly."""
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    vm = (ctx.sin(x) + 2.0 * y).compile([x, y])

    xs = np.linspace(-1.0, 1.0, 64, dtype=np.float64)
    ys = np.linspace(0.5, 2.5, 64, dtype=np.float64)
    ref = np.sin(xs) + 2.0 * ys

    # 1. Empty arrays (len == 0) must never pass null/dangling pointers to from_raw_parts.
    empty = np.array([], dtype=np.float64)
    out_empty = vm.eval_batch([empty, empty], parallel=False)
    assert out_empty.shape == (0,) and out_empty.dtype == np.float64

    # 2. Unaligned buffer (offset=1 byte -> ptr % 8 != 0) must fall back cleanly.
    xs_unaligned = np.frombuffer(b"x" + xs.tobytes(), dtype=np.float64, offset=1)
    ys_unaligned = np.frombuffer(b"y" + ys.tobytes(), dtype=np.float64, offset=1)
    assert xs_unaligned.__array_interface__["data"][0] % 8 != 0
    assert ys_unaligned.__array_interface__["data"][0] % 8 != 0
    out_unaligned = vm.eval_batch([xs_unaligned, ys_unaligned], parallel=True)
    assert np.allclose(out_unaligned, ref, atol=1e-12, rtol=1e-12)

    # 3. Non-native endian (>f8 on LE, <f8 on BE) must fall back cleanly.
    non_native = ">f8" if sys.byteorder == "little" else "<f8"
    xs_swap = xs.astype(non_native)
    ys_swap = ys.astype(non_native)
    out_swap = vm.eval_batch([xs_swap, ys_swap], parallel=False)
    assert np.allclose(out_swap, ref, atol=1e-12, rtol=1e-12)

    # 4. Negative stride and zero stride (broadcast) must fall back cleanly.
    out_rev = vm.eval_batch([xs[::-1], ys[::-1]], parallel=True)
    assert np.allclose(out_rev, ref[::-1], atol=1e-12, rtol=1e-12)

    y_zero_stride = np.broadcast_to(np.array([1.25], dtype=np.float64), (64,))
    assert y_zero_stride.strides == (0,)
    out_bcast = vm.eval_batch([xs, y_zero_stride], parallel=False)
    assert np.allclose(out_bcast, np.sin(xs) + 2.5, atol=1e-12, rtol=1e-12)

    # 5. Masked arrays: both np.ma.array and a sentinel wrapper with an unmapped pointer.
    ma_x = np.ma.array(xs, mask=np.zeros(64, dtype=bool))
    ma_y = np.ma.array(ys, mask=np.zeros(64, dtype=bool))
    out_ma = vm.eval_batch([ma_x, ma_y], parallel=False)
    assert np.allclose(out_ma, ref, atol=1e-12, rtol=1e-12)

    class MaskedSentinel:
        """Exposes an invalid `data` pointer together with a non-None `mask`."""

        def __init__(self, backing: np.ndarray) -> None:
            self._backing = backing

        @property
        def __array_interface__(self) -> dict:
            return {
                "shape": self._backing.shape,
                "typestr": "<f8" if sys.byteorder == "little" else ">f8",
                "strides": (8,),
                "data": (0xDEADBEE8, True),
                "mask": True,
                "version": 3,
            }

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._backing, dtype=dtype)

    out_sentinel = vm.eval_batch([MaskedSentinel(xs), MaskedSentinel(ys)], parallel=False)
    assert np.allclose(out_sentinel, ref, atol=1e-12, rtol=1e-12)


def test_compiled_expr_200_op_dag_register_reuse_and_errors():
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    z = ctx.symbol("z")
    f = x + 0.1 * y
    for _ in range(70):
        f = ctx.sin(f) + 0.1 * f**2

    compiled = f.compile([x, y])
    assert compiled.num_regs() <= 16, f"expected <= 16 tile regs, got {compiled.num_regs()}"

    xs = np.linspace(-0.2, 0.2, 5000, dtype=np.float64)
    ys = np.linspace(0.3, -0.1, 5000, dtype=np.float64)
    ref = xs + 0.1 * ys
    for _ in range(70):
        ref = np.sin(ref) + 0.1 * ref**2

    got = compiled.eval_batch([xs, ys], parallel=True)
    max_abs = float(np.max(np.abs(got - ref)))
    max_rel = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)))
    assert max(max_abs, max_rel) <= 1e-12

    # Unbound symbol & mismatched lengths
    with pytest.raises(ValueError):
        (x + z).compile([x, y])
    with pytest.raises(ValueError):
        compiled.eval_batch([xs[:10], ys[:20]])


def test_gc_torture_200_iterations_flat_pools_rss_and_cache_hit():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    z = ctx.symbol("z")

    big_i = ctx.int(10**40 + 123)
    big_r = ctx.from_sympy(sp.Rational(10**40 + 7, 13))
    surviving = big_i + big_r + ctx.sin(x) + x * y**2 + ctx.Min(x, y, z)
    surviving_str = str(surviving)
    surviving.verify_invariants()

    p_surv_zz = ctx.poly((1 + x + y) ** 3, [x, y], domain="ZZ", order="grevlex")
    p_surv_qq = ctx.poly(ctx.rat(1, 3) * (1 + x + y) ** 2, [x, y], domain="QQ", order="grevlex")
    p_zz_expected = p_surv_zz * p_surv_zz

    baseline_nodes = None
    baseline_pools = None
    baseline_big = None
    rss_warmup = None

    for i in range(200):
        tmp = ((x + y + z + 1) ** 12).expand()
        del tmp
        if i in (10, 199):
            gc.collect()
        ctx.gc()

        if i == 10:
            baseline_nodes = ctx.node_count()
            baseline_pools = ctx.pool_lens()
            baseline_big = ctx.big_pool_lens()
            rss_warmup = get_rss_mb()

    assert ctx.node_count() == baseline_nodes
    assert ctx.pool_lens() == baseline_pools
    assert ctx.big_pool_lens() == baseline_big
    rss_after = get_rss_mb()
    assert rss_after - rss_warmup < 5.0, f"RSS grew by {rss_after - rss_warmup:.2f} MB during GC torture"

    # Surviving Expr invariants + string + O(1) hash-consing cache hit!
    surviving.verify_invariants()
    assert str(surviving) == surviving_str
    id_before = surviving.expr_id()
    nodes_before = ctx.node_count()
    # Direct reconstruction hits O(1) hash-consing cache (`expr_id` identical).
    # Note: Python's left-fold `+` creates temporary partial-sum nodes, which the
    # next safepoint GC immediately collects back to `nodes_before`.
    rebuilt = ctx.int(10**40 + 123) + ctx.from_sympy(sp.Rational(10**40 + 7, 13)) + ctx.sin(x) + x * y**2 + ctx.Min(x, y, z)
    assert rebuilt.expr_id() == id_before
    # Rebuilding a 2-term subexpression directly creates ZERO new nodes or pool entries!
    sx = ctx.sin(x)
    xy2 = x * y**2
    pair = sx + xy2
    n_pair = ctx.node_count()
    p_pair = ctx.pool_lens()
    pair2 = ctx.sin(x) + x * y**2
    assert pair2.expr_id() == pair.expr_id()
    assert ctx.node_count() == n_pair
    assert ctx.pool_lens() == p_pair
    del pair, pair2, sx, xy2, rebuilt
    gc.collect()
    ctx.gc()
    assert ctx.node_count() == nodes_before

    # Surviving Polys remain valid across all 200 GCs!
    assert (p_surv_zz * p_surv_zz) == p_zz_expected
    p_surv_zz.as_expr().verify_invariants()
    p_surv_qq.as_expr().verify_invariants()


def test_auto_gc_threshold_top_level_safepoint():
    ctx = rsym.Context(gc_threshold=2000)
    x, y, z = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")
    for _ in range(10):
        tmp = ((x + y + z + 1) ** 12).expand()
        del tmp
        gc.collect()
    ctx.gc()
    assert ctx.node_count() < 50
    assert ctx.pool_lens() == (0, 0, 0)
