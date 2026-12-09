"""Isolated `.mojoc` consumer test suite for Option-A `perno_compute.mojoc` + `perno.mojoc`.

Designed to run from an isolated temporary directory with ONLY `-I <dir>`
pointing at `perno.mojoc` + `perno_compute.mojoc` (zero access to raw `.mojo`
source files), under both `mojo run` and `mojo build -O3` with `alloc_spy == 0`.
"""

from std.collections import List, MutSpan, Span
from std.ffi import OwnedDLHandle
from std.math import abs
from std.os import getenv
from std.testing import TestSuite, assert_equal, assert_true
from std.time import sleep

from perno import Duration, Runtime, RuntimeConfig
from perno.spi import Proactor, with_default_runtime
from perno_compute.introspect import (
    GraphStats,
    Tracing,
    graph_stats,
    rt_run_traced,
    to_dot,
    to_mermaid,
)
from perno_compute.pipeline import (
    InlineExecutor,
    fn_stage,
    group as pipe_group,
    named,
    spread,
)
from perno_compute.pipeline.compt import F as ComptF, Spread as ComptSpread
from perno_compute.simd import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    LinearSimd,
    ScaleSimd,
    par_span,
)


def _p_inc(x: Int) -> Int:
    return x + 1


def _p_dbl(x: Int) -> Int:
    return x * 2


def _p_sq(x: Int) -> Int:
    return x * x


def _p_add10(x: Int) -> Int:
    return x + 10


def _p_sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _p_sum_grouped(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] + v[0][1] + v[1]


def _run_optin_simd[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(spy_active, "alloc_spy required for SIMD span check")

    var n = 1023
    var inp = List[Float32](capacity=n)
    var out = List[Float64](capacity=n)
    var ip_buf = List[Float32](capacity=n)
    for i in range(n):
        var v = Float32((i % 31) - 15) * Float32(0.5)
        inp.append(v)
        out.append(0.0)
        ip_buf.append(v)

    var fused = (
        ScaleSimd[DType.float32](2.0)
        | BiasSimd[DType.float32](-1.0)
        | ClampSimd[DType.float32](-4.0, 10.0)
        | CastSimd[DType.float32, DType.float64]()
    )
    var ip_kernel = LinearSimd[DType.float32](2.0, 0.5)
    var stage_oop = par_span(fused, tile_size=256)
    var stage_ip = par_span(ip_kernel, tile_size=256)

    assert_true(rt.is_ready())
    var startup_spins = 0
    while (
        rt.liveness_report(Duration.secs(10)).min_tick_seq < UInt64(1)
        and startup_spins < 2000
    ):
        sleep(0.0005)
        startup_spins += 1
    assert_true(
        rt.liveness_report(Duration.secs(10)).min_tick_seq >= UInt64(1),
        "Runtime P-shards did not finish startup before alloc_spy check",
    )

    stage_oop.run_spans(rt, Span(inp), MutSpan(out))
    var idle_spins = 0
    while rt.global_idle_workers() < 2 and idle_spins < 1000:
        sleep(0.0005)
        idle_spins += 1
    if spy_active:
        var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
        for _ in range(20):
            reset_fn()
            sleep(0.001)
            if count_fn() == UInt64(0):
                break
        reset_fn()

    stage_oop.run_spans(rt, Span(inp), MutSpan(out))
    stage_ip.run_inplace(rt, MutSpan(ip_buf))

    if spy_active:
        var allocs = dl.get_function[UInt64]("perno_alloc_spy_count")()
        if allocs != UInt64(0) and dl.check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"perno_compute.simd par_span via .mojoc allocated"
                t" {allocs} times!"
            ),
        )

    for i in range(n):
        var y = inp[i] * Float32(2.0) - Float32(1.0)
        if y < Float32(-4.0):
            y = Float32(-4.0)
        if y > Float32(10.0):
            y = Float32(10.0)
        assert_true(abs(out[i] - Float64(y)) <= Float64(1e-5))
        assert_true(
            abs(ip_buf[i] - (inp[i] * Float32(2.0) + Float32(0.5)))
            <= Float32(1e-5)
        )
    return n


def test_mojoc_compute_simd() raises:
    """Verify Option-A `perno_compute.simd` (`FusedSimd` + `par_span`) via `.mojoc` with `alloc_spy == 0`.
    """
    assert_equal(
        with_default_runtime[Int, _run_optin_simd](
            RuntimeConfig(num_p_shards=2, num_e_workers=0)
        ),
        1023,
    )


def _run_optin_pipeline[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    comptime cpipe = (
        ComptF[_p_inc]
        | (ComptF[_p_dbl] & ComptF[_p_sq] & ComptF[_p_add10])
        | ComptSpread[_p_sum3]
    )
    comptime CT_VAL = cpipe.comptime_run[3]

    var s_in = named["prep"](fn_stage(_p_inc))
    var s_a = named["dbl"](fn_stage(_p_dbl))
    var s_b = named["sq"](fn_stage(_p_sq))
    var s_c = named["add10"](fn_stage(_p_add10))
    var s_out = named["sum3"](spread(_p_sum3))
    var dag = s_in | (s_a & s_b & s_c) | s_out

    var g_inner = s_a & s_b
    var grouped_dag = (
        s_in | (pipe_group(g_inner) & s_c) | fn_stage(_p_sum_grouped)
    )

    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(spy_active, "alloc_spy required for pipeline check")

    assert_true(rt.is_ready())
    var startup_spins = 0
    while (
        rt.liveness_report(Duration.secs(10)).min_tick_seq < UInt64(1)
        and startup_spins < 2000
    ):
        sleep(0.0005)
        startup_spins += 1
    assert_true(
        rt.liveness_report(Duration.secs(10)).min_tick_seq >= UInt64(1),
        "Runtime P-shards did not finish startup before alloc_spy check",
    )

    assert_equal(dag.run(rt, 3), 38)
    assert_equal(cpipe.run(rt, 3), CT_VAL)
    assert_equal(grouped_dag.run(rt, 3), 38)

    var idle_spins = 0
    while rt.global_idle_workers() < 2 and idle_spins < 1000:
        sleep(0.0005)
        idle_spins += 1

    if spy_active:
        var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
        for _ in range(20):
            reset_fn()
            sleep(0.001)
            if count_fn() == UInt64(0):
                break
        reset_fn()
    var acc = 0
    for _ in range(64):
        acc += dag.run(rt, 3)
        acc += grouped_dag.run(rt, 3)
        acc += cpipe.run(rt, 3)
    assert_equal(acc, 64 * 3 * 38)
    if spy_active:
        var allocs = dl.get_function[UInt64]("perno_alloc_spy_count")()
        if allocs != UInt64(0) and dl.check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"perno_compute.pipeline via .mojoc allocated {allocs} times!"
            ),
        )

    var traced = rt_run_traced(rt, dag, 3)
    assert_equal(traced[0], 38)
    ref rep = traced[1]
    assert_equal(rep.span_count(), 5)
    assert_equal(String(rep.spans[0].stage), "prep")
    assert_equal(String(rep.spans[4].stage), "sum3")
    assert_true("PipelineTrace(spans=5" in rep.format_trace())
    return acc


def test_mojoc_compute_pipeline_introspect_and_tracing() raises:
    """Verify Option-A `perno_compute.pipeline` + `perno_compute.introspect` via `.mojoc` with `alloc_spy == 0`.
    """
    comptime assert not InlineExecutor.IS_TRACING
    comptime assert Tracing[InlineExecutor].IS_TRACING

    comptime cpipe = (
        ComptF[_p_inc]
        | (ComptF[_p_dbl] & ComptF[_p_sq] & ComptF[_p_add10])
        | ComptSpread[_p_sum3]
    )
    comptime CT_VAL = cpipe.comptime_run[3]
    comptime assert CT_VAL == 38
    assert_equal(CT_VAL, 38)

    var s_in = named["prep"](fn_stage(_p_inc))
    var s_a = named["dbl"](fn_stage(_p_dbl))
    var s_b = named["sq"](fn_stage(_p_sq))
    var s_c = named["add10"](fn_stage(_p_add10))
    var s_out = named["sum3"](spread(_p_sum3))
    var dag = s_in | (s_a & s_b & s_c) | s_out

    assert_equal(graph_stats(dag), GraphStats(5, 3, 3, 0))
    var mmd = to_mermaid(dag)
    assert_true("flowchart LR" in mmd)
    assert_true("prep" in mmd and "sum3" in mmd)
    var dot = to_dot(dag)
    assert_true("digraph PernoPipeline {" in dot)

    var g_inner = s_a & s_b
    var grouped_dag = (
        s_in | (pipe_group(g_inner) & s_c) | fn_stage(_p_sum_grouped)
    )
    assert_equal(graph_stats(grouped_dag), GraphStats(5, 3, 3, 1))
    assert_true("subgraph g0" in to_mermaid(grouped_dag))

    assert_equal(
        with_default_runtime[Int, _run_optin_pipeline](
            RuntimeConfig(num_p_shards=2, num_e_workers=0)
        ),
        64 * 3 * 38,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
