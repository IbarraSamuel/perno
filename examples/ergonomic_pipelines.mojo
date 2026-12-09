"""End-to-end showcase of Perno's Mostra-inspired ergonomics & hybrid slab stats.

Demonstrates:
  1. Compute DAG pipelines (`|` / flat `&` / `.grouped()`, type-inferred `stage(f)`
     capturing closures, single front-door `rt[].compute(...)`, `comptime_run` +
     `comptime assert`, and zero-cost `Tracing` + `format_trace()`).
  2. Fallible & `StopToken`-cancellable compute pipelines (`try_stage`, `as_try`,
     `rt_try_run`) with typed `IoError` propagation.
  3. Static graph introspection (`GraphStats` and `to_mermaid()`).
  4. Layer-0 P2300 `|` / `&` / `sender_group` sender composition.
  5. Perno-native resilience (`retry`, `fallback`, `timeout`, `hedged_race`)
     running deterministically over virtual time under `SimProactor` DST.
  6. Hardware-FMA register-fused `FusedSimd` (`ScaleSimd | BiasSimd | ClampSimd | CastSimd`)
     + `par_span` on `Runtime`.
  7. Hybrid `StatsSlabAllocator` alongside zero-overhead `SlabAllocator[False]`
     in the same program without `-D PERNO_SLAB_STATS=1`.
"""

from std.collections import List, MutSpan, Span
from std.math import abs
from std.memory import MutOpaquePointer
from std.testing import assert_equal, assert_false, assert_true

from perno.core.algebra import sender_group, then
from perno.core.combinators import Just
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.mem import SlabAllocator, StatsSlabAllocator
from perno.proactor.sim import SimProactor
from perno.proactor.traits import ProactorConfig
from perno.resilience import (
    RetryPolicy,
    fallback,
    hedged_race,
    retry,
    sleep_stoppable,
    timeout,
)
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno_compute.introspect import GraphStats, graph_stats, to_mermaid
from perno_compute.pipeline import (
    as_try,
    fn_stage,
    named,
    rt_run_traced,
    rt_try_run,
    spread,
    stage,
    try_stage,
)
from perno_compute.pipeline.compt import F, Spread as ComptSpread
from perno_compute.simd import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    ScaleSimd,
    par_span,
)


# ===-----------------------------------------------------------------------===#
# Pure Helper Functions
# ===-----------------------------------------------------------------------===#


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _add10(x: Int) -> Int:
    return x + 10


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _combine_grouped(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def _l0_add1(var x: Int) -> Int:
    return x + 1


def _l0_combine(var v: Tuple[Int, Int, Tuple[Int, Int]]) -> Int:
    return v[0] + v[1] + v[2][0] * v[2][1]


def _try_require_positive(x: Int) raises IoError -> Int:
    if x <= 0:
        raise IoError.INVAL
    return x * 2


def _try_add7(x: Int) raises IoError -> Int:
    return x + 7


def main() raises:
    # -------------------------------------------------------------------------
    # 1 & 5. Compute DAG (`|` / flat `&` / `group`, `comptime_run`, Tracing,
    #        `GraphStats` & `to_mermaid()`)
    # -------------------------------------------------------------------------
    comptime cpipe = (
        F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | ComptSpread[_sum3]
    )
    comptime CT_VAL = cpipe.comptime_run[4]
    # 4 -> 5 -> (10, 25, 15) -> 50
    comptime assert CT_VAL == 50

    var scale = 3

    def _mul_scale(x: Int) {imm scale} -> Int:
        return x * scale

    var s_in = named["ingest"](fn_stage(_inc))
    var s_a = named["double"](fn_stage(_dbl))
    var s_b = named["square"](fn_stage(_sq))
    var s_c = named["scale"](stage(_mul_scale))
    var s_merge = named["merge"](spread(_sum3))
    var dag = s_in | (s_a & s_b & s_c) | s_merge

    var g_inner = s_a & s_b
    var grouped_dag = (g_inner.grouped() & s_c) | named["pack"](
        fn_stage(_combine_grouped)
    )
    var try_dag = try_stage(_try_require_positive) | (
        as_try(fn_stage(_inc)) & try_stage(_try_add7)
    )

    var stats = graph_stats(dag)
    assert_equal(stats, GraphStats(5, 3, 3, 0))
    var mermaid = to_mermaid(dag)
    assert_true("flowchart LR" in mermaid)
    assert_true("ingest" in mermaid)
    assert_true("merge" in mermaid)

    var dag_val: Int
    var grp_val: Int
    var ct_rt_val: Int
    var trace_text: String

    # -------------------------------------------------------------------------
    # 2 & 4. Single-Runtime Execution: Compute DAGs, Layer-0 Senders & FusedSimd
    # -------------------------------------------------------------------------
    comptime SIMD_N = 16_385  # odd tail length exercising vectorized + tail path
    var simd_in = List[Float32](capacity=SIMD_N)
    var simd_out = List[Float64](capacity=SIMD_N)
    for i in range(SIMD_N):
        simd_in.append(Float32((i % 101) - 50) * Float32(0.25))
        simd_out.append(0.0)

    var simd_kernel = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | CastSimd[DType.float32, DType.float64]()
    )
    var simd_stage = par_span(simd_kernel)

    var l0_result: Int
    var try_ok: Tuple[Int, Int]
    var try_saw_inval = False
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        # Single front-door `rt[].compute(...)` for the entire compute DAG
        dag_val = dag.run(rt[], 4)  # 5 -> (10, 25, 15) -> 50
        grp_val = grouped_dag.run(
            rt[], 4
        )  # ((8, 16), 12) -> 8*100+16*10+12=972
        ct_rt_val = cpipe.run(rt[], 4)

        # Fallible compute pipeline (`try_stage` + `as_try` + `rt_try_run`)
        try_ok = rt_try_run(rt[], try_dag, 5)  # 5 -> 10 -> (11, 17)
        try:
            _ = rt_try_run(rt[], try_dag, -3)
        except err:
            try_saw_inval = err == IoError.INVAL

        var traced = rt_run_traced(rt[], dag, 4)
        assert_equal(traced[0], 50)
        assert_equal(traced[1].span_count(), 5)
        trace_text = traced[1].format_trace()

        # Layer-0 zero-allocation P2300 `|` / flat `&` / `sender_group` sender pipeline
        var l0_sender = (Just(10) | then(_l0_add1)) & Just(20) & sender_group(
            Just(3) & Just(4)
        ) | then(_l0_combine)
        l0_result = rt[].block_on(l0_sender^)

        # Register-fused `FusedSimd` + cache-tiled `par_span` on Runtime
        simd_stage.run_spans(rt[], Span(simd_in), MutSpan(simd_out))

    assert_equal(dag_val, 50)
    assert_equal(grp_val, 972)
    assert_equal(ct_rt_val, CT_VAL)
    assert_equal(try_ok[0], 11)
    assert_equal(try_ok[1], 17)
    assert_true(try_saw_inval)
    assert_equal(l0_result, 11 + 20 + 3 * 4)

    for i in range(SIMD_N):
        var y = simd_in[i] * Float32(2.5) + Float32(-3.0)
        if y < Float32(-5.0):
            y = Float32(-5.0)
        elif y > Float32(20.0):
            y = Float32(20.0)
        assert_true(abs(simd_out[i] - Float64(y)) < 1e-5)

    # -------------------------------------------------------------------------
    # 3. Deterministic Resilience under `SimProactor` Virtual-Time DST
    # -------------------------------------------------------------------------
    var sim_shard = CoreShard[SimProactor](
        shard_id=UInt16(0), config=ProactorConfig(seed=UInt64(2026))
    )
    var sim_exec = FiberExecutor(sim_shard)

    def _run_resilience(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, Int, Int]:
        # 3a. Exponential backoff retry (succeeds on attempt 3)
        var attempts = 0

        def _flaky(
            mut sio: FiberIo[SimProactor], attempt: Int, tok: StopToken
        ) raises IoError {mut attempts} -> Int:
            attempts += 1
            if attempt < 2:
                raise IoError.CONNREFUSED
            return 100 + attempt

        var r_val = retry(
            io,
            RetryPolicy.exponential(
                max_attempts=4,
                initial_backoff=Duration.ms(10),
                backoff_multiplier=2.0,
                max_backoff=Duration.ms(50),
            ),
            _flaky,
        )
        assert_equal(attempts, 3)

        # 3b. Timeout cancelling a 30s wait in 20ms virtual time + fallback
        def _slow_with_tmo(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            def _hang(
                mut iio: FiberIo[SimProactor], itok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(iio, Duration.secs(30), itok)
                return 1

            return timeout(sio, Duration.ms(20), _hang, tok)

        def _cached(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            return 777

        var fb_val = fallback(io, _slow_with_tmo, _cached)

        # 3c. Hedged race: backup fires at 15ms, wins in 5ms, cancels 30s primary
        var primary_canceled = False

        def _slow_primary(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError {mut primary_canceled} -> Int:
            try:
                sleep_stoppable(sio, Duration.secs(30), tok)
                return 1
            except err:
                if err == IoError.STOPPED:
                    primary_canceled = True
                raise err

        def _fast_backup(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(sio, Duration.ms(5), tok)
            return 888

        var hr_val = hedged_race(
            io, _slow_primary, _fast_backup, Duration.ms(15)
        )
        assert_true(primary_canceled)
        return (r_val, fb_val, hr_val)

    var res_out = sim_exec.run_fiber(_run_resilience)
    assert_equal(res_out[0], 102)
    assert_equal(res_out[1], 777)
    assert_equal(res_out[2], 888)
    var virtual_ms = sim_shard.proactor_ref().virtual_now_ns // UInt64(
        1_000_000
    )
    assert_true(virtual_ms >= UInt64(60) and virtual_ms < UInt64(1000))

    # -------------------------------------------------------------------------
    # 6. Hybrid `StatsSlabAllocator` + Zero-Overhead `SlabAllocator[False]`
    # -------------------------------------------------------------------------
    var fast_slab = SlabAllocator[False](UInt16(0))
    var stats_slab = StatsSlabAllocator(UInt16(1))
    var fast_ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=16)
    var stats_ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=16)
    for _ in range(16):
        guard case .some(fp) = fast_slab.alloc_class(0) else:
            raise Error("fast_slab alloc failed")
        guard case .some(sp) = stats_slab.alloc_class(0) else:
            raise Error("stats_slab alloc failed")
        fast_ptrs.append(fp)
        stats_ptrs.append(sp)

    assert_equal(fast_slab.local_allocs(), 0)
    assert_equal(stats_slab.local_allocs(), 16)

    for i in range(16):
        fast_slab.free_class(0, fast_ptrs[i])
        stats_slab.free_class(0, stats_ptrs[i])

    assert_equal(fast_slab.local_frees(), 0)
    assert_equal(stats_slab.local_frees(), 16)
    assert_false(stats_slab.segment_count() == 0)

    print("ergonomic_pipelines OK:")
    print(
        "  compute_dag=",
        dag_val,
        "grouped=",
        grp_val,
        "comptime=",
        CT_VAL,
        "try_dag=(",
        try_ok[0],
        ",",
        try_ok[1],
        ", inval_caught=",
        try_saw_inval,
        ")",
    )
    print("  l0_sender=", l0_result, "simd_n=", SIMD_N)
    print(
        "  sim_resilience=(retry=",
        res_out[0],
        ", fallback=",
        res_out[1],
        ", hedged=",
        res_out[2],
        ", virtual_ms=",
        virtual_ms,
        ")",
    )
    print(
        "  slab_stats(allocs=",
        stats_slab.local_allocs(),
        ", frees=",
        stats_slab.local_frees(),
        ")",
    )
    print("  graph_stats=", stats)
    print("  mermaid:\n", mermaid)
    print("  trace:\n", trace_text)
