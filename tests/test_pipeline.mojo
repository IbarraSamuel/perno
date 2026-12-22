"""Comprehensive unit & integration tests for `perno.pipeline` and `perno.introspect`."""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.sys import CompilationTarget, inlined_assembly
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno.core.algebra import then, with_stop_token
from perno.core.combinators import Just
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import WorkerHandle
from perno.core.stop import StopSource, StopToken
from perno.mem.clock import CalibratedClock
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.sys.arch import cpu_relax

from perno_compute.introspect import (
    GraphStats,
    TraceReport,
    TraceSpan,
    Tracing,
    TracingExecutor,
    graph_stats,
    rt_run_traced,
    to_dot,
    to_mermaid,
    tracing,
)
from perno_compute.pipeline import (
    CancellableExecutor,
    ClosureStage,
    ComposableTryStage,
    Fn,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
    TryMapReduce,
    TryParallel,
    TryReduce,
    UnitFn,
    as_try,
    branch,
    cancellable,
    fn_stage,
    group,
    identity,
    map_reduce_stage,
    map_stage,
    named,
    on_compute,
    owned,
    owned_group,
    owned_stage,
    pipeline_sender,
    reduce_stage,
    rt_run,
    rt_try_run,
    run,
    run_cancellable,
    run_inline,
    run_with,
    select,
    spread,
    stage,
    try_map_cancellable,
    try_map_reduce_stage,
    try_map_stage,
    try_pipeline_sender,
    try_reduce_stage,
    try_stage,
    zip_stages,
)
from perno_compute.pipeline.compt import (
    F,
    Id as ComptId,
    Spread as ComptSpread,
    Unit as ComptUnit,
    group as compt_group,
)
from perno.sched.heartbeat import ComputeCtx, ComputeWorkerSlot
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from support.alloc_spy_guard import assert_alloc_spy_required


# ===-----------------------------------------------------------------------===#
# Pure Test Functions
# ===-----------------------------------------------------------------------===#


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _cube(x: Int) -> Int:
    return x * x * x


def _neg(x: Int) -> Int:
    return -x


def _add10(x: Int) -> Int:
    return x + 10


def _is_even(x: Int) -> Bool:
    return x % 2 == 0


def _add2(a: Int, b: Int) -> Int:
    return a + b


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _sum4(a: Int, b: Int, c: Int, d: Int) -> Int:
    return a + b + c + d


def _sum_tuple2(v: Tuple[Int, Int]) -> Int:
    return v[0] + v[1]


def _sum_tuple3(v: Tuple[Int, Int, Int]) -> Int:
    return v[0] + v[1] + v[2]


def _sum_grouped_left(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def _sum_grouped_both(v: Tuple[Tuple[Int, Int], Tuple[Int, Int]]) -> Int:
    return v[0][0] + v[0][1] + v[1][0] + v[1][1]


def _to_str(x: Int) -> String:
    return String("v=", x)


def _str_len(s: String) -> Int:
    return s.byte_length()


def _noop_unit():
    pass


def _heavy_work(x: Int) -> Int:
    var acc = x
    for i in range(2000):
        acc = (acc * 1103515245 + 12345 + i) & 0x7FFFFFFF
    return acc


def _make_owned_factory(factor: Int, offset: Int) -> Tuple[Int, Int]:
    var s1 = Fn(_inc)
    var s2 = Fn(_dbl)
    var s3 = Fn(_sq)

    def _scale(x: Int) {imm factor} -> Int:
        return x * factor

    def _shift(x: Int) {imm offset} -> Int:
        return x + offset

    # Build value-owning pipeline and execute it
    var pipe = (
        owned(Fn(_inc))
        | (owned(Fn(_dbl)) & owned(Fn(_sq)) & owned(Fn(_add10)))
        | owned(spread(_sum3))
    )
    var r1 = pipe(5)
    # 5 -> 6 -> (12, 36, 16) -> 64

    var gpipe = (
        owned_group(owned(Fn(_inc)) & owned(Fn(_dbl)))
        & owned_group(owned(Fn(_sq)) & owned(Fn(_neg)))
    ) | owned(Fn(_sum_grouped_both))
    var r2 = gpipe(4)
    # (5, 8) + (16, -4) = 25

    _ = s1
    _ = s2
    _ = s3
    _ = _scale
    _ = _shift
    return (r1, r2)


# ===-----------------------------------------------------------------------===#
# 1. Runtime `|`, Associative Flat `&`, and `group(...)`
# ===-----------------------------------------------------------------------===#


def test_runtime_seq_flat_par_and_group() raises:
    var s_inc = fn_stage(_inc)
    var s_dbl = fn_stage(_dbl)
    var s_sq = fn_stage(_sq)
    var s_add10 = fn_stage(_add10)
    var s_sum3 = spread(_sum3)
    var s_sum4 = spread(_sum4)

    # Sequential `|`
    var seq = s_inc | s_dbl | s_sq
    assert_equal(seq(3), 64)  # ((3+1)*2)^2 = 64

    # Associative flat `&`: left-nested (a & b) & c produces flat 3-tuple
    var flat3_l = (s_inc & s_dbl) & s_sq
    var out3_l = flat3_l(4)
    comptime assert type_of(out3_l) == Tuple[Int, Int, Int]
    assert_equal(out3_l[0], 5)
    assert_equal(out3_l[1], 8)
    assert_equal(out3_l[2], 16)

    # Associative flat `&`: right-nested a & (b & c) produces flat 3-tuple
    var flat3_r = s_inc & (s_dbl & s_sq)
    var out3_r = flat3_r(4)
    comptime assert type_of(out3_r) == Tuple[Int, Int, Int]
    assert_equal(out3_r[0], 5)
    assert_equal(out3_r[1], 8)
    assert_equal(out3_r[2], 16)

    # Associative flat `&`: (a & b) & (c & d) produces flat 4-tuple
    var flat4 = (s_inc & s_dbl) & (s_sq & s_add10)
    var out4 = flat4(3)
    comptime assert type_of(out4) == Tuple[Int, Int, Int, Int]
    assert_equal(out4[0], 4)
    assert_equal(out4[1], 6)
    assert_equal(out4[2], 9)
    assert_equal(out4[3], 13)

    # Flat fan-out piped into `spread`
    var diamond3 = s_inc | (s_dbl & s_sq & s_add10) | s_sum3
    assert_equal(diamond3(4), 10 + 25 + 15)  # 5 -> (10, 25, 15) -> 50

    var diamond4 = flat4 | s_sum4
    assert_equal(diamond4(3), 4 + 6 + 9 + 13)

    # Explicit `group(...)` preserves nested tuples
    var ab = s_inc & s_dbl
    var cd = s_sq & s_add10
    var g_left = group(ab) & s_sq
    var out_gl = g_left(3)
    comptime assert type_of(out_gl) == Tuple[Tuple[Int, Int], Int]
    assert_equal(out_gl[0][0], 4)
    assert_equal(out_gl[0][1], 6)
    assert_equal(out_gl[1], 9)

    var g_both = group(ab) & group(cd)
    var out_gb = g_both(3)
    comptime assert type_of(out_gb) == Tuple[Tuple[Int, Int], Tuple[Int, Int]]
    assert_equal(out_gb[0][0], 4)
    assert_equal(out_gb[0][1], 6)
    assert_equal(out_gb[1][0], 9)
    assert_equal(out_gb[1][1], 13)

    # UnitFn
    var u = UnitFn(_noop_unit)
    var u2 = u | u
    _ = u2(None)

    # Named stages preserve behavior
    var n1 = named["inc"](s_inc)
    var n2 = named["dbl"](s_dbl)
    var npipe = n1 | n2
    assert_equal(npipe(10), 22)


# ===-----------------------------------------------------------------------===#
# 2. Capturing Closures & Value-Owning Pipelines
# ===-----------------------------------------------------------------------===#


def test_closures_and_owned_pipelines() raises:
    var mul_factor = 7
    var bias = 3
    var bonus = 100

    def _mul(x: Int) {imm mul_factor} -> Int:
        return x * mul_factor

    def _add_bias(x: Int) {imm bias} -> Int:
        return x + bias

    def _add_bonus(x: Int) {imm bonus} -> Int:
        return x + bonus

    var c_mul = stage[Int, Int](_mul)
    var c_bias = stage[Int, Int](_add_bias)
    var c_bonus = stage[Int, Int](_add_bonus)
    var s_sum3 = spread(_sum3)

    var pipe = c_bias | (c_mul & c_bonus & fn_stage(_sq)) | s_sum3
    # x=2 -> bias=5 -> (5*7=35, 5+100=105, 25) -> 165
    assert_equal(pipe(2), 165)

    # Run capturing closure pipeline on multi-shard Runtime
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        assert_equal(pipe.run(rt[], 2), 165)
        assert_equal(rt_run(rt[], pipe, 4), (4 + 3) * 7 + (4 + 3 + 100) + 49)

    # Value-owning pipelines (factory-returnable)
    var owned_res = _make_owned_factory(3, 5)
    assert_equal(owned_res[0], 64)
    assert_equal(owned_res[1], 25)

    # OwnedClosureStage
    var k = 11

    def _mul_k(x: Int) {imm k} -> Int:
        return x * k

    var oc = owned_stage[Int, Int](_mul_k)
    var opipe = owned(oc^) | owned(Fn(_inc))
    assert_equal(opipe(4), 45)


# ===-----------------------------------------------------------------------===#
# 3. Combinators: Id, Select, Spread, Zip, Branch
# ===-----------------------------------------------------------------------===#


def test_combinators_spread_zip_branch_id_select() raises:
    var id_i = identity[Int]()
    assert_equal(id_i(42), 42)

    var s_inc = fn_stage(_inc)
    var s_dbl = fn_stage(_dbl)
    var s_sq = fn_stage(_sq)
    var s_neg = fn_stage(_neg)
    var s_str = fn_stage(_to_str)
    var s_len = fn_stage(_str_len)

    # Select
    var sel1 = select[1, Int, Int, Int]()
    var p_sel = (s_inc & s_dbl & s_sq) | sel1
    assert_equal(p_sel(5), 10)

    # Zip (heterogeneous parallel product)
    var z2 = zip_stages(s_inc, s_str)
    var z2_out = z2((10, 42))
    assert_equal(z2_out[0], 11)
    assert_equal(z2_out[1], "v=42")

    var z3 = zip_stages(s_inc, s_dbl, s_len)
    var z3_in = (10, 20, String("hello"))
    var z3_out = z3(z3_in)
    assert_equal(z3_out[0], 11)
    assert_equal(z3_out[1], 40)
    assert_equal(z3_out[2], 5)

    # Branch (conditional routing)
    var br = branch(_is_even, s_dbl, s_sq)
    assert_equal(br(4), 8)  # even -> dbl
    assert_equal(br(5), 25)  # odd -> sq

    # Nested parallel inside branch + zip + spread on Runtime
    var even_path = (s_dbl & s_inc) | spread(_add2)
    var odd_path = (s_sq & s_neg) | spread(_add2)
    var br_par = branch(_is_even, even_path, odd_path)

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        assert_equal(br_par.run(rt[], 6), 12 + 7)
        assert_equal(br_par.run(rt[], 5), 25 - 5)
        var z_rt = z3.run(rt[], z3_in)
        assert_equal(z_rt[0], 11)
        assert_equal(z_rt[1], 40)
        assert_equal(z_rt[2], 5)


# ===-----------------------------------------------------------------------===#
# 4. Map, Reduce, and Fused MapReduce on Heartbeat
# ===-----------------------------------------------------------------------===#


def test_map_reduce_and_map_reduce_on_heartbeat() raises:
    var s_sq = fn_stage(_sq)
    var s_inc = fn_stage(_inc)
    var s_dbl = fn_stage(_dbl)

    var m = map_stage(s_sq, min_chunk=16)
    var r = reduce_stage(0, _add2, min_chunk=16)
    var m_then_r = m | r
    var mr = map_reduce_stage(s_sq, 0, _add2, min_chunk=16)

    # Empty & single-element edge cases
    var empty = List[Int]()
    assert_equal(len(m(empty)), 0)
    assert_equal(r(empty), 0)
    assert_equal(mr(empty), 0)

    var single: List[Int] = [7]
    assert_equal(m(single)[0], 49)
    assert_equal(r(single), 7)
    assert_equal(mr(single), 49)

    # Large input on multi-shard Heartbeat Runtime
    var N = 2048
    var data = List[Int](capacity=N)
    var expected_sum = 0
    var expected_sq_sum = 0
    for i in range(N):
        data.append(i)
        expected_sum += i
        expected_sq_sum += i * i

    # Nested `&` inside `map_stage`
    var pair_stage = (s_inc & s_dbl) | spread(_add2)
    var m_nested = map_stage(pair_stage, min_chunk=16) | r

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        var mapped = m.run(rt[], data)
        assert_equal(len(mapped), N)
        assert_equal(mapped[0], 0)
        assert_equal(mapped[100], 10000)
        assert_equal(mapped[N - 1], (N - 1) * (N - 1))

        assert_equal(r.run(rt[], data), expected_sum)
        assert_equal(m_then_r.run(rt[], data), expected_sq_sum)
        assert_equal(mr.run(rt[], data), expected_sq_sum)

        # (i+1) + 2*i = 3*i + 1 -> sum = 3*expected_sum + N
        assert_equal(m_nested.run(rt[], data), 3 * expected_sum + N)


# ===-----------------------------------------------------------------------===#
# 5. Single Front-Door `Runtime.compute(...)` Entry & Real Multi-Core Parallelism
# ===-----------------------------------------------------------------------===#


def test_single_front_door_runtime_entry_and_parallelism() raises:
    var s_inc = fn_stage(_inc)
    var s_dbl = fn_stage(_dbl)
    var s_sq = fn_stage(_sq)
    var s_add10 = fn_stage(_add10)
    var s_neg = fn_stage(_neg)

    # 11-stage nested DAG with sequential + parallel + grouped parallel + sequential
    var b0 = s_inc | s_dbl
    var b1 = s_sq | s_add10
    var g_inner = s_inc & s_neg
    var b2 = group(g_inner) | fn_stage(_sum_tuple2)
    var phase1 = s_inc | (b0 & b1 & b2) | spread(_sum3)
    var phase2 = (s_dbl & s_add10) | spread(_add2)
    var full_dag = phase1 | phase2

    # Expected value for x = 3:
    # s_inc(3) = 4
    # b0(4) = 10; b1(4) = 26; b2(4) = 5 + (-4) = 1 => sum3 = 37
    # phase2(37) = 74 + 47 = 121
    assert_equal(full_dag.run_inline(3), 121)

    # Part A: Prove two sequential parallel phases inside `ComputeCtx` share ONE
    # ComputeCtx and accumulate `promoted_count` without re-entering Runtime.
    var slot = ComputeWorkerSlot()
    var idle = Atomic[Int](1)
    var ctx = ComputeCtx(
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt16(0),
    )
    var ctx_res = full_dag.run(ctx, 3)
    assert_equal(ctx_res, 121)
    # Outer 3-way `&` + inner 2-way `&` + phase2 2-way `&` all promoted on ONE ctx!
    assert_true(ctx.promoted_count() >= 4)
    _ = slot
    _ = idle

    # Part B: Prove single front-door entry on a live 4-shard Runtime:
    # Wait for shard 0 to park, launch the entire 11-stage nested DAG via `run(rt[], 3)`,
    # and assert at most 1 doorbell wake occurred on shard 0 (NOT 1 per stage!).
    comptime if CompilationTarget.is_macos():
        with Runtime[KqueueProactor](
            RuntimeConfig(num_p_shards=4, minimal_spin=True)
        ) as krt:
            _ = full_dag.run(krt[], 3)
            sleep(0.005)
            var wakes_before = (
                krt[].shard_ref(0).proactor_ref().doorbell_wake_events
            )
            var res_k = full_dag.run(krt[], 3)
            var wakes_after = (
                krt[].shard_ref(0).proactor_ref().doorbell_wake_events
            )
            assert_equal(res_k, 121)
            assert_true(wakes_after - wakes_before <= 1)

    with Runtime(RuntimeConfig(num_p_shards=4, minimal_spin=True)) as rt:
        var res = full_dag.run(rt[], 3)
        assert_equal(res, 121)

        # Part C: Prove real multi-core Heartbeat stealing across parallel `&` branches
        # inside a SINGLE `rt.compute(...)` call!
        var clock = CalibratedClock()
        var arrived = Atomic[Int](0)
        var in_flight = Atomic[Int](0)
        var saw_parallel = Atomic[Int](0)
        var arr_ptr = Pointer(to=arrived).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var if_ptr = Pointer(to=in_flight).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var par_ptr = Pointer(to=saw_parallel).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _rendezvous(
            x: Int,
        ) {imm arr_ptr, imm if_ptr, imm par_ptr, imm clock} -> Int:
            _ = arr_ptr[].fetch_add[ordering=Ordering.acquire_release](1)
            _ = if_ptr[].fetch_add[ordering=Ordering.acquire_release](1)
            var t0 = clock.now_raw()
            while True:
                if if_ptr[].load[ordering=Ordering.acquire]() >= 2:
                    par_ptr[].store[ordering=Ordering.release](1)
                    break
                if par_ptr[].load[ordering=Ordering.acquire]() != 0:
                    break
                var dt = clock.elapsed_ns(t0, clock.now_raw())
                if dt >= UInt64(200_000_000):
                    break
                if dt >= UInt64(500_000):
                    sleep(0.0001)
                else:
                    cpu_relax()
            _ = if_ptr[].fetch_sub[ordering=Ordering.acquire_release](1)
            return x + 1

        var r0 = stage[Int, Int](_rendezvous)
        var r1 = stage[Int, Int](_rendezvous)
        var r2 = stage[Int, Int](_rendezvous)
        var r3 = stage[Int, Int](_rendezvous)
        var par4 = (r0 & r1 & r2 & r3) | spread(_sum4)
        var pr = par4.run(rt[], 10)
        assert_equal(pr, 44)
        assert_equal(arrived.load[ordering=Ordering.acquire](), 4)
        assert_equal(in_flight.load[ordering=Ordering.acquire](), 0)
        assert_equal(saw_parallel.load[ordering=Ordering.acquire](), 1)


# ===-----------------------------------------------------------------------===#
# 6. Compile-Time Evaluation (`comptime_run`) + Heartbeat Runtime Parity
# ===-----------------------------------------------------------------------===#


def test_comptime_run_and_heartbeat_parity() raises:
    comptime pipe = F[_inc] | (F[_dbl] & F[_sq] & F[_cube]) | ComptSpread[_sum3]
    comptime CT_VAL = pipe.comptime_run[3]
    # 3 -> 4 -> (8, 16, 64) -> 88
    comptime assert CT_VAL == 88
    assert_equal(CT_VAL, 88)

    # Grouped nested tuples at compile time
    comptime grp = (
        compt_group(F[_inc] & F[_dbl]) & compt_group(F[_sq] & F[_neg])
    )
    comptime CT_GRP = grp.comptime_run[4]
    comptime assert CT_GRP[0][0] == 5
    comptime assert CT_GRP[0][1] == 8
    comptime assert CT_GRP[1][0] == 16
    comptime assert CT_GRP[1][1] == -4
    assert_equal(CT_GRP[0][0], 5)
    assert_equal(CT_GRP[1][1], -4)

    comptime grp_sum = grp | F[_sum_grouped_both]
    comptime CT_GRP_SUM = grp_sum.comptime_run[4]
    comptime assert CT_GRP_SUM == 25

    # ComptId & ComptUnit
    comptime id_pipe = ComptId[Int] | F[_inc]
    comptime CT_ID = id_pipe.comptime_run[41]
    comptime assert CT_ID == 42

    comptime unit_pipe = ComptUnit[_noop_unit] | ComptUnit[_noop_unit]
    _ = unit_pipe.run_sequential(None)

    # Verify runtime execution on Perno's Heartbeat Runtime matches comptime results!
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        assert_equal(pipe.run(rt[], 3), CT_VAL)
        assert_equal(grp_sum.run(rt[], 4), CT_GRP_SUM)
        var traced = pipe.run_traced(rt[], 3)
        assert_equal(traced[0], CT_VAL)
        assert_equal(
            traced[1].span_count(), 5
        )  # _inc, _dbl, _sq, _cube, _spread_fn


# ===-----------------------------------------------------------------------===#
# 7. Static Graph Introspection (`GraphStats`, `to_mermaid()`, `to_dot()`)
# ===-----------------------------------------------------------------------===#


def test_graph_introspection_stats_mermaid_and_dot() raises:
    # Runtime pipeline introspection with named stages & groups
    var n_in = named["parse"](fn_stage(_inc))
    var n_a = named["double"](fn_stage(_dbl))
    var n_b = named["square"](fn_stage(_sq))
    var n_c = named["plus10"](fn_stage(_add10))
    var n_out = named["combine"](spread(_sum3))

    var pipe = n_in | (n_a & n_b & n_c) | n_out
    comptime PType = type_of(pipe)
    comptime assert PType.NODE_COUNT == 5
    comptime assert PType.DEPTH == 3
    comptime assert PType.MAX_FANOUT == 3
    comptime assert PType.GROUP_COUNT == 0

    var st = graph_stats(pipe)
    assert_equal(st, GraphStats(5, 3, 3, 0))
    assert_true("node_count=5" in String(st))

    var mmd = to_mermaid(pipe)
    assert_true("flowchart LR" in mmd)
    assert_true("parse" in mmd)
    assert_true("double" in mmd)
    assert_true("square" in mmd)
    assert_true("plus10" in mmd)
    assert_true("combine" in mmd)
    assert_true("-->" in mmd)

    var dot = to_dot(pipe)
    assert_true("digraph PernoPipeline {" in dot)
    assert_true("rankdir=LR;" in dot)
    assert_true("parse" in dot)
    assert_true("combine" in dot)
    assert_true("->" in dot)

    # Grouped pipeline introspection
    var g_inner = n_a & n_b
    var g_pipe = group(g_inner) & n_c
    comptime GType = type_of(g_pipe)
    comptime assert GType.NODE_COUNT == 3
    comptime assert GType.DEPTH == 1
    comptime assert GType.MAX_FANOUT == 3
    comptime assert GType.GROUP_COUNT == 1

    var g_mmd = g_pipe.to_mermaid()
    assert_true("subgraph g0" in g_mmd)
    var g_dot = g_pipe.to_dot()
    assert_true("subgraph cluster_0" in g_dot)

    # Branch introspection (diamond node)
    var br = branch(_is_even, n_a, n_b)
    comptime BType = type_of(br)
    comptime assert BType.NODE_COUNT == 3
    comptime assert BType.DEPTH == 2
    assert_true('{"Branch' in br.to_mermaid())
    assert_true("shape=diamond" in br.to_dot())

    # Comptime pipeline introspection (`perno.pipeline.compt`)
    comptime cpipe = (
        F[_inc]
        | (compt_group(F[_dbl] & F[_sq]) & F[_add10])
        | F[_sum_grouped_left]
    )
    comptime assert type_of(cpipe).NODE_COUNT == 5
    comptime assert type_of(cpipe).DEPTH == 3
    comptime assert type_of(cpipe).MAX_FANOUT == 3
    comptime assert type_of(cpipe).GROUP_COUNT == 1
    assert_equal(cpipe.graph_stats(), GraphStats(5, 3, 3, 1))

    var cmmd = cpipe.to_mermaid()
    assert_true("flowchart LR" in cmmd)
    assert_true("_inc" in cmmd)
    assert_true("_dbl" in cmmd)
    assert_true("subgraph g0" in cmmd)

    var cdot = cpipe.to_dot()
    assert_true("digraph PernoPipeline {" in cdot)
    assert_true("subgraph cluster_0" in cdot)
    assert_true("_sum_grouped_left" in cdot)


# ===-----------------------------------------------------------------------===#
# 8. Zero-Cost Tracing & Lock-Free Per-Branch Stack Merge
# ===-----------------------------------------------------------------------===#


def test_zero_cost_tracing_and_lock_free_parallel_merge() raises:
    # Compile-time IS_TRACING policy assertions
    comptime assert not InlineExecutor.IS_TRACING
    comptime assert not HeartbeatExecutor[MutUnsafeUntrackedOrigin].IS_TRACING
    comptime assert TracingExecutor[InlineExecutor].IS_TRACING
    comptime assert Tracing[InlineExecutor].IS_TRACING

    var s0 = named["prep"](fn_stage(_inc))
    var s1 = named["work_a"](fn_stage(_heavy_work))
    var s2 = named["work_b"](fn_stage(_heavy_work))
    var s3 = named["work_c"](fn_stage(_heavy_work))
    var s4 = named["work_d"](fn_stage(_heavy_work))
    var s_combine = named["merge"](spread(_sum3))

    # Nested DAG: prep | ((work_a | work_b) & work_c & work_d) | merge
    var chain_ab = s1 | s2
    var pipe = s0 | (chain_ab & s3 & s4) | s_combine

    # Inline traced run
    var inl_tracer = tracing(InlineExecutor(), capacity=16)
    var r_inl = pipe.run_with(inl_tracer, 7)
    assert_equal(inl_tracer.span_count(), 6)
    assert_equal(String(inl_tracer.spans[0].stage), "prep")
    assert_equal(String(inl_tracer.spans[1].stage), "work_a")
    assert_equal(String(inl_tracer.spans[2].stage), "work_b")
    assert_equal(String(inl_tracer.spans[3].stage), "work_c")
    assert_equal(String(inl_tracer.spans[4].stage), "work_d")
    assert_equal(String(inl_tracer.spans[5].stage), "merge")
    assert_true(inl_tracer.total_duration_ns() > UInt64(0))
    for i in range(inl_tracer.span_count()):
        assert_true(inl_tracer.spans[i].end_ns >= inl_tracer.spans[i].start_ns)

    var report_str = inl_tracer.format_trace()
    assert_true("PipelineTrace(spans=6" in report_str)
    assert_true("work_a:" in report_str)
    assert_true("merge:" in report_str)

    # Parallel Heartbeat Runtime traced run (lock-free per-branch stack capture!)
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        var pair = rt_run_traced(rt[], pipe, 7)
        assert_equal(pair[0], r_inl)
        ref rep = pair[1]
        assert_equal(rep.span_count(), 6)
        # Deterministic merged branch ordering: prep, work_a, work_b, work_c, work_d, merge
        assert_equal(String(rep.spans[0].stage), "prep")
        assert_equal(String(rep.spans[1].stage), "work_a")
        assert_equal(String(rep.spans[2].stage), "work_b")
        assert_equal(String(rep.spans[3].stage), "work_c")
        assert_equal(String(rep.spans[4].stage), "work_d")
        assert_equal(String(rep.spans[5].stage), "merge")
        # Nested parallel branch depths: prep=0, work_*=1, merge=0
        assert_equal(Int(rep.spans[0].depth), 0)
        assert_equal(Int(rep.spans[1].depth), 1)
        assert_equal(Int(rep.spans[2].depth), 1)
        assert_equal(Int(rep.spans[3].depth), 1)
        assert_equal(Int(rep.spans[4].depth), 1)
        assert_equal(Int(rep.spans[5].depth), 0)
        assert_true(rep.total_duration_ns() > UInt64(0))
        assert_true(rep.wall_duration_ns() > UInt64(0))
        for i in range(rep.span_count()):
            assert_true(rep.spans[i].end_ns >= rep.spans[i].start_ns)
            if i >= 1 and i <= 4:
                # Heavy work branches must have strictly positive duration
                assert_true(rep.spans[i].duration_ns() > UInt64(0))

        var formatted = rep.format_trace()
        assert_true("PipelineTrace(spans=6" in formatted)
        assert_true("work_d:" in formatted)
        assert_equal(formatted, String(rep))

        # Nested parallel inside parallel tracing (depth 0 -> depth 1 -> depth 2!)
        var inner_par = s1 & s2
        var nested_par_dag = (
            s0
            | (group(inner_par) & s3)
            | named["nest_out"](fn_stage(_sum_grouped_left))
        )
        var n_pair = rt_run_traced(rt[], nested_par_dag, 5)
        ref nrep = n_pair[1]
        assert_equal(nrep.span_count(), 5)
        assert_equal(String(nrep.spans[0].stage), "prep")
        assert_equal(String(nrep.spans[1].stage), "work_a")
        assert_equal(String(nrep.spans[2].stage), "work_b")
        assert_equal(String(nrep.spans[3].stage), "work_c")
        assert_equal(String(nrep.spans[4].stage), "nest_out")
        assert_equal(Int(nrep.spans[0].depth), 0)
        assert_equal(Int(nrep.spans[1].depth), 2)
        assert_equal(Int(nrep.spans[2].depth), 2)
        assert_equal(Int(nrep.spans[3].depth), 1)
        assert_equal(Int(nrep.spans[4].depth), 0)

        # Branch tracing records ONLY the taken branch
        var br = branch(_is_even, s1, s2)
        var br_t = br.run_traced(rt[], 4)
        assert_equal(br_t[1].span_count(), 1)
        assert_equal(String(br_t[1].spans[0].stage), "work_a")

        var br_f = br.run_traced(rt[], 5)
        assert_equal(br_f[1].span_count(), 1)
        assert_equal(String(br_f[1].spans[0].stage), "work_b")

        # Regression: `named["..."](map_stage(...)).run_traced(rt[], xs)` MUST stay
        # parallel on Heartbeat (simultaneous in_flight >= 2) and emit 1 span named
        # `"my_map"`, and `named["my_red"](reduce_stage(...))` emits 1 span `"my_red"`.
        var clock = CalibratedClock()
        var in_flight = Atomic[Int](0)
        var max_inflight = Atomic[Int](0)
        var if_ptr = Pointer(to=in_flight).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var max_ptr = Pointer(to=max_inflight).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _par_probe(
            x: Int,
        ) {imm if_ptr, imm max_ptr, imm clock} -> Int:
            var cur = (
                if_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
            )
            var t0 = clock.now_raw()
            while True:
                var seen = if_ptr[].load[ordering=Ordering.acquire]()
                if seen >= 2:
                    max_ptr[].store[ordering=Ordering.release](seen)
                    break
                if max_ptr[].load[ordering=Ordering.acquire]() >= 2:
                    break
                var dt = clock.elapsed_ns(t0, clock.now_raw())
                if dt >= UInt64(200_000_000):
                    break
                if dt >= UInt64(500_000):
                    sleep(0.0001)
                else:
                    cpu_relax()
            _ = if_ptr[].fetch_sub[ordering=Ordering.acquire_release](1)
            return x * 10 + (cur * 0)

        var xs: List[Int] = [1, 2, 3, 4]
        var probe_stage = stage[Int, Int](_par_probe)
        var raw_map = map_stage(probe_stage, min_chunk=1)
        var named_map = named["my_map"](raw_map)
        var nmap_pair = named_map.run_traced(rt[], xs)
        assert_equal(len(nmap_pair[0]), 4)
        assert_equal(nmap_pair[0][0], 10)
        assert_equal(nmap_pair[0][3], 40)
        assert_equal(nmap_pair[1].span_count(), 1)
        assert_equal(String(nmap_pair[1].spans[0].stage), "my_map")
        assert_true(max_inflight.load[ordering=Ordering.acquire]() >= 2)
        assert_equal(in_flight.load[ordering=Ordering.acquire](), 0)

        # Named `reduce_stage` traced on Heartbeat records 1 span named `"my_red"`
        var raw_red = reduce_stage(0, _add2, min_chunk=1)
        var named_red = named["my_red"](raw_red)
        var nred_pair = named_red.run_traced(rt[], xs)
        assert_equal(nred_pair[0], 10)
        assert_equal(nred_pair[1].span_count(), 1)
        assert_equal(String(nred_pair[1].spans[0].stage), "my_red")

        # Named `map_stage` + named `reduce_stage` piped AND nested in `&` under tracing
        var named_pipe = named_map | named_red
        max_inflight.store[ordering=Ordering.release](0)
        var np_pair = named_pipe.run_traced(rt[], xs)
        assert_equal(np_pair[0], 100)
        assert_equal(np_pair[1].span_count(), 2)
        assert_equal(String(np_pair[1].spans[0].stage), "my_map")
        assert_equal(String(np_pair[1].spans[1].stage), "my_red")
        assert_true(max_inflight.load[ordering=Ordering.acquire]() >= 2)

        var named_par = named_map & named_red
        max_inflight.store[ordering=Ordering.release](0)
        var npar_pair = named_par.run_traced(rt[], xs)
        assert_equal(len(npar_pair[0][0]), 4)
        assert_equal(npar_pair[0][1], 10)
        assert_equal(npar_pair[1].span_count(), 2)
        assert_equal(String(npar_pair[1].spans[0].stage), "my_map")
        assert_equal(String(npar_pair[1].spans[1].stage), "my_red")
        assert_true(max_inflight.load[ordering=Ordering.acquire]() >= 2)
        _ = in_flight
        _ = max_inflight


# ===-----------------------------------------------------------------------===#
# 9. Zero-Allocation Verification (`alloc_spy == 0`)
# ===-----------------------------------------------------------------------===#


def test_zero_heap_allocations_via_alloc_spy() raises:
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")
    assert_alloc_spy_required(spy_active)

    var s_inc = fn_stage(_inc)
    var s_dbl = fn_stage(_dbl)
    var s_sq = fn_stage(_sq)
    var s_add10 = fn_stage(_add10)
    var factor = 3

    def _mul3(x: Int) {imm factor} -> Int:
        return x * factor

    var c_mul = stage[Int, Int](_mul3)
    var rt_pipe = s_inc | (s_dbl & s_sq & c_mul) | spread(_sum3)
    var g_inner = s_inc & s_dbl
    var g_pipe = (group(g_inner) & s_add10) | fn_stage(_sum_grouped_left)
    var z_pipe = zip_stages(s_inc, s_dbl) | spread(_add2)
    var br_pipe = branch(_is_even, s_dbl, s_sq)

    comptime c_pipe = F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | ComptSpread[
        _sum3
    ]

    var nums = List[Int](capacity=256)
    for i in range(256):
        nums.append(i)
    var red = reduce_stage(0, _add2, min_chunk=16)
    var mred = map_reduce_stage(s_sq, 0, _add2, min_chunk=16)

    # Standalone ComputeCtx (no Runtime thread spawns inside measured window)
    var slot = ComputeWorkerSlot()
    var idle = Atomic[Int](0)
    var ctx = ComputeCtx(
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt16(0),
    )

    # Pre-reserved TracingExecutor for zero-alloc stack-captured traced run
    var pre_tracer = TracingExecutor(HeartbeatExecutor(ctx), capacity=16)

    # Start Runtime BEFORE resetting alloc_spy
    with Runtime(RuntimeConfig(num_p_shards=4, num_e_workers=0)) as rt:
        assert_true(rt[].is_ready())
        # Wait for all P-shard threads (including `_WorkerSigAltStack` startup)
        # and the HeartbeatMonitor pthread to finish first-touch initialization
        # before arming process-wide `alloc_spy`.
        var startup_spins = 0
        while (
            rt[].liveness_report(Duration.secs(10)).min_tick_seq < UInt64(1)
            or rt[]._hb_monitor[].loop_wakeups() < UInt64(1)
        ) and startup_spins < 2000:
            sleep(0.0005)
            startup_spins += 1
        assert_true(
            rt[].liveness_report(Duration.secs(10)).min_tick_seq >= UInt64(1),
            "Runtime P-shards did not finish startup before alloc_spy check",
        )

        # Warm up once (including parallel reduce so all shards finish lazy init)
        var w = rt_pipe.run(rt[], 5)
        assert_equal(w, 12 + 36 + 18)
        assert_equal(red.run(rt[], nums), 255 * 256 // 2)

        var idle_spins = 0
        while rt[].global_idle_workers() < 4 and idle_spins < 1000:
            sleep(0.0005)
            idle_spins += 1

        if spy_active:
            var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            var t_reset_fn = dl.get_function[NoneType](
                "perno_alloc_spy_thread_reset"
            ) if thread_spy else reset_fn
            var t_count_fn = dl.get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if thread_spy else count_fn

            # Live spy-interception probe: verify alloc_spy actually counts heap allocs
            t_reset_fn()
            var probe = List[Int](capacity=16)
            probe.append(1)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](probe.unsafe_ptr())
            assert_true(t_count_fn() > UInt64(0))
            _ = probe^

            # 1. InlineExecutor hot loop (single-thread): 0 allocs
            t_reset_fn()
            var acc = 0
            for i in range(200):
                acc += rt_pipe.run_inline(i)
                acc += g_pipe.run_inline(i)
                acc += z_pipe.run_inline((i, i + 1))
                acc += br_pipe.run_inline(i)
                acc += c_pipe.run_sequential(i)
            assert_true(acc > 0)
            assert_equal(t_count_fn(), UInt64(0))

            # 2. HeartbeatExecutor (`ComputeCtx`) hot loop (single-thread): 0 allocs
            t_reset_fn()
            var acc2 = 0
            for i in range(100):
                acc2 += rt_pipe.run(ctx, i)
                acc2 += g_pipe.run(ctx, i)
                acc2 += c_pipe.run(ctx, i)
            acc2 += red.run(ctx, nums)
            acc2 += mred.run(ctx, nums)
            assert_true(acc2 > 0)
            assert_equal(t_count_fn(), UInt64(0))

            # 3. Started multi-shard Runtime hot loop (`rt_run`, process-global): 0 allocs
            for _ in range(20):
                reset_fn()
                sleep(0.001)
                if count_fn() == UInt64(0):
                    break
            reset_fn()
            var acc3 = 0
            for i in range(20):
                acc3 += rt_pipe.run(rt[], i)
                acc3 += c_pipe.run(rt[], i)
            acc3 += red.run(rt[], nums)
            acc3 += mred.run(rt[], nums)
            assert_true(acc3 > 0)
            var rt_allocs = count_fn()
            if rt_allocs != UInt64(0) and dl.check_symbol(
                "perno_alloc_spy_dump_recent"
            ):
                dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
            assert_equal(rt_allocs, UInt64(0))

            # 4. Pre-reserved TracingExecutor (single-thread): 0 allocs
            t_reset_fn()
            pre_tracer.clear()
            var tr_out = rt_pipe.run_with(pre_tracer, 5)
            assert_equal(tr_out, 12 + 36 + 18)
            assert_equal(pre_tracer.span_count(), 5)
            assert_equal(t_count_fn(), UInt64(0))
        else:
            # Still validate outputs even when run without alloc_spy preload
            assert_equal(rt_pipe.run(ctx, 5), 66)
            assert_equal(g_pipe.run(ctx, 3), 4 * 100 + 6 * 10 + 13)
            assert_equal(c_pipe.run(rt[], 4), 10 + 25 + 15)
            assert_equal(red.run(rt[], nums), 255 * 256 // 2)

    _ = pre_tracer
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=slot).unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=idle).unsafe_bitcast[NoneType]())


def _try_check_pos(x: Int) raises IoError -> Int:
    if x < 0:
        raise IoError.INVAL
    return x * 2


def _try_add7(x: Int) raises IoError -> Int:
    if x == 13:
        raise IoError.AGAIN
    return x + 7


def _try_item_fn(x: Int) raises IoError -> Int:
    if x == 42:
        raise IoError.INVAL
    return x * 3


def _post_add1(var x: Int) -> Int:
    return x + 1


def _try_combine_sum(a: Int, b: Int) raises IoError -> Int:
    return a + b


def _try_combine_limit(a: Int, b: Int) raises IoError -> Int:
    var s = a + b
    if s > 500:
        raise IoError.AGAIN
    return s


def _try_combine_custom_err(a: Int, b: Int) raises Int -> Int:
    if a == 99 or b == 99:
        raise -42
    return a + b


@fieldwise_init
struct _CancelProbe(Copyable, Deinitable, Movable):
    var val: Int
    var calls: Optional[MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]]
    var stop_src: Optional[MutPointer[StopSource, MutUnsafeUntrackedOrigin]]
    var wh: Optional[MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]]


def _probe_combine(a: _CancelProbe, b: _CancelProbe) -> _CancelProbe:
    var calls_opt = a.calls if Bool(a.calls) else b.calls
    var stop_opt = a.stop_src if Bool(a.stop_src) else b.stop_src
    var wh_opt = a.wh if Bool(a.wh) else b.wh
    if case .some(cp) = calls_opt:
        var n = cp[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        if n >= 3:
            if case .some(sp) = stop_opt:
                if case .some(wp) = wh_opt:
                    _ = sp[].request_stop(wp[])
    return _CancelProbe(a.val + b.val, calls_opt, stop_opt, wh_opt)


def test_wave3_fallible_cancellable_grouped_inferred_and_async_bridge_4_1_4_2_11_7() raises:
    """Wave 3 tests: `.grouped()`, inferred `stage(f)` (`11.7`), `TryStage` /
    `TryMapStage` / `CancellableExecutor` (`4.1`), and unified Layer-0
    `pipeline_sender` / `io_sender | on_compute(stage^, shard)` (`4.2`) with `alloc_spy == 0`.
    """
    # 1. 11.7: Fully-inferred `stage(f)` (thin def, capturing closure, lambda) & `.grouped()`
    var factor = 4

    def _cap_mul(x: Int) {imm factor} -> Int:
        return x * factor

    var s_fn = stage(_inc)  # inferred Int -> Int (no [Int, Int]!)
    var s_cap = stage(_cap_mul)  # inferred Int -> Int capturing closure!
    var s_lam = stage(lambda (x: Int) -> Int: x + 2)  # inferred lambda!
    var chain = s_fn | s_cap | s_lam
    assert_equal(chain.run_inline(5), (5 + 1) * 4 + 2)

    var s_a = fn_stage(_inc)
    var s_b = fn_stage(_dbl)
    var s_c = fn_stage(_add10)
    var inner_par = s_a & s_b
    var grouped_dag = (inner_par.grouped() & s_c) | fn_stage(_sum_grouped_left)
    assert_equal(grouped_dag.run_inline(3), 4 * 100 + 6 * 10 + 13)
    var owned_grouped = (
        owned(fn_stage(_inc) & fn_stage(_dbl)).grouped() & fn_stage(_add10)
    ) | fn_stage(_sum_grouped_left)
    assert_equal(owned_grouped.run_inline(3), 4 * 100 + 6 * 10 + 13)

    # 2. 4.1: TryStage (`|`, `&`, `as_try`, `TryMapStage`) & CancellableExecutor
    var try_dag = try_stage(_try_check_pos) | (
        as_try(fn_stage(_inc)) & try_stage(_try_add7)
    )
    var ok_pair = try_dag.try_run_inline(5)
    assert_equal(ok_pair[0], 11)
    assert_equal(ok_pair[1], 17)

    var saw_inval = False
    try:
        _ = try_dag.try_run_inline(-3)
    except e:
        saw_inval = e == IoError.INVAL
    assert_true(saw_inval)

    # Parallel TryParallel + TryMapStage on ComputeCtx & Runtime
    var slot = ComputeWorkerSlot()
    var idle = Atomic[Int](0)
    var ctx = ComputeCtx(
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt16(0),
    )
    var par_pair = try_dag.try_run(ctx, 4)
    assert_equal(par_pair[0], 9)
    assert_equal(par_pair[1], 15)

    var items_ok = List[Int](capacity=64)
    for i in range(64):
        items_ok.append(i if i != 42 else 41)
    var tmap = try_map_stage(_try_item_fn, min_chunk=8)
    var mapped_ok = tmap.try_run(ctx, items_ok)
    assert_equal(len(mapped_ok), 64)
    assert_equal(mapped_ok[10], 30)

    var items_bad = items_ok.copy()
    items_bad[42] = 42
    var map_saw_inval = False
    try:
        _ = tmap.try_run(ctx, items_bad)
    except e:
        map_saw_inval = e == IoError.INVAL
    assert_true(map_saw_inval)

    # Cooperative StopToken cancellation via CancellableExecutor / try_map_cancellable / run_cancellable
    var stop_src = StopSource()
    var shard = CoreShard[SimProactor]()
    var wh = shard.worker_handle()
    _ = stop_src.request_stop(wh)

    var map_stopped = False
    try:
        _ = try_map_cancellable(ctx, tmap, items_ok, stop_src.token())
    except e:
        map_stopped = e == IoError.STOPPED
    assert_true(map_stopped)

    var stage_stopped = False
    try:
        _ = run_cancellable(ctx, chain, 5, stop_src.token())
    except e:
        stage_stopped = e == IoError.STOPPED
    assert_true(stage_stopped)

    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        var rt_pair = rt_try_run(rt[], try_dag, 6)
        assert_equal(rt_pair[0], 13)
        assert_equal(rt_pair[1], 19)
        var rt_stopped = False
        try:
            _ = rt_try_run(rt[], try_dag, 6, stop_token=stop_src.token())
        except e:
            rt_stopped = e == IoError.STOPPED
        assert_true(rt_stopped)

    # 3. 4.2: Unified Layer-0 async I/O + parallel compute bridge (`pipeline_sender`, `on_compute`, `try_pipeline_sender`)
    var comp_s = owned(fn_stage(_inc)) | fn_stage(_dbl)
    var r1 = shard.block_on(pipeline_sender(comp_s^, 10, shard))
    assert_equal(r1, 22)

    var comp_s2 = owned(fn_stage(_inc)) | fn_stage(_dbl)
    var r2 = shard.block_on(
        Just(Int(10)) | on_compute(comp_s2^, shard) | then(_post_add1)
    )
    assert_equal(r2, 23)

    var r3 = shard.block_on(
        try_pipeline_sender(try_stage(_try_check_pos), 7, shard)
    )
    assert_equal(r3, 14)

    var try_err = False
    try:
        _ = shard.block_on(
            try_pipeline_sender(try_stage(_try_check_pos), -2, shard)
        )
    except e:
        try_err = String(IoError.INVAL) in String(e)
    assert_true(try_err)

    var stop_pipe = False
    try:
        _ = shard.block_on(
            (
                Just(Int(10))
                | on_compute(owned(fn_stage(_inc)) | fn_stage(_dbl), shard)
                | with_stop_token(stop_src.token())
            )
        )
    except e:
        stop_pipe = String(IoError.STOPPED) in String(e)
    assert_true(stop_pipe)

    # 4. Zero heap allocations (`alloc_spy == 0`) across `Just | on_compute | then`!
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    if spy_active:
        var rst = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var cnt = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        rst()
        var acc = 0
        for i in range(100):
            acc += shard.block_on(
                Just(i)
                | on_compute(owned(fn_stage(_inc)) | fn_stage(_dbl), shard)
                | then(_post_add1)
            )
        assert_true(acc > 0)
        assert_equal(cnt(), UInt64(0))

    _ = stop_src
    _ = shard
    _ = slot
    _ = idle


def test_try_reduce_try_map_reduce_and_reduce_cancellation_4_1() raises:
    """Gap 4.1: `TryReduce`, `TryMapReduce` (happy, map/combine errors, cancellation),
    and `Reduce`/`MapReduce` chunk-level cooperative cancellation (`alloc_spy == 0`).
    """
    var slot = ComputeWorkerSlot()
    var idle = Atomic[Int](0)
    var ctx = ComputeCtx(
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt16(0),
    )

    # 1. TryReduce happy path (empty, single, multi-element, inline, ComputeCtx, Runtime)
    var tred = try_reduce_stage(0, _try_combine_sum, min_chunk=8)
    var empty = List[Int]()
    var single: List[Int] = [7]
    assert_equal(tred.try_run_inline(empty), 0)
    assert_equal(tred.try_run_inline(single), 7)

    var nums = List[Int](capacity=256)
    var expected_sum = 0
    for i in range(256):
        nums.append(i)
        expected_sum += i

    assert_equal(tred.try_run_inline(nums), expected_sum)
    assert_equal(tred.try_run(ctx, nums), expected_sum)

    # TryReduce composition with TryMapStage via `|`
    var tmap_then_red = try_map_stage(
        _try_item_fn, min_chunk=8
    ) | try_reduce_stage(0, _try_combine_sum, min_chunk=8)
    var small: List[Int] = [1, 2, 3, 4]
    assert_equal(tmap_then_red.try_run(ctx, small), 30)

    # TryReduce combine error propagation (IoError + custom Int error)
    var tred_lim = try_reduce_stage(0, _try_combine_limit, min_chunk=8)
    var saw_again = False
    try:
        _ = tred_lim.try_run(ctx, nums)
    except e:
        saw_again = e == IoError.AGAIN
    assert_true(saw_again)

    var tred_custom = try_reduce_stage(0, _try_combine_custom_err, min_chunk=4)
    var custom_bad: List[Int] = [1, 2, 3, 4, 5, 99, 7, 8, 9, 10]
    var saw_custom = False
    try:
        _ = tred_custom.try_run(ctx, custom_bad)
    except e:
        saw_custom = e == -42
    assert_true(saw_custom)

    # 2. TryMapReduce happy paths (TryStage overload, fn overload, pure & raising combine)
    var tmred1 = try_map_reduce_stage(
        try_stage(_try_item_fn), 0, _try_combine_sum, min_chunk=8
    )
    var tmred2 = try_map_reduce_stage(_try_item_fn, 0, _add2, min_chunk=8)
    var tmred_pipe = try_map_reduce_stage(
        try_stage(_try_check_pos) | try_stage(_try_add7),
        0,
        _try_combine_sum,
        min_chunk=8,
    )

    var ok_list = List[Int](capacity=128)
    var exp_3x = 0
    for i in range(128):
        var v = i if i != 42 else 41
        ok_list.append(v)
        exp_3x += v * 3
    assert_equal(tmred1.try_run_inline(empty), 0)
    assert_equal(tmred1.try_run_inline(single), 21)
    assert_equal(tmred1.try_run(ctx, ok_list), exp_3x)
    assert_equal(tmred2.try_run(ctx, ok_list), exp_3x)
    assert_equal(
        tmred_pipe.try_run(ctx, small), (2 + 7) + (4 + 7) + (6 + 7) + (8 + 7)
    )

    # TryMapReduce map failure propagation (and short-circuiting remaining chunks)
    var map_calls = Atomic[Int](0)
    var mc_ptr = Pointer(to=map_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _map_fail_at_20(x: Int) raises IoError {imm mc_ptr} -> Int:
        _ = mc_ptr[].fetch_add[ordering=Ordering.relaxed](1)
        if x == 20:
            raise IoError.INVAL
        return x * 2

    var tmred_map_fail = try_map_reduce_stage(
        _map_fail_at_20, 0, _try_combine_sum, min_chunk=8
    )
    var saw_map_inval = False
    try:
        _ = tmred_map_fail.try_run(ctx, nums)
    except e:
        saw_map_inval = e == IoError.INVAL
    assert_true(saw_map_inval)
    assert_true(map_calls.load[ordering=Ordering.acquire]() < len(nums))

    # TryMapReduce combine failure propagation
    var tmred_comb_fail = try_map_reduce_stage(
        _try_check_pos, 0, _try_combine_limit, min_chunk=8
    )
    var saw_comb_again = False
    try:
        _ = tmred_comb_fail.try_run(ctx, ok_list)
    except e:
        saw_comb_again = e == IoError.AGAIN
    assert_true(saw_comb_again)

    # 3. TryReduce & TryMapReduce cancellation (pre-cancelled + mid-execution)
    var shard = CoreShard[SimProactor]()
    var wh = shard.worker_handle()
    var pre_stop = StopSource()
    _ = pre_stop.request_stop(wh)

    var tred_pre_stopped = False
    try:
        _ = tred.try_run_cancellable(ctx, nums, pre_stop.token())
    except e:
        tred_pre_stopped = e == IoError.STOPPED
    assert_true(tred_pre_stopped)

    var tmred_pre_stopped = False
    try:
        _ = tmred1.try_run_cancellable(ctx, ok_list, pre_stop.token())
    except e:
        tmred_pre_stopped = e == IoError.STOPPED
    assert_true(tmred_pre_stopped)

    # Mid-execution cancellation in TryReduce
    var mid_stop1 = StopSource()
    var ms1_ptr = Pointer(to=mid_stop1).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var wh_ptr = Pointer(to=wh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var red_calls = Atomic[Int](0)
    var rc_ptr = Pointer(to=red_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _try_comb_cancel_mid(
        a: Int, b: Int
    ) raises IoError {imm rc_ptr, imm ms1_ptr, imm wh_ptr} -> Int:
        var n = rc_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        if n >= 3:
            _ = ms1_ptr[].request_stop(wh_ptr[])
        return a + b

    var tred_mid = try_reduce_stage(0, _try_comb_cancel_mid, min_chunk=8)
    var tred_mid_stopped = False
    try:
        _ = tred_mid.try_run_cancellable(ctx, nums, mid_stop1.token())
    except e:
        tred_mid_stopped = e == IoError.STOPPED
    assert_true(tred_mid_stopped)
    assert_true(red_calls.load[ordering=Ordering.acquire]() < len(nums) - 1)

    # Mid-execution cancellation in TryMapReduce
    var mid_stop2 = StopSource()
    var ms2_ptr = Pointer(to=mid_stop2).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mr_calls = Atomic[Int](0)
    var mrc_ptr = Pointer(to=mr_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _try_map_cancel_mid(
        x: Int,
    ) raises IoError {imm mrc_ptr, imm ms2_ptr, imm wh_ptr} -> Int:
        var n = mrc_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        if n >= 5:
            _ = ms2_ptr[].request_stop(wh_ptr[])
        return x * 2

    var tmred_mid = try_map_reduce_stage(
        _try_map_cancel_mid, 0, _try_combine_sum, min_chunk=8
    )
    var tmred_mid_stopped = False
    try:
        _ = tmred_mid.try_run_cancellable(ctx, nums, mid_stop2.token())
    except e:
        tmred_mid_stopped = e == IoError.STOPPED
    assert_true(tmred_mid_stopped)
    assert_true(mr_calls.load[ordering=Ordering.acquire]() < len(nums))

    # 4. Reduce & MapReduce chunk-level cooperative cancellation (`CancellableExecutor`)
    var r_calls = Atomic[Int](0)
    var r_calls_ptr = Pointer(to=r_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var r_stop = StopSource()
    var r_stop_ptr = Pointer(to=r_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var probe_list = List[_CancelProbe](capacity=256)
    for i in range(256):
        probe_list.append(
            _CancelProbe(
                i, Optional(r_calls_ptr), Optional(r_stop_ptr), Optional(wh_ptr)
            )
        )
    var probe_red = reduce_stage(
        _CancelProbe(-999, None, None, None), _probe_combine, min_chunk=8
    )

    # Pre-cancelled inline & parallel Reduce
    var c_inl = cancellable(InlineExecutor(), pre_stop.token())
    assert_equal(probe_red.run_with(c_inl, probe_list).val, -999)
    assert_equal(r_calls.load[ordering=Ordering.acquire](), 0)

    var c_par_pre = cancellable(HeartbeatExecutor(ctx), pre_stop.token())
    assert_equal(probe_red.run_with(c_par_pre, probe_list).val, -999)
    assert_equal(r_calls.load[ordering=Ordering.acquire](), 0)

    # Mid-execution cancelled parallel Reduce
    var c_par_mid = cancellable(HeartbeatExecutor(ctx), r_stop.token())
    _ = probe_red.run_with(c_par_mid, probe_list)
    assert_true(r_stop.stop_requested())
    assert_true(r_calls.load[ordering=Ordering.acquire]() < 255)

    # MapReduce pre-cancelled & mid-execution cancelled
    var mr_inf_calls = Atomic[Int](0)
    var mr_inf_ptr = Pointer(to=mr_inf_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mr_stop = StopSource()
    var mr_stop_ptr = Pointer(to=mr_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _inf_map_cancel(
        x: Int,
    ) {imm mr_inf_ptr, imm mr_stop_ptr, imm wh_ptr} -> Int:
        var n = mr_inf_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        if n >= 5:
            _ = mr_stop_ptr[].request_stop(wh_ptr[])
        return x + 1

    var stg_inf = stage[Int, Int](_inf_map_cancel)
    var mred_cancel = map_reduce_stage(stg_inf, -777, _add2, min_chunk=8)

    var c_mr_pre = cancellable(HeartbeatExecutor(ctx), pre_stop.token())
    assert_equal(mred_cancel.run_with(c_mr_pre, nums), -777)
    assert_equal(mr_inf_calls.load[ordering=Ordering.acquire](), 0)

    var c_mr_mid = cancellable(HeartbeatExecutor(ctx), mr_stop.token())
    _ = mred_cancel.run_with(c_mr_mid, nums)
    assert_true(mr_stop.stop_requested())
    assert_true(mr_inf_calls.load[ordering=Ordering.acquire]() < 256)

    # 5. Multi-shard Runtime + try_pipeline_sender + alloc_spy == 0 verification
    with Runtime(RuntimeConfig(num_p_shards=4, num_e_workers=0)) as rt:
        var startup_spins = 0
        while (
            rt[].liveness_report(Duration.secs(10)).min_tick_seq < UInt64(1)
            or rt[]._hb_monitor[].loop_wakeups() < UInt64(1)
        ) and startup_spins < 2000:
            sleep(0.0005)
            startup_spins += 1

        assert_equal(rt_try_run(rt[], tred, nums), expected_sum)
        assert_equal(rt_try_run(rt[], tmred1, ok_list), exp_3x)
        assert_equal(rt_try_run(rt[], tmred2, ok_list), exp_3x)

        var sender_res = shard.block_on(
            try_pipeline_sender(
                try_map_reduce_stage(
                    _try_item_fn, 0, _try_combine_sum, min_chunk=8
                ),
                ok_list.copy(),
                shard,
            )
        )
        assert_equal(sender_res, exp_3x)

        var idle_spins = 0
        while rt[].global_idle_workers() < 4 and idle_spins < 1000:
            sleep(0.0005)
            idle_spins += 1

        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        assert_alloc_spy_required(spy_active)
        if spy_active:
            var t_rst = dl.get_function[NoneType](
                "perno_alloc_spy_thread_reset"
            ) if thread_spy else dl.get_function[NoneType](
                "perno_alloc_spy_reset"
            )
            var t_cnt = dl.get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if thread_spy else dl.get_function[UInt64](
                "perno_alloc_spy_count"
            )
            var g_rst = dl.get_function[NoneType]("perno_alloc_spy_reset")
            var g_cnt = dl.get_function[UInt64]("perno_alloc_spy_count")

            # Single-thread ComputeCtx hot loop: 0 allocs across happy, error, and cancelled paths
            t_rst()
            var acc = 0
            for _ in range(20):
                acc += tred.try_run(ctx, nums)
                acc += tmred1.try_run(ctx, ok_list)
                acc += tmred2.try_run(ctx, ok_list)
                try:
                    _ = tred_lim.try_run(ctx, nums)
                except _:
                    pass
                try:
                    _ = tmred_map_fail.try_run(ctx, nums)
                except _:
                    pass
                try:
                    _ = tred.try_run_cancellable(ctx, nums, pre_stop.token())
                except _:
                    pass
                try:
                    _ = tmred1.try_run_cancellable(
                        ctx, ok_list, pre_stop.token()
                    )
                except _:
                    pass
                _ = probe_red.run_with(c_par_pre, probe_list)
                _ = mred_cancel.run_with(c_mr_pre, nums)
            assert_true(acc > 0)
            assert_equal(t_cnt(), UInt64(0))

            # Multi-shard Runtime hot loop: 0 global allocs
            for _ in range(20):
                g_rst()
                sleep(0.001)
                if g_cnt() == UInt64(0):
                    break
            g_rst()
            var rt_acc = 0
            for _ in range(10):
                rt_acc += rt_try_run(rt[], tred, nums)
                rt_acc += rt_try_run(rt[], tmred1, ok_list)
                try:
                    _ = rt_try_run(rt[], tred_lim, nums)
                except _:
                    pass
                try:
                    _ = rt_try_run(
                        rt[], tmred1, ok_list, stop_token=pre_stop.token()
                    )
                except _:
                    pass
            assert_true(rt_acc > 0)
            var rt_allocs = g_cnt()
            if rt_allocs != UInt64(0) and dl.check_symbol(
                "perno_alloc_spy_dump_recent"
            ):
                dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
            assert_equal(rt_allocs, UInt64(0))

    _ = pre_stop
    _ = mid_stop1
    _ = mid_stop2
    _ = r_stop
    _ = mr_stop
    _ = map_calls
    _ = red_calls
    _ = mr_calls
    _ = r_calls
    _ = mr_inf_calls
    _ = shard
    _ = slot
    _ = idle


struct _P15CancelCheckingTryStage(ComposableTryStage, Copyable):
    """Test `TryStage` verifying that `Exec.IS_CANCELLABLE` and `exec.get_stop_token()`
    are propagated into nested parallel branches / map-reduce leaves."""

    comptime I = Int
    comptime O = Int
    comptime E = IoError

    var saw_cancellable: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    var saw_stop_possible: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    var ran_after_stop: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    var trigger_stop: Optional[MutPointer[StopSource, MutUnsafeUntrackedOrigin]]
    var trigger_wh: Optional[MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]]
    var trigger_at: Int

    def __init__(
        out self,
        saw_cancellable: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        saw_stop_possible: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        ran_after_stop: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        trigger_stop: Optional[
            MutPointer[StopSource, MutUnsafeUntrackedOrigin]
        ] = None,
        trigger_wh: Optional[
            MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]
        ] = None,
        trigger_at: Int = -1,
    ):
        self.saw_cancellable = saw_cancellable
        self.saw_stop_possible = saw_stop_possible
        self.ran_after_stop = ran_after_stop
        self.trigger_stop = trigger_stop
        self.trigger_wh = trigger_wh
        self.trigger_at = trigger_at

    def __call__(self, arg: Int) raises IoError -> Int:
        return arg + 1

    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Int) raises IoError -> Int:
        comptime if Exec.IS_CANCELLABLE:
            _ = self.saw_cancellable[].fetch_add[ordering=Ordering.relaxed](1)
            var tok = exec.get_stop_token()
            if tok.stop_possible():
                _ = self.saw_stop_possible[].fetch_add[
                    ordering=Ordering.relaxed
                ](1)
            if exec.is_cancelled() or tok.stop_requested():
                raise IoError.STOPPED
            if self.trigger_at >= 0 and arg >= self.trigger_at:
                if case .some(ss) = self.trigger_stop:
                    if case .some(wp) = self.trigger_wh:
                        _ = ss[].request_stop(wp[])
                if exec.is_cancelled():
                    raise IoError.STOPPED
            _ = self.ran_after_stop[].fetch_add[ordering=Ordering.relaxed](1)
        return arg + 1


def test_p1_5_cancellable_executor_propagates_stop_token_through_fallible_stages() raises:
    """P1-5 regression: `CancellableExecutor` propagates `StopToken` through
    `TryParallel`, `TryMapStage`, `_try_map_reduce_step`, and `TracingExecutor`.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var wh = shard.worker_handle()
    var wh_ptr = Pointer(to=wh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var slot = ComputeWorkerSlot()
    var idle = Atomic[UInt8](0)
    var ctx = ComputeCtx(
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot.steal_slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ](),
    )

    # 1. TryParallel (`s1 & s2`) under CancellableExecutor: both branches receive live StopToken
    #    and mid-flight stop fired in branch 0 propagates into branch 1 / nested stages.
    var par_stop = StopSource()
    var par_stop_ptr = Pointer(to=par_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var saw_c1 = Atomic[Int](0)
    var saw_t1 = Atomic[Int](0)
    var ran1 = Atomic[Int](0)
    var b_left = _P15CancelCheckingTryStage(
        Pointer(to=saw_c1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=saw_t1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=ran1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Optional(par_stop_ptr),
        Optional(wh_ptr),
        trigger_at=0,
    )
    var b_right = _P15CancelCheckingTryStage(
        Pointer(to=saw_c1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=saw_t1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=ran1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var par_stage = TryParallel(b_left^, b_right^)
    var par_exec = cancellable(HeartbeatExecutor(ctx), par_stop.token())
    var par_stopped = False
    try:
        _ = par_stage.try_run_with(par_exec, 5)
    except e:
        par_stopped = e == IoError.STOPPED
    assert_true(
        par_stopped,
        "TryParallel branch firing StopToken must raise IoError.STOPPED",
    )
    assert_true(
        saw_c1.load[ordering=Ordering.acquire]() >= 1,
        "TryParallel branches must run with IS_CANCELLABLE=True",
    )
    assert_true(
        saw_t1.load[ordering=Ordering.acquire]() >= 1,
        (
            "TryParallel branches must receive non-empty StopToken (not"
            " StopToken())"
        ),
    )

    # 2. TryMapStage.try_run_with under CancellableExecutor: mid-chunk StopToken stops early
    var map_stop = StopSource()
    var map_stop_ptr = Pointer(to=map_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var map_calls = Atomic[Int](0)
    var map_calls_ptr = Pointer(to=map_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _map_cancel_after_4(
        x: Int,
    ) raises IoError {imm map_calls_ptr, imm map_stop_ptr, imm wh_ptr} -> Int:
        var n = (
            map_calls_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        )
        if n >= 4:
            _ = map_stop_ptr[].request_stop(wh_ptr[])
        return x * 3

    var big_items = List[Int](capacity=256)
    for i in range(256):
        big_items.append(i)

    var tmap = try_map_stage(_map_cancel_after_4, min_chunk=8)
    var map_exec = cancellable(HeartbeatExecutor(ctx), map_stop.token())
    var map_stopped = False
    try:
        _ = tmap.try_run_with(map_exec, big_items)
    except e:
        map_stopped = e == IoError.STOPPED
    assert_true(
        map_stopped,
        (
            "TryMapStage.try_run_with(CancellableExecutor) must cancel"
            " mid-execution"
        ),
    )
    assert_true(
        map_calls.load[ordering=Ordering.acquire]() < len(big_items),
        "TryMapStage must short-circuit remaining items after StopToken fires",
    )

    # 3. TryMapReduce (`_try_map_reduce_step`) under CancellableExecutor: nested TryStage
    #    must receive CancellableExecutor + live StopToken (not non-cancellable HeartbeatExecutor)
    var mr_stop = StopSource()
    var mr_stop_ptr = Pointer(to=mr_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var saw_c3 = Atomic[Int](0)
    var saw_t3 = Atomic[Int](0)
    var ran3 = Atomic[Int](0)
    var inner_stage = _P15CancelCheckingTryStage(
        Pointer(to=saw_c3).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=saw_t3).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=ran3).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Optional(mr_stop_ptr),
        Optional(wh_ptr),
        trigger_at=10,
    )

    def _sum_combine(a: Int, b: Int) raises IoError -> Int:
        return a + b

    var tmred = try_map_reduce_stage(inner_stage^, 0, _sum_combine, min_chunk=8)
    var mr_exec = cancellable(HeartbeatExecutor(ctx), mr_stop.token())
    var mr_stopped = False
    try:
        _ = tmred.try_run_with(mr_exec, big_items)
    except e:
        mr_stopped = e == IoError.STOPPED
    assert_true(
        mr_stopped,
        "_try_map_reduce_step must propagate StopToken into nested TryStage",
    )
    assert_true(
        saw_c3.load[ordering=Ordering.acquire]() >= 1,
        "nested TryStage inside TryMapReduce must run with IS_CANCELLABLE=True",
    )
    assert_true(
        saw_t3.load[ordering=Ordering.acquire]() >= 1,
        "nested TryStage inside TryMapReduce must receive live StopToken",
    )
    assert_true(
        ran3.load[ordering=Ordering.acquire]() < len(big_items),
        "nested TryStage must stop processing after StopToken fires",
    )

    # 4. TracingExecutor wrapping CancellableExecutor preserves IS_CANCELLABLE & get_stop_token()
    var tr_stop = StopSource()
    var tr_exec = tracing(cancellable(HeartbeatExecutor(ctx), tr_stop.token()))
    comptime assert type_of(tr_exec).IS_CANCELLABLE
    assert_true(tr_exec.get_stop_token().stop_possible())
    assert_false(tr_exec.is_cancelled())
    _ = tr_stop.request_stop(wh)
    assert_true(tr_exec.is_cancelled())

    _ = par_stop
    _ = map_stop
    _ = mr_stop
    _ = tr_stop
    _ = saw_c1
    _ = saw_t1
    _ = ran1
    _ = map_calls
    _ = saw_c3
    _ = saw_t3
    _ = ran3
    _ = shard
    _ = slot
    _ = idle


def test_p2_7_named_preserves_cancellable_executor() raises:
    """P2-7 regression: `Named.run_with` & `CancellableExecutor.as_untraced` preserve
    `CancellableExecutor` (`stop_token`) across both `cancellable(tracing(...))` and
    `tracing(cancellable(...))` on parallel and inline executors while emitting 1 span.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var wh = shard.worker_handle()
    var slot = ComputeWorkerSlot()
    var idle = Atomic[UInt8](0)
    var ctx = ComputeCtx(
        Pointer(to=idle).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=slot.steal_slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ](),
    )

    # 1. Verify `as_untraced()` preserves `IS_CANCELLABLE` and live `StopToken` in both nesting orders.
    var tok_src = StopSource()
    var ct_par = cancellable(tracing(HeartbeatExecutor(ctx)), tok_src.token())
    var ct_u = ct_par.as_untraced()
    comptime assert type_of(ct_u).IS_CANCELLABLE
    comptime assert not type_of(ct_u).IS_TRACING
    comptime assert type_of(ct_u).IS_PARALLEL
    assert_true(ct_u.get_stop_token().stop_possible())
    assert_false(ct_u.is_cancelled())

    var tc_par = tracing(cancellable(HeartbeatExecutor(ctx), tok_src.token()))
    var tc_u = tc_par.as_untraced()
    comptime assert type_of(tc_u).IS_CANCELLABLE
    comptime assert not type_of(tc_u).IS_TRACING
    comptime assert type_of(tc_u).IS_PARALLEL
    assert_true(tc_u.get_stop_token().stop_possible())
    assert_false(tc_u.is_cancelled())

    var ct_inl = cancellable(tracing(InlineExecutor()), tok_src.token())
    var ct_inl_u = ct_inl.as_untraced()
    comptime assert type_of(ct_inl_u).IS_CANCELLABLE
    comptime assert not type_of(ct_inl_u).IS_TRACING
    comptime assert not type_of(ct_inl_u).IS_PARALLEL
    assert_false(ct_inl_u.is_cancelled())

    _ = tok_src.request_stop(wh)
    assert_true(ct_u.is_cancelled())
    assert_true(tc_u.is_cancelled())
    assert_true(ct_inl_u.is_cancelled())

    # 2. `named["..."](reduce_stage(...))` under pre-cancelled `cancellable(tracing(HeartbeatExecutor))`
    #    and `tracing(cancellable(HeartbeatExecutor))` and `cancellable(tracing(InlineExecutor))`.
    var calls = Atomic[Int](0)
    var calls_ptr = Pointer(to=calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var wh_ptr = Pointer(to=wh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var probe_list = List[_CancelProbe](capacity=64)
    for i in range(64):
        probe_list.append(_CancelProbe(i + 1, Optional(calls_ptr), None, None))
    var raw_red = reduce_stage(
        _CancelProbe(-999, None, None, None), _probe_combine, min_chunk=8
    )
    var named_red = named["cancel_red"](raw_red)

    var pre_stop = StopSource()
    _ = pre_stop.request_stop(wh)

    # 2a. cancellable(tracing(HeartbeatExecutor))
    var e1 = cancellable(tracing(HeartbeatExecutor(ctx)), pre_stop.token())
    var r1 = named_red.run_with(e1, probe_list)
    assert_equal(r1.val, -999)
    assert_equal(calls.load[ordering=Ordering.acquire](), 0)
    assert_equal(e1.inner.span_count(), 1)
    assert_equal(String(e1.inner.spans[0].stage), "cancel_red")

    # 2b. tracing(cancellable(HeartbeatExecutor))
    var e2 = tracing(cancellable(HeartbeatExecutor(ctx), pre_stop.token()))
    var r2 = named_red.run_with(e2, probe_list)
    assert_equal(r2.val, -999)
    assert_equal(calls.load[ordering=Ordering.acquire](), 0)
    assert_equal(e2.span_count(), 1)
    assert_equal(String(e2.spans[0].stage), "cancel_red")

    # 2c. cancellable(tracing(InlineExecutor))
    var e3 = cancellable(tracing(InlineExecutor()), pre_stop.token())
    var r3 = named_red.run_with(e3, probe_list)
    assert_equal(r3.val, -999)
    assert_equal(calls.load[ordering=Ordering.acquire](), 0)
    assert_equal(e3.inner.span_count(), 1)
    assert_equal(String(e3.inner.spans[0].stage), "cancel_red")

    # 2d. Mid-flight cancellation inside `named["cancel_red_mid"](reduce_stage(...))`
    #     (`NODE_COUNT == 1`, exercises `Named.run_with` -> `exec.as_untraced()` live stop!)
    var mid_r_calls = Atomic[Int](0)
    var mid_r_calls_ptr = Pointer(to=mid_r_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mid_r_stop = StopSource()
    var mid_r_stop_ptr = Pointer(to=mid_r_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mid_probes = List[_CancelProbe](capacity=256)
    for i in range(256):
        mid_probes.append(
            _CancelProbe(
                i,
                Optional(mid_r_calls_ptr),
                Optional(mid_r_stop_ptr),
                Optional(wh_ptr),
            )
        )
    var raw_red_mid = reduce_stage(
        _CancelProbe(-999, None, None, None), _probe_combine, min_chunk=8
    )
    var named_red_mid = named["cancel_red_mid"](raw_red_mid)
    var e_mid = cancellable(tracing(HeartbeatExecutor(ctx)), mid_r_stop.token())
    _ = named_red_mid.run_with(e_mid, mid_probes)
    assert_true(mid_r_stop.stop_requested())
    assert_true(
        mid_r_calls.load[ordering=Ordering.acquire]() < 255,
        "mid-flight stop inside Named(reduce_stage) must short-circuit",
    )
    assert_equal(e_mid.inner.span_count(), 1)
    assert_equal(String(e_mid.inner.spans[0].stage), "cancel_red_mid")

    # 2e. Mid-flight cancellation inside `named["cancel_mr"](map_reduce_stage(...))`
    #     (`NODE_COUNT == 2`, forwards `exec` directly preserving cancellation & tracing)
    var nums = List[Int](capacity=256)
    for i in range(256):
        nums.append(i + 1)
    var mid_stop = StopSource()
    var mid_stop_ptr = Pointer(to=mid_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mid_calls = Atomic[Int](0)
    var mid_calls_ptr = Pointer(to=mid_calls).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mid_cancel_map(
        x: Int,
    ) {imm mid_stop_ptr, imm wh_ptr, imm mid_calls_ptr} -> Int:
        var n = (
            mid_calls_ptr[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        )
        if n >= 5:
            _ = mid_stop_ptr[].request_stop(wh_ptr[])
        return x + 1

    var map_stg = stage[Int, Int](_mid_cancel_map)
    var raw_mr = map_reduce_stage(map_stg, -777, _add2, min_chunk=8)
    var named_mr = named["cancel_mr"](raw_mr)
    var e4 = cancellable(tracing(HeartbeatExecutor(ctx)), mid_stop.token())
    _ = named_mr.run_with(e4, nums)
    assert_true(mid_stop.stop_requested())
    assert_true(
        mid_calls.load[ordering=Ordering.acquire]() < 256,
        "mid-flight stop inside Named(map_reduce_stage) must short-circuit",
    )
    assert_equal(e4.inner.span_count(), 1)
    assert_equal(String(e4.inner.spans[0].stage), "MapReduce")

    _ = mid_r_stop
    _ = mid_r_calls

    _ = tok_src
    _ = pre_stop
    _ = mid_stop
    _ = calls
    _ = mid_calls
    _ = shard
    _ = slot
    _ = idle


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
