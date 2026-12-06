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
from perno.core.stop import StopSource, StopToken
from perno.mem.clock import CalibratedClock
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.sys.arch import cpu_relax

from perno.introspect import (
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
from perno.pipeline import (
    CancellableExecutor,
    ClosureStage,
    Fn,
    HeartbeatExecutor,
    InlineExecutor,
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
    try_map_stage,
    try_pipeline_sender,
    try_stage,
    zip_stages,
)
from perno.pipeline.compt import (
    F,
    Id as ComptId,
    Spread as ComptSpread,
    Unit as ComptUnit,
    group as compt_group,
)
from perno.sched.heartbeat import ComputeCtx, ComputeWorkerSlot
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard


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
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUntrackedOrigin](),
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
            MutUntrackedOrigin
        ]()
        var if_ptr = Pointer(to=in_flight).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var par_ptr = Pointer(to=saw_parallel).unsafe_origin_cast[
            MutUntrackedOrigin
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
    comptime assert not HeartbeatExecutor[MutUntrackedOrigin].IS_TRACING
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
            MutUntrackedOrigin
        ]()
        var max_ptr = Pointer(to=max_inflight).unsafe_origin_cast[
            MutUntrackedOrigin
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
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUntrackedOrigin](),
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
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=slot).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        Pointer(to=idle).unsafe_origin_cast[MutUntrackedOrigin](),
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
