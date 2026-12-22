"""Comprehensive Test Suite for Fused GPU Pipelines (`perno_gpu.pipeline`) & LD-6 Isolation."""

from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable
from std.collections import List
from std.ffi import OwnedDLHandle
from std.math import abs, exp
from std.memory import (
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import getenv, listdir
from std.os.path import exists, isdir
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from std.time import sleep

from perno.core.combinators import Then, WithStopToken, WithTimeout, then
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import StopSource, StopToken
from perno.fiber import FiberExecutor, FiberIo
from perno.io.tcp import RecvSender, SendSender
from perno.proactor import DefaultProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.sched.worker import CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.thread import Thread

from perno_gpu import (
    DEFAULT_GPU_BLOCK_DIM,
    DEFAULT_GPU_MAX_OPS,
    MAX_KERNEL_ABI_VERSION,
    PERNO_GPU_ENABLE_MAX_DEVICE,
    BatchTicket,
    DynamicBatcher,
    FusedGpuStage,
    GpuBackendKind,
    GpuCompletionBridge,
    GpuDispatchDesc,
    GpuDispatchReceipt,
    GpuOpEntry,
    GpuOpKind,
    GpuOpTable,
    GpuPipelineExecutor,
    MaxCompletionFlag,
    MaxGpuDispatchHooks,
    MaxGpuEventPoller,
    MaxHostBuffer,
    MaxPinnedIoBuffer,
    await_gpu_pipeline,
    gpu_abs,
    gpu_accelerator_available,
    gpu_bias,
    gpu_clamp,
    gpu_identity,
    gpu_leaky_relu,
    gpu_linear,
    gpu_max_scalar,
    gpu_min_scalar,
    gpu_neg,
    gpu_relu,
    gpu_scale,
    gpu_sigmoid,
    gpu_silu,
    gpu_square,
)


# ===-----------------------------------------------------------------------===#
# Helpers & Optional Alloc Spy Binding
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pin_keep_alive(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / `__deinit__`
    before untracked-pointer or async uses complete."""
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


# ===-----------------------------------------------------------------------===#
# 1. `GpuOpEntry` / `GpuOpTable` `DevicePassable` & All Elementwise Ops
# ===-----------------------------------------------------------------------===#


def test_op_table_device_passable_and_all_ops() raises:
    comptime assert conforms_to(GpuOpEntry[DType.float32], DevicePassable)
    comptime assert conforms_to(GpuOpTable[DType.float32, 16], DevicePassable)
    comptime assert conforms_to(
        FusedGpuStage[DType.float32, 16], DevicePassable
    )
    comptime assert conforms_to(GpuOpTable[DType.float64, 8], DevicePassable)
    comptime assert conforms_to(GpuOpTable[DType.int32, 8], DevicePassable)

    # Scalar & SIMD evaluation of every opcode on Float32
    var e_nop = GpuOpEntry[DType.float32].nop()
    var e_scale = GpuOpEntry[DType.float32].scale(2.5)
    var e_bias = GpuOpEntry[DType.float32].bias(-1.5)
    var e_lin = GpuOpEntry[DType.float32].linear(3.0, 2.0)
    var e_clamp = GpuOpEntry[DType.float32].clamp(-1.0, 4.0)
    var e_relu = GpuOpEntry[DType.float32].relu()
    var e_lrelu = GpuOpEntry[DType.float32].leaky_relu(0.1)
    var e_abs = GpuOpEntry[DType.float32].abs()
    var e_neg = GpuOpEntry[DType.float32].neg()
    var e_sq = GpuOpEntry[DType.float32].square()
    var e_min = GpuOpEntry[DType.float32].min_scalar(5.0)
    var e_max = GpuOpEntry[DType.float32].max_scalar(-2.0)
    var e_sig = GpuOpEntry[DType.float32].sigmoid()
    var e_silu = GpuOpEntry[DType.float32].silu()

    var v = SIMD[DType.float32, 4](-4.0, -0.5, 0.0, 3.0)
    assert_equal(e_nop.eval_simd(v), v)
    assert_equal(e_scale.eval_simd(v), v * 2.5)
    assert_equal(e_bias.eval_simd(v), v - 1.5)
    assert_equal(e_lin.eval_simd(v), v * 3.0 + 2.0)
    assert_equal(
        e_clamp.eval_simd(v), SIMD[DType.float32, 4](-1.0, -0.5, 0.0, 3.0)
    )
    assert_equal(
        e_relu.eval_simd(v), SIMD[DType.float32, 4](0.0, 0.0, 0.0, 3.0)
    )
    assert_almost_equal(Float64(e_lrelu.eval_simd(v)[0]), -0.4, atol=1e-5)
    assert_almost_equal(Float64(e_lrelu.eval_simd(v)[3]), 3.0, atol=1e-5)
    assert_equal(e_abs.eval_simd(v), SIMD[DType.float32, 4](4.0, 0.5, 0.0, 3.0))
    assert_equal(
        e_neg.eval_simd(v), SIMD[DType.float32, 4](4.0, 0.5, 0.0, -3.0)
    )
    assert_equal(
        e_sq.eval_simd(v), SIMD[DType.float32, 4](16.0, 0.25, 0.0, 9.0)
    )
    assert_equal(
        e_min.eval_simd(SIMD[DType.float32, 4](-1.0, 5.0, 7.0, 2.0)),
        SIMD[DType.float32, 4](-1.0, 5.0, 5.0, 2.0),
    )
    assert_equal(
        e_max.eval_simd(SIMD[DType.float32, 4](-5.0, -2.0, 0.0, 3.0)),
        SIMD[DType.float32, 4](-2.0, -2.0, 0.0, 3.0),
    )

    var sig_out = e_sig.eval_simd(SIMD[DType.float32, 4](0.0, 1.0, -1.0, 2.0))
    assert_almost_equal(Float64(sig_out[0]), 0.5, atol=1e-6)
    assert_almost_equal(
        Float64(sig_out[1]), 1.0 / (1.0 + exp(Float64(-1.0))), atol=1e-5
    )
    var silu_out = e_silu.eval_simd(SIMD[DType.float32, 4](0.0, 2.0, -2.0, 1.0))
    assert_almost_equal(Float64(silu_out[0]), 0.0, atol=1e-6)
    assert_almost_equal(
        Float64(silu_out[1]), 2.0 / (1.0 + exp(Float64(-2.0))), atol=1e-5
    )

    # Verify Int32 & Float64 dtypes and device-kernel `eval_element_at`
    var i_stage = (
        gpu_scale[DType.int32](3)
        | gpu_bias[DType.int32](-5)
        | gpu_abs[DType.int32]()
        | gpu_clamp[DType.int32](0, 10)
    )
    assert_equal(i_stage.op_count(), 4)
    var i_src = MaxHostBuffer[DType.int32](5)
    var i_dst = MaxHostBuffer[DType.int32](5)
    i_src[0] = -2  # -6 - 5 = -11 -> abs 11 -> clamp 10
    i_src[1] = 0  # 0 - 5 = -5 -> abs 5 -> clamp 5
    i_src[2] = 2  # 6 - 5 = 1 -> abs 1 -> clamp 1
    i_src[3] = 5  # 15 - 5 = 10 -> abs 10 -> clamp 10
    i_src[4] = 8  # 24 - 5 = 19 -> abs 19 -> clamp 10

    var i_src_p = (
        i_src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    for tid in range(8):
        # Deliberately test tid >= n bounds guard
        i_stage.table().eval_element_at(i_src_p, i_dst.unsafe_ptr(), tid, 5)
    assert_equal(i_dst[0], Int32(10))
    assert_equal(i_dst[1], Int32(5))
    assert_equal(i_dst[2], Int32(1))
    assert_equal(i_dst[3], Int32(10))
    assert_equal(i_dst[4], Int32(10))

    var d_stage = (
        gpu_linear[DType.float64](0.5, 1.25) | gpu_square[DType.float64]()
    )
    assert_almost_equal(d_stage.eval_scalar(3.5), 9.0, atol=1e-12)

    # Writable formatting sanity
    var s = String(i_stage)
    assert_true("SCALE(3)" in s)
    assert_true("CLAMP(0, 10)" in s)
    _ = i_src^
    _ = i_dst^


# ===-----------------------------------------------------------------------===#
# 2. `FusedGpuStage` `|` Composition, Comptime Build, Overflow & `.optimize()`
# ===-----------------------------------------------------------------------===#


def test_fused_gpu_stage_pipe_composition_comptime_and_optimize() raises:
    # Comptime fused stage construction (0 runtime init overhead)
    comptime CT_STAGE = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](1.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 10.0)
    )
    comptime assert CT_STAGE.op_count() == 4
    comptime assert CT_STAGE.eval_scalar(-2.0) == Float32(0.0)
    comptime assert CT_STAGE.eval_scalar(2.0) == Float32(5.0)
    comptime assert CT_STAGE.eval_scalar(8.0) == Float32(10.0)
    var ct_stage = materialize[CT_STAGE]()
    assert_almost_equal(Float64(ct_stage.eval_scalar(-2.0)), 0.0, atol=1e-6)
    assert_almost_equal(Float64(ct_stage.eval_scalar(2.0)), 5.0, atol=1e-6)
    assert_almost_equal(Float64(ct_stage.eval_scalar(8.0)), 10.0, atol=1e-6)

    # Fluent builder + raw GpuOpEntry `|` composition
    var fluent = gpu_identity[DType.float32]().then_scale(2.0).then_bias(
        1.0
    ).then_relu() | GpuOpEntry[DType.float32].clamp(0.0, 10.0)
    assert_equal(fluent, ct_stage)

    # Overflow protection via `try_fuse` on small MAX_OPS=3
    var s3 = (
        gpu_scale[DType.float32, 3](2.0)
        | gpu_bias[DType.float32, 3](1.0)
        | gpu_relu[DType.float32, 3]()
    )
    assert_equal(s3.op_count(), 3)
    with assert_raises():
        _ = s3.try_fuse(gpu_neg[DType.float32, 3]())

    # Algebraic affine folding via `.optimize()`
    var unopt = (
        FusedGpuStage[DType.float32](GpuOpEntry[DType.float32].nop())
        | gpu_scale[DType.float32](2.0)
        | gpu_scale[DType.float32](3.0)
        | gpu_bias[DType.float32](1.0)
        | gpu_bias[DType.float32](4.0)
        | gpu_relu[DType.float32]()
        | gpu_linear[DType.float32](0.5, 2.0)
        | gpu_scale[DType.float32](4.0)
    )
    assert_equal(unopt.op_count(), 8)
    var opt = unopt.optimize()
    # Folded: LINEAR(6.0, 5.0) | RELU | LINEAR(2.0, 8.0) -> 3 ops
    assert_equal(opt.op_count(), 3)
    assert_equal(opt.table()[0].kind, GpuOpKind.LINEAR)
    assert_equal(opt.table()[1].kind, GpuOpKind.RELU)
    assert_equal(opt.table()[2].kind, GpuOpKind.LINEAR)

    var samples: List[Float32] = [-5.0, -1.0, -0.5, 0.0, 1.5, 4.25]
    for i in range(len(samples)):
        var x = samples[i]
        assert_almost_equal(
            Float64(opt.eval_scalar(x)),
            Float64(unopt.eval_scalar(x)),
            atol=1e-5,
        )


# ===-----------------------------------------------------------------------===#
# 3. Single-Dispatch Fusion Over 4096B DMA `MaxHostBuffer`s & Odd Lengths
# ===-----------------------------------------------------------------------===#


def test_single_dispatch_4096b_dma_buffers_odd_lengths_and_zero_alloc() raises:
    var stage = (
        gpu_scale[DType.float32](1.5)
        | gpu_bias[DType.float32](-2.0)
        | gpu_leaky_relu[DType.float32](0.25)
        | gpu_square[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 50.0)
    )
    assert_equal(stage.op_count(), 5)

    var lengths: List[Int] = [0, 1, 3, 7, 15, 16, 17, 63, 64, 65, 1023, 4097]
    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_INLINE
    )
    var expected_dispatches = 0
    var expected_elems = 0

    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    if getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1":
        assert_true(
            spy,
            "PERNO_REQUIRE_ALLOC_SPY=1 set but alloc_spy library is not loaded",
        )

    for li in range(len(lengths)):
        var n = lengths[li]
        var src = MaxHostBuffer[DType.float32](n)
        var dst = MaxHostBuffer[DType.float32](n)
        var inplace = MaxHostBuffer[DType.float32](n)

        # Verify 4096B DMA alignment on every host buffer
        assert_equal(UInt(Int(src.unsafe_ptr())) & UInt(4095), UInt(0))
        assert_equal(UInt(Int(dst.unsafe_ptr())) & UInt(4095), UInt(0))

        for i in range(n):
            var v = Float32(i % 29) - 10.0
            src[i] = v
            inplace[i] = v

        if spy:
            var reset_fn = dl.get_function[NoneType](
                "perno_alloc_spy_thread_reset"
            ) if thread_spy else dl.get_function[NoneType](
                "perno_alloc_spy_reset"
            )
            reset_fn()

        var receipt = exec.execute_host_buffers(stage, src, dst)
        stage.apply_host_buffer_in_place(inplace)

        if spy:
            var count_fn = dl.get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if thread_spy else dl.get_function[UInt64](
                "perno_alloc_spy_count"
            )
            assert_equal(
                count_fn(),
                UInt64(0),
                "fused host-DMA dispatch must perform 0 heap allocations",
            )

        expected_dispatches += 1
        expected_elems += n
        assert_equal(receipt.elem_count, n)
        assert_equal(receipt.ops_fused, 5)
        assert_equal(receipt.dispatch_count, 1)
        assert_equal(receipt.backend, GpuBackendKind.HOST_DMA_INLINE)

        for i in range(n):
            var ref_val = stage.eval_scalar(src[i])
            assert_almost_equal(Float64(dst[i]), Float64(ref_val), atol=1e-5)
            assert_almost_equal(
                Float64(inplace[i]), Float64(ref_val), atol=1e-5
            )

        _ = src^
        _ = dst^
        _ = inplace^

    var st = exec.stats()
    assert_equal(st.total_dispatches, expected_dispatches)
    assert_equal(st.total_ops_fused, expected_dispatches * 5)
    assert_equal(st.total_elements, expected_elems)
    assert_equal(st.max_chain_len, 5)
    assert_equal(st.blocking_sync_calls, 0)

    # Length mismatch raises cleanly
    var b4 = MaxHostBuffer[DType.float32](4)
    var b8 = MaxHostBuffer[DType.float32](8)
    with assert_raises():
        _ = exec.execute_host_buffers(stage, b4, b8)
    _ = b4^
    _ = b8^
    _ = exec


# ===-----------------------------------------------------------------------===#
# 4. Deterministic `SimProactor` + `GpuCompletionBridge` Non-Blocking Poll
# ===-----------------------------------------------------------------------===#


struct _PipeDoneLog(Defaultable, not Movable):
    var done_count: Atomic[Int]
    var last_tag: Atomic[UInt32]

    def __init__(out self):
        self.done_count = Atomic[Int](0)
        self.last_tag = Atomic[UInt32](0)


struct _PipeTrackedOp(not Movable):
    var header: IntrusiveOpHeader
    var log: MutPointer[_PipeDoneLog, MutUnsafeUntrackedOrigin]
    var tag: UInt32

    def __init__(
        out self,
        log: MutPointer[_PipeDoneLog, MutUnsafeUntrackedOrigin],
        tag: UInt32,
    ):
        self.header = IntrusiveOpHeader(OpKind.POLL, _pipe_tracked_cb, tag)
        self.log = log
        self.tag = tag


def _pipe_tracked_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var self_ptr = op.unsafe_bitcast[_PipeTrackedOp]()
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE
    self_ptr[].log[].last_tag.store[ordering=Ordering.release](self_ptr[].tag)
    _ = self_ptr[].log[].done_count.fetch_add[ordering=Ordering.release](1)


def test_sim_proactor_deferred_nonblocking_poll_via_bridge() raises:
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_DEFERRED
    )

    var stage1 = gpu_scale[DType.float32](2.0) | gpu_bias[DType.float32](1.0)
    var stage2 = (
        gpu_linear[DType.float32](-1.0, 5.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 4.0)
    )

    var src1 = MaxHostBuffer[DType.float32](64)
    var dst1 = MaxHostBuffer[DType.float32](64)
    var src2 = MaxHostBuffer[DType.float32](64)
    var dst2 = MaxHostBuffer[DType.float32](64)
    for i in range(64):
        src1[i] = Float32(i)
        src2[i] = Float32(i % 10)

    var log = _PipeDoneLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var op1 = _PipeTrackedOp(log_ptr, UInt32(11))
    var op2 = _PipeTrackedOp(log_ptr, UInt32(22))
    var op1_ptr = Pointer(to=op1.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var op2_ptr = Pointer(to=op2.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var pending1 = exec.submit_deferred(stage1, src1, dst1, bridge, op1_ptr)
    var pending2 = exec.submit_deferred(stage2, src2, dst2, bridge, op2_ptr)
    assert_equal(bridge.pending_count(), 2)
    assert_false(pending1.is_ready())
    assert_false(pending2.is_ready())

    # Non-blocking reactor ticks while GPU work is in flight
    _ = shard.run_one_tick()
    _ = shard.run_one_tick()
    assert_equal(log.done_count.load[ordering=Ordering.acquire](), 0)
    assert_equal(bridge.pending_count(), 2)

    # Complete job 2 out of order; only op2 completes on next Step C poll
    pending2.complete()
    assert_true(pending2.is_ready())
    assert_false(pending1.is_ready())
    _ = shard.run_one_tick()
    assert_equal(log.done_count.load[ordering=Ordering.acquire](), 1)
    assert_equal(log.last_tag.load[ordering=Ordering.acquire](), UInt32(22))
    assert_equal(bridge.pending_count(), 1)
    for i in range(64):
        assert_almost_equal(
            Float64(dst2[i]), Float64(stage2.eval_scalar(src2[i])), atol=1e-5
        )

    # Complete job 1; next tick drains bridge cleanly
    pending1.complete()
    _ = shard.run_one_tick()
    assert_equal(log.done_count.load[ordering=Ordering.acquire](), 2)
    assert_equal(log.last_tag.load[ordering=Ordering.acquire](), UInt32(11))
    assert_equal(bridge.pending_count(), 0)
    for i in range(64):
        assert_almost_equal(
            Float64(dst1[i]), Float64(stage1.eval_scalar(src1[i])), atol=1e-5
        )

    var st = exec.stats()
    assert_equal(st.total_dispatches, 2)
    assert_equal(st.total_ops_fused, 5)
    assert_equal(st.blocking_sync_calls, 0)

    _pin_keep_alive(
        Pointer(to=op1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = pending1^
    _ = pending2^
    _ = src1^
    _ = dst1^
    _ = src2^
    _ = dst2^
    _ = exec
    _ = bridge^
    _ = shard


# ===-----------------------------------------------------------------------===#
# 5. Off-Reactor Async Worker + Parked `KqueueProactor` + Layer-0 P2300 Sender
# ===-----------------------------------------------------------------------===#


def _receipt_summary(var r: GpuDispatchReceipt) -> Int:
    return r.elem_count * 10 + r.ops_fused


def test_async_worker_parked_kqueue_shard_and_p2300_sender() raises:
    comptime N = 4096
    var stage = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](-3.0)
        | gpu_relu[DType.float32]()
        | gpu_linear[DType.float32](0.5, 1.0)
        | gpu_clamp[DType.float32](0.0, 12.0)
    )

    var src = MaxHostBuffer[DType.float32](N)
    var dst = MaxHostBuffer[DType.float32](N)
    for i in range(N):
        src[i] = Float32(i % 41) - 10.0

    comptime if CompilationTarget.is_macos():
        var shard = CoreShard[KqueueProactor](
            shard_id=UInt16(0), minimal_spin=True
        )
        var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
        var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

        var exec = GpuPipelineExecutor[DType.float32](
            GpuBackendKind.HOST_DMA_ASYNC_WORKER
        )

        # Direct P2300 Sender execution through CoreShard.block_on (woken via Doorbell + TickPollHook)
        var receipt = shard.block_on(
            exec.submit_sender(stage, src, dst, bridge_ptr, ring_doorbell=True)
        )
        assert_equal(receipt.elem_count, N)
        assert_equal(receipt.ops_fused, 5)
        assert_equal(receipt.dispatch_count, 1)
        assert_equal(receipt.backend, GpuBackendKind.HOST_DMA_ASYNC_WORKER)
        assert_equal(bridge.pending_count(), 0)
        for i in range(N):
            assert_almost_equal(
                Float64(dst[i]),
                Float64(stage.eval_scalar(src[i])),
                atol=1e-5,
            )

        # Compose GpuPipelineSender directly into Layer-0 `Then` combinator!
        var dst2 = MaxHostBuffer[DType.float32](N)
        var combined_score = shard.block_on(
            Then(
                exec.submit_sender(
                    stage, dst, dst2, bridge_ptr, ring_doorbell=True
                ),
                _receipt_summary,
            )
        )
        assert_equal(combined_score, N * 10 + 5)
        for i in range(N):
            assert_almost_equal(
                Float64(dst2[i]),
                Float64(stage.eval_scalar(dst[i])),
                atol=1e-5,
            )

        var st = exec.stats()
        assert_equal(st.total_dispatches, 2)
        assert_equal(st.total_ops_fused, 10)
        assert_equal(st.async_submissions, 2)
        assert_equal(st.blocking_sync_calls, 0)

        exec.shutdown()
        _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
        _ = dst2^
        _ = bridge^
        _ = shard
    else:
        var shard = CoreShard[SimProactor](shard_id=UInt16(0))
        var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
        var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

        var exec = GpuPipelineExecutor[DType.float32](
            GpuBackendKind.HOST_DMA_ASYNC_WORKER
        )
        var receipt = shard.block_on(
            exec.submit_sender(stage, src, dst, bridge_ptr, ring_doorbell=True)
        )
        assert_equal(receipt.elem_count, N)
        assert_equal(receipt.ops_fused, 5)
        for i in range(N):
            assert_almost_equal(
                Float64(dst[i]),
                Float64(stage.eval_scalar(src[i])),
                atol=1e-5,
            )
        exec.shutdown()
        _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
        _ = bridge^
        _ = shard

    _ = src^
    _ = dst^


# ===-----------------------------------------------------------------------===#
# 6. `WithTimeout` & `WithStopToken` Cooperative Cancellation on Pending GPU Op
# ===-----------------------------------------------------------------------===#


def test_p2300_with_timeout_and_stop_token_cancel_gpu_pipeline() raises:
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_DEFERRED
    )
    var stage = gpu_scale[DType.float32](3.0) | gpu_relu[DType.float32]()
    var src = MaxHostBuffer[DType.float32](32)
    var dst = MaxHostBuffer[DType.float32](32)
    var deferred_flag = MaxCompletionFlag()

    # Case 1: Deferred GPU submission never signals -> WithTimeout fires over SimProactor virtual clock!
    var timed_out = False
    try:
        _ = shard.block_on(
            WithTimeout(
                exec.submit_sender(
                    stage,
                    src,
                    dst,
                    bridge_ptr,
                    ring_doorbell=False,
                    completion_flag=Optional(deferred_flag.copy()),
                ),
                Duration.ms(5),
            )
        )
    except:
        timed_out = True

    assert_true(timed_out, "WithTimeout must cancel stalled deferred GPU op")
    assert_equal(bridge.pending_count(), 0)

    # Late GPU completion signal after cancellation must be harmless (0 UAF, 0 crash)
    deferred_flag.signal(UInt64(999))
    _ = shard.run_one_tick()
    assert_equal(bridge.pending_count(), 0)

    # Case 2: Pre-stopped StopToken skips dispatch entirely (0 extra dispatches)
    var dispatches_before = exec.stats().total_dispatches
    var stop_src = StopSource()
    var dummy_now: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=dummy_now))
    _ = stop_src.request_stop(wh)

    var was_stopped = False
    try:
        _ = shard.block_on(
            WithStopToken(
                exec.submit_sender(stage, src, dst, bridge_ptr),
                stop_src.token(),
            )
        )
    except:
        was_stopped = True

    assert_true(was_stopped, "pre-stopped token must cancel before dispatch")
    assert_equal(exec.stats().total_dispatches, dispatches_before)
    assert_equal(bridge.pending_count(), 0)

    _pin_keep_alive(
        Pointer(to=stop_src)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _ = stop_src
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = deferred_flag^
    _ = src^
    _ = dst^
    _ = exec
    _ = bridge^
    _ = shard


# ===-----------------------------------------------------------------------===#
# 7. Guarded `MAX_DEVICE_HOOK` Dispatch Path & Unconfigured Error Handling
# ===-----------------------------------------------------------------------===#


struct _MockMaxStreamDevice(Defaultable, not Movable):
    """Test double modeling a MAX `DeviceContext`/`DeviceStream` non-blocking enqueue.
    """

    var launches: Int
    var last_grid_dim: Int
    var last_block_dim: Int
    var last_elem_count: Int
    var last_ops_fused: Int
    var last_dma_aligned: Bool
    var last_abi_version: UInt32
    var blocking_syncs: Int

    def __init__(out self):
        self.launches = 0
        self.last_grid_dim = 0
        self.last_block_dim = 0
        self.last_elem_count = 0
        self.last_ops_fused = 0
        self.last_dma_aligned = False
        self.last_abi_version = 0
        self.blocking_syncs = 0


def _mock_max_stream_dispatch_f32(
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    desc: ImmPointer[
        GpuDispatchDesc[DType.float32, DEFAULT_GPU_MAX_OPS],
        ImmUnsafeUntrackedOrigin,
    ],
) -> Int32:
    """Simulates a MAX GPU 1D kernel grid launch using `GpuOpTable.eval_element_at`.

    Strictly non-blocking: records launch metadata, evaluates the fused kernel
    body for each `(block_idx * block_dim + thread_idx)`, and signals
    `desc[].completion_flag.signal(desc[].target_signal)` without ever calling
    `DeviceEvent.synchronize()`.
    """
    var dev = raw_ctx.unsafe_bitcast[_MockMaxStreamDevice]()
    dev[].launches += 1
    dev[].last_grid_dim = desc[].grid_dim
    dev[].last_block_dim = desc[].block_dim
    dev[].last_elem_count = desc[].elem_count
    dev[].last_ops_fused = desc[].table.op_count()
    dev[].last_dma_aligned = desc[].is_dma_aligned()
    dev[].last_abi_version = desc[].abi_version

    # Simulate 1D GPU grid execution (`tid = block_idx.x * block_dim.x + thread_idx.x`)
    var total_threads = desc[].grid_dim * desc[].block_dim
    for tid in range(total_threads):
        desc[].table.eval_element_at(
            desc[].src_ptr, desc[].dst_ptr, tid, desc[].elem_count
        )

    # Stream completion signals `CompletionFlag` (never blocks reactor)
    desc[].completion_flag.signal(desc[].target_signal)
    return Int32(0)


def test_guarded_max_device_hook_dispatch_and_unconfigured_error() raises:
    # Default Mojo-only build keeps PERNO_GPU_ENABLE_MAX_DEVICE == False
    assert_false(PERNO_GPU_ENABLE_MAX_DEVICE)
    _ = gpu_accelerator_available()

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var stage = (
        gpu_scale[DType.float32](0.5)
        | gpu_bias[DType.float32](2.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 5.0)
    )
    var src = MaxHostBuffer[DType.float32](300)
    var dst = MaxHostBuffer[DType.float32](300)
    for i in range(300):
        src[i] = Float32(i % 20) - 8.0

    # 1. Unconfigured MAX_DEVICE_HOOK fails cleanly with NOT_SUPPORTED
    var uncfg_exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.MAX_DEVICE_HOOK
    )
    with assert_raises():
        _ = shard.block_on(
            uncfg_exec.submit_sender(stage, src, dst, bridge_ptr)
        )
    assert_equal(bridge.pending_count(), 0)
    _ = uncfg_exec

    # 2. Configured MAX_DEVICE_HOOK dispatches single fused op-table kernel
    var mock_dev = _MockMaxStreamDevice()
    var dev_ptr = Pointer(to=mock_dev).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(dev_ptr.unsafe_bitcast[NoneType]())

    var hooks = MaxGpuDispatchHooks[DType.float32, DEFAULT_GPU_MAX_OPS](
        dispatch_fn=_mock_max_stream_dispatch_f32,
        device_ctx=dev_ptr.unsafe_bitcast[NoneType](),
        block_dim=128,
    )
    var max_exec = GpuPipelineExecutor[DType.float32](hooks)
    assert_equal(max_exec.backend_kind(), GpuBackendKind.MAX_DEVICE_HOOK)
    assert_equal(max_exec.block_dim(), 128)

    var receipt = shard.block_on(
        max_exec.submit_sender(stage, src, dst, bridge_ptr)
    )
    assert_equal(receipt.elem_count, 300)
    assert_equal(receipt.ops_fused, 4)
    assert_equal(receipt.dispatch_count, 1)
    assert_equal(receipt.backend, GpuBackendKind.MAX_DEVICE_HOOK)

    assert_equal(mock_dev.launches, 1)
    assert_equal(mock_dev.last_block_dim, 128)
    assert_equal(mock_dev.last_grid_dim, 3)  # ceildiv(300, 128) == 3
    assert_equal(mock_dev.last_elem_count, 300)
    assert_equal(mock_dev.last_ops_fused, 4)
    assert_true(mock_dev.last_dma_aligned)
    assert_equal(mock_dev.last_abi_version, MAX_KERNEL_ABI_VERSION)
    assert_equal(mock_dev.blocking_syncs, 0)

    for i in range(300):
        assert_almost_equal(
            Float64(dst[i]), Float64(stage.eval_scalar(src[i])), atol=1e-5
        )

    var st = max_exec.stats()
    assert_equal(st.total_dispatches, 1)
    assert_equal(st.external_hook_dispatches, 1)
    assert_equal(st.blocking_sync_calls, 0)
    assert_equal(bridge.pending_count(), 0)

    _pin_keep_alive(dev_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = src^
    _ = dst^
    _ = max_exec
    _ = bridge^
    _ = shard


# ===-----------------------------------------------------------------------===#
# 8. End-to-End NIC DMA (`MaxPinnedIoBuffer`) -> Fused GPU -> NIC DMA Flow
# ===-----------------------------------------------------------------------===#


def test_nic_dma_to_fused_gpu_pipeline_to_nic_sim_proactor() raises:
    comptime ELEMS = 64
    comptime BYTES = ELEMS * 4  # Float32

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var proactor_ptr = shard.proactor_ptr()
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var pair = proactor_ptr[].create_socket_pair()
    var client_fd = pair[0]
    var server_fd = pair[1]

    var tx_host = MaxHostBuffer[DType.float32](ELEMS)
    var gpu_in = MaxHostBuffer[DType.float32](ELEMS)
    var gpu_out = MaxHostBuffer[DType.float32](ELEMS)
    var rx_host = MaxHostBuffer[DType.float32](ELEMS)
    for i in range(ELEMS):
        tx_host[i] = Float32(i) - 20.0

    var tx_io = MaxPinnedIoBuffer.from_host_buffer(tx_host)
    var gpu_in_io = MaxPinnedIoBuffer.from_host_buffer(gpu_in)
    var gpu_out_io = MaxPinnedIoBuffer.from_host_buffer(gpu_out)
    var rx_io = MaxPinnedIoBuffer.from_host_buffer(rx_host)

    # 1. Client sends raw Float32 payload -> Server receives directly into 4096B GPU-pinned buffer
    var n1 = shard.block_on(
        SendSender[SimProactor](
            proactor_ptr,
            client_fd,
            tx_io.io_ptr().unsafe_mut_cast[False](),
            BYTES,
        )
    )
    assert_equal(n1, BYTES)
    var n2 = shard.block_on(
        RecvSender[SimProactor](
            proactor_ptr,
            server_fd,
            gpu_in_io.io_ptr(),
            BYTES,
        )
    )
    assert_equal(n2, BYTES)

    # 2. Server runs single-dispatch fused GPU pipeline asynchronously via CoreShard reactor
    var stage = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](5.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 40.0)
    )
    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )
    var receipt = shard.block_on(
        exec.submit_sender(stage, gpu_in, gpu_out, bridge_ptr)
    )
    assert_equal(receipt.elem_count, ELEMS)
    assert_equal(receipt.ops_fused, 4)

    # 3. Server sends transformed 4096B GPU-pinned output back over NIC -> Client verifies
    var n3 = shard.block_on(
        SendSender[SimProactor](
            proactor_ptr,
            server_fd,
            gpu_out_io.io_ptr().unsafe_mut_cast[False](),
            BYTES,
        )
    )
    assert_equal(n3, BYTES)
    var n4 = shard.block_on(
        RecvSender[SimProactor](
            proactor_ptr,
            client_fd,
            rx_io.io_ptr(),
            BYTES,
        )
    )
    assert_equal(n4, BYTES)

    for i in range(ELEMS):
        assert_almost_equal(
            Float64(rx_host[i]),
            Float64(stage.eval_scalar(tx_host[i])),
            atol=1e-5,
        )

    assert_true(proactor_ptr[].verify_zero_leaks())
    assert_equal(exec.stats().blocking_sync_calls, 0)
    exec.shutdown()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = tx_io^
    _ = gpu_in_io^
    _ = gpu_out_io^
    _ = rx_io^
    _ = tx_host^
    _ = gpu_in^
    _ = gpu_out^
    _ = rx_host^
    _ = bridge^
    _ = shard


# ===-----------------------------------------------------------------------===#
# 9. Automated `LD-6` & Non-Blocking Reactor Invariant Check
# ===-----------------------------------------------------------------------===#


def _has_forbidden_max_import(src: String) -> Bool:
    if "max" not in src:
        return False
    var lines = src.split("\n")
    for raw_line in lines:
        var line = String(raw_line).strip()
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        if (
            line.startswith("import max.")
            or line == "import max"
            or line.startswith("import max ")
            or line.startswith("from max.")
            or line.startswith("from max ")
        ):
            return True
    return False


def _has_blocking_device_sync_call(src: String) -> Bool:
    if ".synchronize(" not in src:
        return False
    var lines = src.split("\n")
    var in_docstring = False
    for raw_line in lines:
        var line = String(raw_line).strip()
        if line.startswith('"""'):
            if line.byte_length() == 3 or not line.endswith('"""'):
                in_docstring = not in_docstring
            continue
        if in_docstring or line.startswith("#"):
            continue
        if ".synchronize(" in line:
            return True
    return False


def _collect_mojo_files(root: String) raises -> List[String]:
    var out = List[String]()
    var stack = List[String]()
    stack.append(root)
    while len(stack) > 0:
        var dir_path = stack.pop()
        for entry in listdir(dir_path):
            var full = String(t"{dir_path}/{entry}")
            if isdir(full):
                stack.append(full^)
            elif entry.endswith(".mojo"):
                out.append(full^)
    return out^


def _has_forbidden_python_import(src: String) -> Bool:
    if "python" not in src:
        return False
    var lines = src.split("\n")
    for raw_line in lines:
        var line = String(raw_line).strip()
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        if (
            line.startswith("from std.python")
            or line.startswith("import std.python")
            or line.startswith("from python")
            or line.startswith("import python")
        ):
            return True
    return False


def _has_private_subtree_hook(src: String) -> Bool:
    return "def _subtree(" in src


def test_ld6_zero_max_imports_and_zero_blocking_sync() raises:
    var perno_root = String("perno") if exists("perno") else String(
        "/Users/samuel/coding/mojo/perno/perno"
    )
    var perno_files = _collect_mojo_files(perno_root)
    var checked_core = 0
    for p in perno_files:
        var src: String
        with open(p, "r") as f:
            src = f.read()
        assert_false(
            _has_forbidden_max_import(src),
            String(t"LD-6 violation: forbidden `max` import in {p}"),
        )
        assert_false(
            _has_forbidden_python_import(src),
            String(t"Gap 13.5 violation: forbidden `python` import in {p}"),
        )
        assert_false(
            _has_private_subtree_hook(src),
            String(t"Gap 11.1 violation: private `_subtree` hook in {p}"),
        )
        checked_core += 1
    assert_true(checked_core >= 25, "expected >= 25 core perno/*.mojo files")

    var gpu_root = String("perno_gpu/perno_gpu") if exists(
        "perno_gpu/perno_gpu"
    ) else String("/Users/samuel/coding/mojo/perno/perno_gpu/perno_gpu")
    var gpu_files = _collect_mojo_files(gpu_root)
    var checked_gpu = 0
    for p in gpu_files:
        var src: String
        with open(p, "r") as f:
            src = f.read()
        assert_false(
            _has_blocking_device_sync_call(src),
            String(
                t"Reactor invariant violation: blocking `.synchronize()` call"
                t" in {p}"
            ),
        )
        assert_false(
            _has_private_subtree_hook(src),
            String(t"Gap 11.1 violation: private `_subtree` hook in {p}"),
        )
        checked_gpu += 1
    assert_true(checked_gpu >= 5, "expected >= 5 perno_gpu/*.mojo files")

    # Verify detectors themselves
    assert_true(
        _has_forbidden_max_import("from max.gpu.host import DeviceContext\n")
    )
    assert_true(_has_forbidden_python_import("from std.python import Python\n"))
    assert_true(_has_blocking_device_sync_call("    event.synchronize()\n"))
    assert_false(_has_blocking_device_sync_call("# event.synchronize()\n"))


def _run_asap_no_keepalive_sim(
    src: MaxHostBuffer[DType.float32], dst: MaxHostBuffer[DType.float32]
) raises -> GpuDispatchReceipt:
    """Deliberately omits all manual `_ = exec` / `_ = bridge^` / `_pin_keep_alive`.

    Compile-time `exec_origin` and `bridge_origin` on `GpuPipelineSender` and
    `GpuPipelineOp` (`BL-07`) MUST keep both `exec` and `bridge` alive across
    `shard.block_on(sender^)` even under aggressive `-O3` ASAP destruction.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )
    var stage = gpu_scale[DType.float32](3.0) | gpu_bias[DType.float32](1.0)
    var sender = exec.submit_sender(stage, src, dst, bridge)
    return shard.block_on(sender^)


def _run_asap_no_keepalive_then_kqueue(
    src: MaxHostBuffer[DType.float32], dst: MaxHostBuffer[DType.float32]
) raises -> Int:
    """Same zero-keep-alive ASAP test through `Then(...)` on parked `KqueueProactor`.
    """
    comptime if CompilationTarget.is_macos():
        var shard = CoreShard[KqueueProactor](
            shard_id=UInt16(0), minimal_spin=True
        )
        var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
        shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
        var exec = GpuPipelineExecutor[DType.float32](
            GpuBackendKind.HOST_DMA_ASYNC_WORKER
        )
        var stage = (
            gpu_scale[DType.float32](2.0)
            | gpu_bias[DType.float32](-1.0)
            | gpu_relu[DType.float32]()
        )
        var sender = exec.submit_sender(stage, src, dst, bridge)
        return shard.block_on(Then(sender^, _receipt_summary))
    else:
        var shard = CoreShard[SimProactor](shard_id=UInt16(0))
        var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
        shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
        var exec = GpuPipelineExecutor[DType.float32](
            GpuBackendKind.HOST_DMA_ASYNC_WORKER
        )
        var stage = (
            gpu_scale[DType.float32](2.0)
            | gpu_bias[DType.float32](-1.0)
            | gpu_relu[DType.float32]()
        )
        var sender = exec.submit_sender(stage, src, dst, bridge)
        return shard.block_on(Then(sender^, _receipt_summary))


def test_asap_origin_tracking_no_manual_keep_alive_bl07() raises:
    """BL-07 regression: `GpuPipelineSender` tracks `exec_origin` & `bridge_origin` with 0 UAF at -O3.
    """
    comptime N = 128
    var src = MaxHostBuffer[DType.float32](N)
    var dst = MaxHostBuffer[DType.float32](N)
    for i in range(N):
        src[i] = Float32(i) - 10.0

    # Repeat 8 times to catch any heap UAF / unjoined thread / stack slot reuse at -O2/-O3
    for _ in range(8):
        var receipt = _run_asap_no_keepalive_sim(src, dst)
        assert_equal(receipt.elem_count, N)
        assert_equal(receipt.ops_fused, 2)
        assert_equal(receipt.dispatch_count, 1)
        assert_equal(receipt.backend, GpuBackendKind.HOST_DMA_ASYNC_WORKER)
        for i in range(N):
            assert_almost_equal(
                Float64(dst[i]),
                Float64(src[i] * 3.0 + 1.0),
                atol=1e-5,
            )

    var score = _run_asap_no_keepalive_then_kqueue(src, dst)
    assert_equal(score, N * 10 + 3)
    for i in range(N):
        var raw = src[i] * 2.0 - 1.0
        var expected = raw if raw > Float32(0.0) else Float32(0.0)
        assert_almost_equal(Float64(dst[i]), Float64(expected), atol=1e-5)

    _ = src^
    _ = dst^


def test_wave3_native_enum_abi_and_dispatch_desc_waker() raises:
    """Verifies Gap 11.1 native `__enum` ABI (`size_of == 1`) & Gap 13.1 `GpuDispatchDesc` waker/doorbell.
    """
    comptime assert size_of[GpuOpKind]() == 1
    comptime assert size_of[GpuBackendKind]() == 1
    assert_equal(GpuOpKind.SILU, GpuOpKind.SILU)
    assert_false(GpuOpKind.SCALE == GpuOpKind.BIAS)
    assert_equal(GpuBackendKind.MAX_DEVICE_HOOK, GpuBackendKind.MAX_DEVICE_HOOK)

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var src = MaxHostBuffer[DType.float32](16)
    var dst = MaxHostBuffer[DType.float32](16)
    var table = GpuOpTable[DType.float32]()
    var flag = MaxCompletionFlag()
    var desc = GpuDispatchDesc[DType.float32](
        src.unsafe_ptr().unsafe_mut_cast[False](),
        dst.unsafe_ptr(),
        16,
        table,
        flag.copy(),
        UInt64(1),
        1,
        DEFAULT_GPU_BLOCK_DIM,
        MAX_KERNEL_ABI_VERSION,
        waker=Optional(shard.waker()),
        doorbell=Optional(bridge.doorbell()),
    )
    assert_true(Bool(desc.waker))
    assert_true(Bool(desc.doorbell))
    assert_true(desc.is_dma_aligned())
    desc.ring_doorbell()
    _ = src^
    _ = dst^
    _ = bridge^
    _ = shard


def test_wave3_gpu_pipeline_composable_sender_and_await_fiber() raises:
    """Verifies `GpuPipelineSender` `ComposableSender` (`| then(...)`) and `await_gpu_pipeline` (`Gap 13.1`).
    """
    comptime N = 64
    var src = MaxHostBuffer[DType.float32](N)
    var dst = MaxHostBuffer[DType.float32](N)
    for i in range(N):
        src[i] = Float32(i) * Float32(0.5)

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
    var gpu_exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )
    var stage = (
        gpu_scale[DType.float32](2.0) | gpu_bias[DType.float32](3.0)
    ).optimize()

    # 1. Pipe operator `|` via ComposableSender conformance
    var piped_score = shard.block_on(
        gpu_exec.submit_sender(stage, src, dst, bridge) | then(_receipt_summary)
    )
    assert_equal(piped_score, N * 10 + 1)
    assert_almost_equal(Float64(dst[4]), Float64(src[4] * 2.0 + 3.0), atol=1e-5)

    # 2. FiberIo `await_gpu_pipeline` helper inside a stackful fiber
    var exec_ptr = Pointer(to=gpu_exec).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var src_ptr = (
        Pointer(to=src)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    var dst_ptr = (
        Pointer(to=dst)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    var fiber_exec = FiberExecutor(shard)

    def _fiber_gpu(
        mut io: FiberIo[SimProactor],
    ) raises {
        imm exec_ptr, imm bridge_ptr, imm src_ptr, imm dst_ptr, imm stage
    } -> Int:
        var r = await_gpu_pipeline(
            io, exec_ptr[], bridge_ptr[], stage, src_ptr[], dst_ptr[]
        )
        return r.elem_count

    assert_equal(fiber_exec.run_fiber(_fiber_gpu), N)
    assert_equal(gpu_exec.stats().blocking_sync_calls, 0)
    gpu_exec.shutdown()
    _ = fiber_exec^
    _ = src^
    _ = dst^
    _ = bridge^
    _ = shard


def test_wave3_dynamic_batcher_coalesce_budget_and_stop_eviction() raises:
    """Verifies `DynamicBatcher` coalescing, `token_budget`, `max_wait_ns`, and pre-dispatch `StopToken` eviction (`Gap 13.2`).
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var fiber_exec = FiberExecutor(shard)

    def _batcher_demo(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, Int, Int]:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=3,
            token_budget=6,
            max_wait_ns=Duration.ms(1).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var stop_src = StopSource()
        var evicted_stop_src = StopSource()
        var results = List[Int](length=4, fill=0)
        var res_ptr = Pointer(to=results).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var canceled_seen = 0
        var max_bsz = 0
        var batches_seen = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var tok: StopToken
            ) raises {imm bp, mut max_bsz, mut batches_seen}:
                var served = 0
                while served < 4 and not tok.stop_requested():
                    var ticket = bp[].next_batch(dio, tok)
                    var n = len(ticket)
                    if n == 0:
                        continue
                    batches_seen += 1
                    if n > max_bsz:
                        max_bsz = n
                    for i in range(n):
                        var v = ticket.requests[i]
                        ticket.complete(i, v * 10 + n, dio.worker())
                        served += 1

            grp[].spawn(io, stop_src.token(), _driver)

            # Spawn 4 live clients (2 tokens each -> budget=6 forces batch <= 3!)
            for cid in range(4):

                def _client(
                    mut cio: FiberIo[SimProactor], var idx: Int
                ) raises {imm bp, imm res_ptr}:
                    var out = bp[].submit(cio, idx + 1, tokens=2)
                    res_ptr[][idx] = out

                grp[].spawn(io, cid, _client)

            # Spawn 1 pre-stopped client verifying immediate pre-dispatch eviction
            _ = evicted_stop_src.request_stop(io.worker())

            def _canceled_client(
                mut cio: FiberIo[SimProactor], var tok: StopToken
            ) raises {imm bp, mut canceled_seen}:
                try:
                    _ = bp[].submit(cio, 99, tokens=2, stop_token=tok)
                except err:
                    if err == IoError.STOPPED:
                        canceled_seen += 1

            grp[].spawn(io, evicted_stop_src.token(), _canceled_client)

        _pin_stack(evicted_stop_src)
        assert_true(evicted_stop_src.stop_requested())
        assert_equal(canceled_seen, 1)
        assert_true(batcher.evicted_count() >= 1)
        # Every client got (idx + 1) * 10 + batch_size (batch_size in 1..3)
        for i in range(4):
            var expected_base = (i + 1) * 10
            assert_true(
                results[i] >= expected_base + 1
                and results[i] <= expected_base + 3
            )
        _ = stop_src.request_stop(io.worker())
        batcher.close(io.worker())
        return (batches_seen, max_bsz, batcher.total_dispatched())

    var stats = fiber_exec.run_fiber(_batcher_demo)
    assert_true(
        stats[0] >= 2
    )  # 4 clients * 2 tokens = 8 > budget 6 -> >=2 batches
    assert_true(stats[1] <= 3)
    assert_equal(stats[2], 4)
    _ = fiber_exec^
    shard.proactor_ref().assert_invariants()


# ===-----------------------------------------------------------------------===#
# 10. P0-3 Regression Tests for `DynamicBatcher`
# ===-----------------------------------------------------------------------===#


struct _P03IdleStopThreadArgs:
    var entered: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    var stop_src: MutPointer[StopSource, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        entered: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
        stop_src: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
    ):
        self.entered = entered
        self.stop_src = stop_src


def _p03_idle_stop_thread_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_P03IdleStopThreadArgs]()
    while a[].entered[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    sleep(0.005)
    var dummy_now: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=dummy_now))
    _ = a[].stop_src[].request_stop(wh)
    return arg


def test_p03_next_batch_idle_stop_token_unblocks_immediately() raises:
    """P0-3b regression: `stop_token` firing while `next_batch` is idle unblocks immediately (same-shard & cross-thread).
    """
    # 1. Same-shard deterministic SimProactor test: driver parked idle, never closed
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var fiber_exec = FiberExecutor(shard)

    def _idle_same_shard(mut io: FiberIo[SimProactor]) raises -> UInt64:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=4,
            max_wait_ns=Duration.ms(500).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var stop_src = StopSource()
        var sp = Pointer(to=stop_src).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var driver_stopped = False
        var wake_ns: UInt64 = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var tok: StopToken
            ) raises {imm bp, mut driver_stopped, mut wake_ns}:
                try:
                    _ = bp[].next_batch(dio, tok)
                except err:
                    if err == IoError.STOPPED:
                        driver_stopped = True
                        wake_ns = dio.worker().now_ns()

            def _stopper(
                mut sio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm sp}:
                sio.sleep(Duration.ms(2))
                _ = sp[].request_stop(sio.worker())

            grp[].spawn(io, stop_src.token(), _driver)
            grp[].spawn(io, 0, _stopper)

        _pin_stack(stop_src)
        assert_true(driver_stopped, "idle next_batch must unblock on StopToken")
        _ = batcher^
        return wake_ns

    var wake_ns = fiber_exec.run_fiber(_idle_same_shard)
    assert_true(
        wake_ns >= Duration.ms(2).as_ns() and wake_ns < Duration.ms(50).as_ns(),
        "idle next_batch must unblock promptly when StopToken fires",
    )
    _ = fiber_exec^
    shard.proactor_ref().assert_invariants()

    # 2. Cross-thread OS Thread cancellation waking parked DefaultProactor shard via ShardWaker
    var live_shard = CoreShard[DefaultProactor](
        shard_id=UInt16(0), minimal_spin=True
    )
    var waker = live_shard.waker()
    var live_exec = FiberExecutor(live_shard)
    var entered = Atomic[UInt8](0)
    var live_stop = StopSource()
    var t_args = _P03IdleStopThreadArgs(
        Pointer(to=entered).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=live_stop).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var th = Thread.spawn(
        _p03_idle_stop_thread_entry,
        Pointer(to=t_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    var entered_ptr = Pointer(to=entered).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var live_stop_tok = live_stop.token()

    def _idle_cross_thread(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm waker, imm entered_ptr, imm live_stop_tok} -> Bool:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=4,
            max_wait_ns=Duration.ms(500).as_ns(),
            waker=Optional(waker.copy()),
        )
        entered_ptr[].store[ordering=Ordering.release](UInt8(1))
        var stopped = False
        try:
            _ = batcher.next_batch(io, live_stop_tok)
        except err:
            if err == IoError.STOPPED:
                stopped = True
        _ = batcher^
        return stopped

    var cross_stopped = live_exec.run_fiber(_idle_cross_thread)
    _ = th.join()
    _pin_stack(t_args)
    _pin_stack(live_stop)
    _pin_stack(entered)
    assert_true(
        cross_stopped,
        (
            "cross-thread StopToken must wake parked idle next_batch via"
            " ShardWaker"
        ),
    )
    _ = live_exec^
    _ = live_shard


def test_p03_coalescing_full_batch_and_stop_wake_before_max_wait() raises:
    """P0-3c regression: full `max_batch`, `token_budget`, and `StopToken` wake `next_batch` immediately before `max_wait_ns`.
    """
    comptime HUGE_WAIT_MS: UInt64 = 500

    # Case A: max_batch reaches capacity during coalescing window -> wakes at ~2ms, NOT 500ms!
    var shard_a = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec_a = FiberExecutor(shard_a)

    def _case_max_batch(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, UInt64]:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=4,
            max_wait_ns=Duration.ms(HUGE_WAIT_MS).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var stop_src = StopSource()
        var batch_len = 0
        var done_ns: UInt64 = 0
        var sum_out = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var tok: StopToken
            ) raises {imm bp, mut batch_len, mut done_ns}:
                var ticket = bp[].next_batch(dio, tok)
                done_ns = dio.worker().now_ns()
                batch_len = len(ticket)
                for i in range(batch_len):
                    var req = ticket.requests[i]
                    ticket.complete(i, req * 10, dio.worker())

            grp[].spawn(io, stop_src.token(), _driver)

            # Client 0 arrives immediately so next_batch enters _FlushWait (500ms timer)
            def _client_first(
                mut cio: FiberIo[SimProactor], var v: Int
            ) raises {imm bp, mut sum_out}:
                sum_out += bp[].submit(cio, v)

            grp[].spawn(io, 1, _client_first)

            # Clients 1..3 arrive at t=2ms, filling max_batch=4 -> immediate flush wakeup!
            for cid in range(1, 4):

                def _client_late(
                    mut cio: FiberIo[SimProactor], var v: Int
                ) raises {imm bp, mut sum_out}:
                    cio.sleep(Duration.ms(2))
                    sum_out += bp[].submit(cio, v)

                grp[].spawn(io, cid + 1, _client_late)

        assert_equal(sum_out, (1 + 2 + 3 + 4) * 10)
        _pin_stack(stop_src)
        batcher.close(io.worker())
        return (batch_len, done_ns)

    var res_a = exec_a.run_fiber(_case_max_batch)
    assert_equal(res_a[0], 4)
    assert_true(
        res_a[1] < Duration.ms(50).as_ns(),
        (
            "filling max_batch must wake next_batch well before max_wait_ns"
            " (500ms)"
        ),
    )
    assert_true(
        shard_a.proactor_ref().virtual_now_ns < Duration.ms(50).as_ns(),
        "cancelled 500ms flush timer must not advance virtual clock to 500ms",
    )
    _ = exec_a^
    shard_a.proactor_ref().assert_invariants()

    # Case B: token_budget reaches capacity during coalescing window -> wakes at ~2ms, NOT 500ms!
    var shard_b = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec_b = FiberExecutor(shard_b)

    def _case_token_budget(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, Int, UInt64]:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=8,
            token_budget=6,
            max_wait_ns=Duration.ms(HUGE_WAIT_MS).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var bsz = 0
        var btoks = 0
        var done_ns: UInt64 = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp, mut bsz, mut btoks, mut done_ns}:
                var ticket = bp[].next_batch(dio)
                done_ns = dio.worker().now_ns()
                bsz = len(ticket)
                btoks = ticket.total_tokens()
                for i in range(bsz):
                    ticket.complete(i, ticket.requests[i] + 1, dio.worker())

            def _c0(
                mut cio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp}:
                assert_equal(bp[].submit(cio, 10, tokens=2), 11)

            def _c1(
                mut cio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp}:
                cio.sleep(Duration.ms(2))
                assert_equal(bp[].submit(cio, 20, tokens=4), 21)

            grp[].spawn(io, 0, _driver)
            grp[].spawn(io, 0, _c0)
            grp[].spawn(io, 0, _c1)

        batcher.close(io.worker())
        return (bsz, btoks, done_ns)

    var res_b = exec_b.run_fiber(_case_token_budget)
    assert_equal(res_b[0], 2)
    assert_equal(res_b[1], 6)
    assert_true(
        res_b[2] < Duration.ms(50).as_ns(),
        "reaching token_budget must wake next_batch well before max_wait_ns",
    )
    _ = exec_b^
    shard_b.proactor_ref().assert_invariants()

    # Case C: stop_token firing during coalescing window wakes immediately before max_wait_ns!
    var shard_c = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec_c = FiberExecutor(shard_c)

    def _case_flush_stop(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Bool, UInt64]:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=4,
            max_wait_ns=Duration.ms(HUGE_WAIT_MS).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var stop_src = StopSource()
        var sp = Pointer(to=stop_src).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var driver_stopped = False
        var client_canceled = False
        var stop_ns: UInt64 = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var tok: StopToken
            ) raises {imm bp, mut driver_stopped, mut stop_ns}:
                try:
                    _ = bp[].next_batch(dio, tok)
                except err:
                    if err == IoError.STOPPED:
                        driver_stopped = True
                        stop_ns = dio.worker().now_ns()

            def _c0(
                mut cio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp, mut client_canceled}:
                try:
                    _ = bp[].submit(cio, 42)
                except err:
                    if err == IoError.CANCELED:
                        client_canceled = True

            def _stopper(
                mut sio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm sp, imm bp}:
                sio.sleep(Duration.ms(2))
                _ = sp[].request_stop(sio.worker())
                sio.sleep(Duration.ms(1))
                bp[].close(sio.worker())

            grp[].spawn(io, stop_src.token(), _driver)
            grp[].spawn(io, 0, _c0)
            grp[].spawn(io, 0, _stopper)

        _pin_stack(stop_src)
        assert_true(client_canceled)
        _ = batcher^
        return (driver_stopped, stop_ns)

    var res_c = exec_c.run_fiber(_case_flush_stop)
    assert_true(res_c[0], "StopToken must cancel coalescing _FlushWait")
    assert_true(
        res_c[1] < Duration.ms(50).as_ns(),
        "StopToken during coalescing must wake well before max_wait_ns",
    )
    _ = exec_c^
    shard_c.proactor_ref().assert_invariants()

    # Case D: partial batch that does NOT fill flushes after max_wait_ns via TimerNode
    var shard_d = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec_d = FiberExecutor(shard_d)

    def _case_partial_timeout(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, UInt64]:
        var batcher = DynamicBatcher[Int, Int](
            max_batch=4,
            max_wait_ns=Duration.ms(20).as_ns(),
        )
        var bp = Pointer(to=batcher).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var bsz = 0
        var done_ns: UInt64 = 0

        with io.scope() as grp:

            def _driver(
                mut dio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp, mut bsz, mut done_ns}:
                var ticket = bp[].next_batch(dio)
                done_ns = dio.worker().now_ns()
                bsz = len(ticket)
                for i in range(bsz):
                    ticket.complete(i, ticket.requests[i] * 2, dio.worker())

            def _c0(
                mut cio: FiberIo[SimProactor], var _unused: Int
            ) raises {imm bp}:
                assert_equal(bp[].submit(cio, 7), 14)

            grp[].spawn(io, 0, _driver)
            grp[].spawn(io, 0, _c0)

        batcher.close(io.worker())
        return (bsz, done_ns)

    var res_d = exec_d.run_fiber(_case_partial_timeout)
    assert_equal(res_d[0], 1)
    assert_true(
        res_d[1] >= Duration.ms(20).as_ns(),
        "partial batch must wait for max_wait_ns timer before flushing",
    )
    _ = exec_d^
    shard_d.proactor_ref().assert_invariants()


struct _P03CancelRaceArgs:
    var go: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    var sources: MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    var count: Int

    def __init__(
        out self,
        go: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
        sources: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
        count: Int,
    ):
        self.go = go
        self.sources = sources
        self.count = count


def _p03_cancel_race_thread_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_P03CancelRaceArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    var dummy_now: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=dummy_now))
    for i in range(0, a[].count, 2):
        # Small stagger so cancellations collide with submit(), queued wait,
        # and take_ready_batch() across fibers.
        for _ in range((i % 4) * 8):
            cpu_relax()
        _ = a[].sources.unsafe_offset(i)[].request_stop(wh)
    return arg


def test_p03_concurrent_cross_thread_stop_during_submit_and_take() raises:
    """P0-3a regression: concurrent cross-thread StopToken cancellation during submit/next_batch/take_ready_batch.
    """
    comptime ROUNDS = 6
    comptime N_CLIENTS = 16

    var total_ok = 0
    var total_stopped = 0

    for _ in range(ROUNDS):
        var shard = CoreShard[DefaultProactor](
            shard_id=UInt16(0), minimal_spin=True
        )
        var waker = shard.waker()
        var fiber_exec = FiberExecutor(shard)

        var src_alloc = alloc(Layout[StopSource](length=N_CLIENTS))
        var src_ptr = src_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk_stop() -> StopSource:
            return StopSource()

        for i in range(N_CLIENTS):
            src_ptr.unsafe_offset(i).unsafe_write(init_with=_mk_stop)

        var go_flag = Atomic[UInt8](0)
        var go_ptr = Pointer(to=go_flag).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var race_args = _P03CancelRaceArgs(go_ptr, src_ptr, N_CLIENTS)
        var round_res: Tuple[Int, Int]
        try:
            var cancel_th = Thread.spawn(
                _p03_cancel_race_thread_entry,
                Pointer(to=race_args)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )

            def _round_fiber(
                mut io: FiberIo[DefaultProactor],
            ) raises {imm waker, imm src_ptr, imm go_ptr} -> Tuple[Int, Int]:
                var batcher = DynamicBatcher[Int, Int](
                    max_batch=4,
                    max_wait_ns=Duration.ms(1).as_ns(),
                    waker=Optional(waker.copy()),
                )
                var bp = Pointer(to=batcher).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var driver_stop = StopSource()
                var dsp = Pointer(to=driver_stop).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var ok_cnt = 0
                var stop_cnt = 0

                with io.scope() as outer_grp:

                    def _driver(
                        mut dio: FiberIo[DefaultProactor], var tok: StopToken
                    ) raises {imm bp}:
                        while not tok.stop_requested():
                            try:
                                var ticket = bp[].next_batch(dio, tok)
                                for i in range(len(ticket)):
                                    var req = ticket.requests[i]
                                    ticket.complete(
                                        i, req * 100 + 7, dio.worker()
                                    )
                            except err:
                                if (
                                    err == IoError.STOPPED
                                    or err == IoError.CANCELED
                                ):
                                    break
                                raise err

                    outer_grp[].spawn(io, driver_stop.token(), _driver)

                    with io.scope() as cli_grp:
                        go_ptr[].store[ordering=Ordering.release](UInt8(1))
                        for cid in range(N_CLIENTS):

                            def _client(
                                mut cio: FiberIo[DefaultProactor], var idx: Int
                            ) raises {
                                imm bp, imm src_ptr, mut ok_cnt, mut stop_cnt
                            }:
                                var tok = src_ptr.unsafe_offset(idx)[].token()
                                var got_resp = False
                                var resp = 0
                                try:
                                    resp = bp[].submit(
                                        cio, idx, tokens=1, stop_token=tok
                                    )
                                    got_resp = True
                                except err:
                                    assert_equal(err, IoError.STOPPED)
                                    stop_cnt += 1
                                if got_resp:
                                    assert_equal(resp, idx * 100 + 7)
                                    ok_cnt += 1

                            cli_grp[].spawn(io, cid, _client)

                    _ = dsp[].request_stop(io.worker())

                _pin_stack(driver_stop)
                assert_equal(ok_cnt + stop_cnt, N_CLIENTS)
                assert_equal(batcher.total_dispatched(), ok_cnt)
                assert_equal(batcher.evicted_count(), stop_cnt)
                assert_equal(batcher.pending_count(), 0)
                assert_equal(batcher.pending_tokens(), 0)
                batcher.close(io.worker())
                return (ok_cnt, stop_cnt)

            try:
                round_res = fiber_exec.run_fiber(_round_fiber)
            finally:
                go_flag.store[ordering=Ordering.release](UInt8(1))
                _ = cancel_th.join()
                _pin_stack(race_args)
                _pin_stack(go_flag)
        finally:
            for i in range(N_CLIENTS):
                src_ptr.unsafe_offset(i).unsafe_deinit_pointee()
            dealloc(src_alloc^)

        total_ok += round_res[0]
        total_stopped += round_res[1]
        _ = fiber_exec^
        _ = shard

    assert_true(total_ok > 0, "expected non-zero dispatched clients")
    assert_true(total_stopped > 0, "expected non-zero evicted clients")
    assert_equal(total_ok + total_stopped, ROUNDS * N_CLIENTS)


# ===-----------------------------------------------------------------------===#
# 11. P1-4 Regression Test: Bounded Ring Buffer & Condvar Wakeup in `_GpuWorkerShared`
# ===-----------------------------------------------------------------------===#


def test_p1_4_gpu_worker_ring_buffer_bounded_and_condvar_wakeup() raises:
    """P1-4 regression: `_GpuWorkerShared` ring buffer stays bounded under sustained load
    and blocks/wakes via POSIX mutex+condvar instead of 100 us sleep polling.
    """
    comptime N = 64
    comptime TOTAL_JOBS = 128
    comptime WINDOW = 6

    var stage = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](3.0)
        | gpu_relu[DType.float32]()
    )
    var shard = CoreShard[DefaultProactor](
        shard_id=UInt16(0), minimal_spin=True
    )
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )

    var srcs = List[MaxHostBuffer[DType.float32]](capacity=WINDOW)
    var dsts = List[MaxHostBuffer[DType.float32]](capacity=WINDOW)
    for w in range(WINDOW):
        var s = MaxHostBuffer[DType.float32](N)
        var d = MaxHostBuffer[DType.float32](N)
        for i in range(N):
            s[i] = Float32(w * 10 + i) - Float32(15.0)
        srcs.append(s^)
        dsts.append(d^)

    # 1. Sustained overlapping queue traffic: keep WINDOW jobs in flight across TOTAL_JOBS
    #    submissions so the queue is continuously non-empty while wrapping around the ring.
    var log = _PipeDoneLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var ops_alloc = alloc(Layout[_PipeTrackedOp](length=WINDOW))
    var ops_ptr = ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    for w in range(WINDOW):
        var tag_w = UInt32(w + 1)

        def _mk_op() {imm log_ptr, imm tag_w} -> _PipeTrackedOp:
            return _PipeTrackedOp(log_ptr, tag_w)

        ops_ptr.unsafe_offset(w).unsafe_write(init_with=_mk_op)

    try:
        var submitted = 0
        while submitted < TOTAL_JOBS:
            var batch = WINDOW if (TOTAL_JOBS - submitted) >= WINDOW else (
                TOTAL_JOBS - submitted
            )
            var before_done = log.done_count.load[ordering=Ordering.acquire]()
            for w in range(batch):
                var op_hdr = Pointer(
                    to=ops_ptr.unsafe_offset(w)[].header
                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                op_hdr[].reset(OpKind.POLL, _pipe_tracked_cb, UInt32(w + 1))
                _ = exec.submit_async(
                    stage, srcs[w], dsts[w], bridge, op_hdr, ring_doorbell=True
                )
            while (
                log.done_count.load[ordering=Ordering.acquire]()
                < before_done + batch
            ):
                _ = shard.run_one_tick()
            for w in range(batch):
                for i in range(N):
                    assert_almost_equal(
                        Float64(dsts[w][i]),
                        Float64(stage.eval_scalar(srcs[w][i])),
                        atol=1e-5,
                    )
            submitted += batch

        # Ring buffer capacity must remain bounded (initial 16, never growing to 128+)
        assert_true(
            exec.worker_queue_capacity() <= 32,
            "ring buffer capacity must stay bounded under sustained load",
        )

        # 2. Let the worker thread park idle on pthread_cond_wait, then burst again
        sleep(0.005)
        for k in range(8):
            var receipt = shard.block_on(
                exec.submit_sender(
                    stage,
                    srcs[k % WINDOW],
                    dsts[k % WINDOW],
                    bridge_ptr,
                    ring_doorbell=True,
                )
            )
            assert_equal(receipt.elem_count, N)
            assert_equal(receipt.ops_fused, 3)

        assert_true(exec.worker_queue_capacity() <= 32)
        assert_equal(bridge.pending_count(), 0)
        assert_equal(exec.stats().total_dispatches, TOTAL_JOBS + 8)
    finally:
        exec.shutdown()
        for w in range(WINDOW):
            ops_ptr.unsafe_offset(w).unsafe_deinit_pointee()
        dealloc(ops_alloc^)

    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = srcs^
    _ = dsts^
    _ = bridge^
    _ = shard


def test_p2_7_gpu_op_entry_linear_uses_fma() raises:
    """P2-7: `GpuOpEntry.eval_simd` `LINEAR` branch uses single-rounding hardware `.fma(...)`.
    """
    # Float64 FMA witness:
    # (1 + 2^-27) * (1 + 2^-27) = 1 + 2^-26 + 2^-54.
    # Non-FMA mul rounds away 2^-54 -> (1 + 2^-26) - (1 + 2^-26) == 0.0.
    # Hardware FMA preserves exact product before adding -> 2^-54 != 0.0.
    var f64_a = Float64(1.0) + Float64(1.0) / Float64(1 << 27)
    var f64_b = -(Float64(1.0) + Float64(1.0) / Float64(1 << 26))
    var f64_expected = Float64(1.0) / Float64(1 << 54)
    var v64 = SIMD[DType.float64, 4](f64_a, f64_a, f64_a, f64_a)
    var e64 = GpuOpEntry[DType.float64].linear(f64_a, f64_b)
    var out64 = e64.eval_simd(v64)
    assert_equal(
        out64,
        v64.fma(SIMD[DType.float64, 4](f64_a), SIMD[DType.float64, 4](f64_b)),
    )
    assert_equal(out64[0], f64_expected)
    assert_true(out64[0] != Float64(0.0))

    # Float32 FMA witness:
    # (1 + 2^-12) * (1 + 2^-12) - (1 + 2^-11) == 2^-24 under FMA (vs 0.0 without FMA).
    var f32_a = Float32(1.0) + Float32(1.0) / Float32(1 << 12)
    var f32_b = -(Float32(1.0) + Float32(1.0) / Float32(1 << 11))
    var f32_expected = Float32(1.0) / Float32(1 << 24)
    var v32 = SIMD[DType.float32, 4](f32_a, f32_a, f32_a, f32_a)
    var e32 = GpuOpEntry[DType.float32].linear(f32_a, f32_b)
    var out32 = e32.eval_simd(v32)
    assert_equal(
        out32,
        v32.fma(SIMD[DType.float32, 4](f32_a), SIMD[DType.float32, 4](f32_b)),
    )
    assert_equal(out32[0], f32_expected)
    assert_true(out32[0] != Float32(0.0))

    # Integer LINEAR fallback remains exact.
    var v_i32 = SIMD[DType.int32, 4](-2, 0, 3, 7)
    var e_i32 = GpuOpEntry[DType.int32].linear(Int32(4), Int32(-5))
    assert_equal(e_i32.eval_simd(v_i32), SIMD[DType.int32, 4](-13, -5, 7, 23))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
