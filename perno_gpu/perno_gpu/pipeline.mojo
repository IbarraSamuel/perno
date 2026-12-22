"""Composable fused GPU elementwise pipelines and non-blocking reactor dispatch (`LD-6`).

Provides:
  - `GpuOpKind`, `GpuOpEntry[dtype]`, and `GpuOpTable[dtype, MAX_OPS]`:
    fixed-layout, `DevicePassable` elementwise op-table fusing chains of
    `scale`, `bias`, `linear`, `clamp`, `relu`, `leaky_relu`, `abs`, `neg`,
    `square`, `min_scalar`, `max_scalar`, `sigmoid`, and `silu` into a single
    dispatch without intermediate buffers or host/device round-trips.
  - `FusedGpuStage[dtype, MAX_OPS]` and ergonomic stage constructors
    (`gpu_scale`, `gpu_bias`, `gpu_linear`, `gpu_clamp`, `gpu_relu`, etc.)
    supporting `|` composition and optional algebraic affine folding
    (`.optimize()`).
  - `GpuBackendKind`, `GpuDispatchDesc`, `MaxGpuDispatchHooks`,
    `GpuDispatchStats`, `GpuDispatchReceipt`, and `GpuPipelineExecutor`:
    integrates 4096B DMA-aligned `MaxHostBuffer` spans with `MaxCompletionFlag`
    and `GpuCompletionBridge` non-blocking `TickPollHook` / `DoorbellHandle`
    polling on `CoreShard` — NEVER calling blocking `DeviceEvent.synchronize()`
    on a reactor thread.
  - `GpuPipelineSender` / `GpuPipelineOp`: zero-vtable Layer-0 P2300 `Sender`
    and `StopAwareSender` composable with `CoreShard.block_on`, `Then`,
    `WithTimeout`, and `WithStopToken`.

Compiles and precompiles cleanly on Mojo-only hosts (without `max.mojoc`
installed) while exposing a `DevicePassable` `GpuOpTable`, GPU-callable
`eval_element_at` / `eval_scalar` / `eval_simd` entrypoints, and a guarded
`MAX_DEVICE_HOOK` dispatch path for MAX GPU hosts.
"""

from std.algorithm import vectorize
from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.rebind import downcast
from std.collections import Array, List, Span
from std.ffi import c_int, external_call
from std.math import ceildiv, exp, max, min
from std.memory import (
    ImmPointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
)
from std.os import abort
from std.sys import (
    CompilationTarget,
    get_defined_bool,
    has_accelerator,
    inlined_assembly,
)
from std.sys.info import simd_width_of

from perno.core.combinators import ComposableSender
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.core.waker import DoorbellHandle, ShardWaker
from perno.io.traits import Io
from perno.sys.arch import cpu_relax
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    Thread,
    set_current_thread_qos,
)

from perno_gpu.domain import EventQueryProvider, GpuCompletionBridge
from perno_gpu.max_bridge import (
    MaxCompletionFlag,
    MaxFlagLoadFn,
    MaxGpuEventPoller,
    MaxHostBuffer,
)


# ===-----------------------------------------------------------------------===#
# Compile-Time Backend Guard & Constants
# ===-----------------------------------------------------------------------===#


comptime PERNO_GPU_ENABLE_MAX_DEVICE: Bool = get_defined_bool[
    "PERNO_GPU_ENABLE_MAX_DEVICE", False
]()
"""Compile-time opt-in guard for MAX live device dispatch mode."""

comptime DEFAULT_GPU_MAX_OPS: Int = 16
"""Default maximum number of fused elementwise ops in a `GpuOpTable`."""

comptime DEFAULT_GPU_BLOCK_DIM: Int = 256
"""Default 1D GPU threadblock width for `GpuDispatchDesc`."""

comptime MAX_KERNEL_ABI_VERSION: UInt32 = 1
"""ABI version tag for `DevicePassable` `GpuOpTable` / `GpuDispatchDesc`."""


@inline(.always)
def gpu_accelerator_available() -> Bool:
    """Returns `True` if the host reports an accelerator via `std.sys.has_accelerator()`.
    """
    return has_accelerator()


@inline(.always)
def max_device_backend_enabled() -> Bool:
    """Returns `True` iff `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` AND a host accelerator is present.
    """
    return PERNO_GPU_ENABLE_MAX_DEVICE and has_accelerator()


# ===-----------------------------------------------------------------------===#
# `GpuOpKind` & `GpuBackendKind` Native Mojo 1.3 `__enum`s (Gap 11.1)
# ===-----------------------------------------------------------------------===#


enum GpuOpKind(Equatable, TrivialRegisterPassable, Writable):
    """Compact 1-byte elementwise opcode stored inside `GpuOpEntry`."""

    case NOP
    case SCALE
    case BIAS
    case LINEAR
    case CLAMP
    case RELU
    case LEAKY_RELU
    case ABS
    case NEG
    case SQUARE
    case MIN_SCALAR
    case MAX_SCALAR
    case SIGMOID
    case SILU

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .NOP:
                writer.write("NOP")
            case .SCALE:
                writer.write("SCALE")
            case .BIAS:
                writer.write("BIAS")
            case .LINEAR:
                writer.write("LINEAR")
            case .CLAMP:
                writer.write("CLAMP")
            case .RELU:
                writer.write("RELU")
            case .LEAKY_RELU:
                writer.write("LEAKY_RELU")
            case .ABS:
                writer.write("ABS")
            case .NEG:
                writer.write("NEG")
            case .SQUARE:
                writer.write("SQUARE")
            case .MIN_SCALAR:
                writer.write("MIN_SCALAR")
            case .MAX_SCALAR:
                writer.write("MAX_SCALAR")
            case .SIGMOID:
                writer.write("SIGMOID")
            case .SILU:
                writer.write("SILU")


enum GpuBackendKind(Equatable, TrivialRegisterPassable, Writable):
    """Execution backend strategy for `GpuPipelineExecutor`."""

    case HOST_DMA_INLINE
    """Deterministic single-pass SIMD execution over 4096B DMA `MaxHostBuffer`."""
    case HOST_DMA_DEFERRED
    """Deferred single-pass execution with manual completion for `SimProactor` DST."""
    case HOST_DMA_ASYNC_WORKER
    """Off-reactor background worker thread signaling completion + doorbell."""
    case MAX_DEVICE_HOOK
    """Non-blocking MAX GPU stream dispatch hook (CUDA `enqueue_host_func` / HAL `Event.is_ready()`)."""

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .HOST_DMA_INLINE:
                writer.write("GpuBackendKind.HOST_DMA_INLINE")
            case .HOST_DMA_DEFERRED:
                writer.write("GpuBackendKind.HOST_DMA_DEFERRED")
            case .HOST_DMA_ASYNC_WORKER:
                writer.write("GpuBackendKind.HOST_DMA_ASYNC_WORKER")
            case .MAX_DEVICE_HOOK:
                writer.write("GpuBackendKind.MAX_DEVICE_HOOK")


# ===-----------------------------------------------------------------------===#
# `GpuOpEntry[dtype]` & `GpuOpTable[dtype, MAX_OPS]` (DevicePassable)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct GpuOpEntry[dtype: DType = DType.float32](
    Defaultable,
    DevicePassable,
    Equatable,
    TrivialRegisterPassable,
    Writable,
):
    """Single elementwise opcode entry inside a fused `GpuOpTable`.

    Fixed-size, trivially register-passable, and `DevicePassable` so an entire
    `GpuOpTable` can be passed by value to a MAX GPU kernel or executed in SIMD
    registers on host DMA buffers.
    """

    comptime device_type: AnyType = Self

    var kind: GpuOpKind
    var p0: Scalar[Self.dtype]
    var p1: Scalar[Self.dtype]

    @inline(.always)
    def __init__(out self):
        self.kind = GpuOpKind.NOP
        self.p0 = Scalar[Self.dtype](0)
        self.p1 = Scalar[Self.dtype](0)

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return String(t"GpuOpEntry[{Self.dtype}]")

    @inline(.always)
    @staticmethod
    def nop() -> Self:
        return Self(GpuOpKind.NOP, Scalar[Self.dtype](0), Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def scale(factor: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.SCALE, factor, Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def bias(offset: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.BIAS, offset, Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def linear(factor: Scalar[Self.dtype], offset: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.LINEAR, factor, offset)

    @inline(.always)
    @staticmethod
    def clamp(lo: Scalar[Self.dtype], hi: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.CLAMP, lo, hi)

    @inline(.always)
    @staticmethod
    def relu() -> Self:
        return Self(
            GpuOpKind.RELU, Scalar[Self.dtype](0), Scalar[Self.dtype](0)
        )

    @inline(.always)
    @staticmethod
    def leaky_relu(alpha: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.LEAKY_RELU, alpha, Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def abs() -> Self:
        return Self(GpuOpKind.ABS, Scalar[Self.dtype](0), Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def neg() -> Self:
        return Self(GpuOpKind.NEG, Scalar[Self.dtype](0), Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def square() -> Self:
        return Self(
            GpuOpKind.SQUARE, Scalar[Self.dtype](0), Scalar[Self.dtype](0)
        )

    @inline(.always)
    @staticmethod
    def min_scalar(bound: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.MIN_SCALAR, bound, Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def max_scalar(bound: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpKind.MAX_SCALAR, bound, Scalar[Self.dtype](0))

    @inline(.always)
    @staticmethod
    def sigmoid() -> Self:
        return Self(
            GpuOpKind.SIGMOID, Scalar[Self.dtype](0), Scalar[Self.dtype](0)
        )

    @inline(.always)
    @staticmethod
    def silu() -> Self:
        return Self(
            GpuOpKind.SILU, Scalar[Self.dtype](0), Scalar[Self.dtype](0)
        )

    @inline(.always)
    def eval_simd[
        width: SIMDLength, //
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.dtype, width]:
        """Evaluates this op on a SIMD register vector (device- and host-safe).
        """
        comptime ZERO = SIMD[Self.dtype, width](0)
        match self.kind:
            case .NOP:
                return v
            case .SCALE:
                return v * self.p0
            case .BIAS:
                return v + self.p0
            case .LINEAR:
                comptime if Self.dtype.is_floating_point():
                    return v.fma(
                        SIMD[Self.dtype, width](self.p0),
                        SIMD[Self.dtype, width](self.p1),
                    )
                else:
                    return v * self.p0 + self.p1
            case .CLAMP:
                return v.clamp(self.p0, self.p1)
            case .RELU:
                return max(v, ZERO)
            case .LEAKY_RELU:
                return v.gt(ZERO).select(v, v * self.p0)
            case .ABS:
                comptime if Self.dtype.is_unsigned():
                    return v
                else:
                    return v.lt(ZERO).select(-v, v)
            case .NEG:
                return -v
            case .SQUARE:
                return v * v
            case .MIN_SCALAR:
                return min(v, SIMD[Self.dtype, width](self.p0))
            case .MAX_SCALAR:
                return max(v, SIMD[Self.dtype, width](self.p0))
            case .SIGMOID:
                comptime if Self.dtype.is_floating_point():
                    comptime ONE = SIMD[Self.dtype, width](1)
                    return ONE / (ONE + exp(-v))
                else:
                    return v
            case .SILU:
                comptime if Self.dtype.is_floating_point():
                    comptime ONE = SIMD[Self.dtype, width](1)
                    return v / (ONE + exp(-v))
                else:
                    return v

    def write_to(self, mut writer: Some[Writer]):
        match self.kind:
            case .NOP:
                writer.write("NOP")
            case .SCALE:
                writer.write("SCALE(", self.p0, ")")
            case .BIAS:
                writer.write("BIAS(", self.p0, ")")
            case .LINEAR:
                writer.write("LINEAR(", self.p0, ", ", self.p1, ")")
            case .CLAMP:
                writer.write("CLAMP(", self.p0, ", ", self.p1, ")")
            case .RELU:
                writer.write("RELU")
            case .LEAKY_RELU:
                writer.write("LEAKY_RELU(", self.p0, ")")
            case .ABS:
                writer.write("ABS")
            case .NEG:
                writer.write("NEG")
            case .SQUARE:
                writer.write("SQUARE")
            case .MIN_SCALAR:
                writer.write("MIN(", self.p0, ")")
            case .MAX_SCALAR:
                writer.write("MAX(", self.p0, ")")
            case .SIGMOID:
                writer.write("SIGMOID")
            case .SILU:
                writer.write("SILU")


struct GpuOpTable[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Copyable, Defaultable, DevicePassable, Equatable, Movable, Sized, Writable):
    """Fixed-capacity fused elementwise op-table (`DevicePassable`, 0 heap allocs).

    Encodes up to `MAX_OPS` consecutive elementwise operations in an inline
    `Array[GpuOpEntry[dtype], MAX_OPS]` + `Int32` count with identical host and
    GPU ABI layout so a MAX GPU kernel or host-DMA SIMD loop evaluates the
    entire chain in one register-resident pass without intermediate buffers.
    """

    comptime device_type: AnyType = Self

    var ops: Array[GpuOpEntry[Self.dtype], Self.MAX_OPS]
    var count: Int32

    def __init__(out self):
        comptime assert Self.MAX_OPS > 0, "GpuOpTable MAX_OPS must be positive"
        self.ops = Array[GpuOpEntry[Self.dtype], Self.MAX_OPS](
            fill=GpuOpEntry[Self.dtype]()
        )
        self.count = Int32(0)

    def __init__(out self, entry: GpuOpEntry[Self.dtype]):
        comptime assert Self.MAX_OPS > 0, "GpuOpTable MAX_OPS must be positive"
        self.ops = Array[GpuOpEntry[Self.dtype], Self.MAX_OPS](
            fill=GpuOpEntry[Self.dtype]()
        )
        self.ops[0] = entry
        self.count = Int32(1)

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return String(t"GpuOpTable[{Self.dtype}, {Self.MAX_OPS}]")

    @inline(.always)
    def __len__(self) -> Int:
        return Int(self.count)

    @inline(.always)
    def op_count(self) -> Int:
        return Int(self.count)

    @inline(.always)
    def capacity(self) -> Int:
        return Self.MAX_OPS

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.count == Int32(0)

    @inline(.always)
    def __getitem__(self, idx: Int) -> GpuOpEntry[Self.dtype]:
        return self.ops[idx]

    def __eq__(self, other: Self) -> Bool:
        if self.count != other.count:
            return False
        var n = Int(self.count)
        for i in range(n):
            if self.ops[i] != other.ops[i]:
                return False
        return True

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def try_push(mut self, entry: GpuOpEntry[Self.dtype]) -> Bool:
        """Appends `entry` if capacity permits; returns `False` when full."""
        var idx = Int(self.count)
        if idx >= Self.MAX_OPS:
            return False
        self.ops[idx] = entry
        self.count = Int32(idx + 1)
        return True

    def push(mut self, entry: GpuOpEntry[Self.dtype]) raises:
        """Appends `entry` or raises `Error` if `MAX_OPS` capacity is exceeded.
        """
        if not self.try_push(entry):
            raise Error(
                String(
                    t"GpuOpTable capacity exceeded (max {Self.MAX_OPS} fused"
                    t" ops)"
                )
            )

    def try_concat(self, other: Self) raises -> Self:
        """Returns a new table fusing `self` followed by `other`, raising on overflow.
        """
        var n1 = Int(self.count)
        var n2 = Int(other.count)
        if n1 + n2 > Self.MAX_OPS:
            raise Error(
                String(
                    t"GpuOpTable fusion overflow: {n1} + {n2} > {Self.MAX_OPS}"
                )
            )
        var out = self.copy()
        for i in range(n2):
            out.ops[n1 + i] = other.ops[i]
        out.count = Int32(n1 + n2)
        return out^

    def concat(self, other: Self) -> Self:
        """Returns a new table fusing `self` followed by `other` (aborts on overflow).
        """
        var n1 = Int(self.count)
        var n2 = Int(other.count)
        if n1 + n2 > Self.MAX_OPS:
            abort(
                String(
                    t"GpuOpTable fusion overflow: {n1} + {n2} > {Self.MAX_OPS}"
                )
            )
        var out = self.copy()
        for i in range(n2):
            out.ops[n1 + i] = other.ops[i]
        out.count = Int32(n1 + n2)
        return out^

    def fold_affine(self) -> Self:
        """Returns an algebraically compacted op-table (strips `NOP`, folds affine ops).

        Folds adjacent `SCALE` + `BIAS` -> `LINEAR`, `SCALE` + `SCALE` -> `SCALE`,
        `BIAS` + `BIAS` -> `BIAS`, `LINEAR` + `BIAS` -> `LINEAR`, and
        `LINEAR` + `SCALE` -> `LINEAR` while preserving exact semantics for all
        non-affine ops.
        """
        var out = Self()
        var n = Int(self.count)
        for i in range(n):
            var cur = self.ops[i]
            if cur.kind == GpuOpKind.NOP:
                continue
            var out_len = Int(out.count)
            if out_len > 0:
                var prev = out.ops[out_len - 1]
                if prev.kind == GpuOpKind.SCALE and cur.kind == GpuOpKind.BIAS:
                    out.ops[out_len - 1] = GpuOpEntry[Self.dtype].linear(
                        prev.p0, cur.p0
                    )
                    continue
                if prev.kind == GpuOpKind.SCALE and cur.kind == GpuOpKind.SCALE:
                    out.ops[out_len - 1] = GpuOpEntry[Self.dtype].scale(
                        prev.p0 * cur.p0
                    )
                    continue
                if prev.kind == GpuOpKind.BIAS and cur.kind == GpuOpKind.BIAS:
                    out.ops[out_len - 1] = GpuOpEntry[Self.dtype].bias(
                        prev.p0 + cur.p0
                    )
                    continue
                if prev.kind == GpuOpKind.LINEAR and cur.kind == GpuOpKind.BIAS:
                    out.ops[out_len - 1] = GpuOpEntry[Self.dtype].linear(
                        prev.p0, prev.p1 + cur.p0
                    )
                    continue
                if (
                    prev.kind == GpuOpKind.LINEAR
                    and cur.kind == GpuOpKind.SCALE
                ):
                    out.ops[out_len - 1] = GpuOpEntry[Self.dtype].linear(
                        prev.p0 * cur.p0, prev.p1 * cur.p0
                    )
                    continue
            out.ops[out_len] = cur
            out.count = Int32(out_len + 1)
        return out^

    @inline(.always)
    def eval_simd[
        width: SIMDLength, //
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.dtype, width]:
        """Evaluates every op in the table in registers over a SIMD vector.

        Pure register computation with zero host-only calls — directly usable
        both inside host-DMA `vectorize` loops and inside MAX GPU kernels.
        """
        var acc = v
        var n = Int(self.count)
        for i in range(n):
            acc = self.ops[i].eval_simd(acc)
        return acc

    @inline(.always)
    def eval_scalar(self, x: Scalar[Self.dtype]) -> Scalar[Self.dtype]:
        """Evaluates every op in the table on a single scalar element."""
        return self.eval_simd(x)

    @inline(.always)
    def eval_element_at(
        self,
        src: ImmPointer[Scalar[Self.dtype], ImmUnsafeUntrackedOrigin],
        dst: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        tid: Int,
        n: Int,
    ):
        """Device-kernel entrypoint evaluating element `tid` if `tid < n`.

        On a MAX GPU host, a 1D fused kernel simply invokes:
        `table.eval_element_at(src, dst, global_idx.x, n)`.
        """
        if tid < n:
            dst[unsafe_offset=tid] = self.eval_scalar(src[unsafe_offset=tid])

    def apply_host_ptrs(
        self,
        src: ImmPointer[Scalar[Self.dtype], ImmUnsafeUntrackedOrigin],
        dst: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        n: Int,
    ):
        """Executes the entire fused op-table in one SIMD pass (0 intermediate buffers).
        """
        if n <= 0:
            return
        comptime simd_w = simd_width_of[Self.dtype]()
        var table_ptr = Pointer(to=self).unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()

        @inline(.always)
        def _vec_body[width: Int](idx: Int) {imm table_ptr, imm src, imm dst}:
            var v = src.unsafe_load[width=width](idx)
            dst.unsafe_store(idx, table_ptr[].eval_simd(v))

        vectorize[simd_w](n, _vec_body)

    def apply_host_span(
        self,
        src: Span[Scalar[Self.dtype], _],
        dst: Span[mut=True, Scalar[Self.dtype], _],
    ) raises:
        """Applies the fused op-table from `src` to `dst` in one SIMD pass."""
        var n = len(src)
        if n != len(dst):
            raise Error(
                String(
                    t"GpuOpTable span length mismatch: src={n}, dst={len(dst)}"
                )
            )
        if n == 0:
            return
        self.apply_host_ptrs(
            src.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            dst.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            n,
        )

    def apply_host_in_place(self, buf: Span[mut=True, Scalar[Self.dtype], _]):
        """Applies the fused op-table in place over `buf` in one SIMD pass."""
        var n = len(buf)
        if n == 0:
            return
        var mut_p = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var imm_p = mut_p.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        self.apply_host_ptrs(imm_p, mut_p, n)

    def apply_host_buffer(
        self,
        src: MaxHostBuffer[Self.dtype],
        mut dst: MaxHostBuffer[Self.dtype],
    ) raises:
        """Applies the fused op-table across 4096B DMA-aligned `MaxHostBuffer`s.
        """
        var n = len(src)
        if n != len(dst):
            raise Error(
                String(
                    t"MaxHostBuffer length mismatch: src={n}, dst={len(dst)}"
                )
            )
        if n == 0:
            return
        var src_p = (
            src.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.apply_host_ptrs(src_p, dst.unsafe_ptr(), n)

    def apply_host_buffer_in_place(self, mut buf: MaxHostBuffer[Self.dtype]):
        """Applies the fused op-table in place on a 4096B DMA-aligned `MaxHostBuffer`.
        """
        var n = len(buf)
        if n == 0:
            return
        var dst_p = buf.unsafe_ptr()
        var src_p = dst_p.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        self.apply_host_ptrs(src_p, dst_p, n)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("GpuOpTable[", Self.dtype, "](")
        var n = Int(self.count)
        for i in range(n):
            if i > 0:
                writer.write(" | ")
            self.ops[i].write_to(writer)
        writer.write(")")


# ===-----------------------------------------------------------------------===#
# `FusedGpuStage[dtype, MAX_OPS]` & Ergonomic `|` Constructors
# ===-----------------------------------------------------------------------===#


struct FusedGpuStage[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Copyable, Defaultable, DevicePassable, Equatable, Movable, Sized, Writable):
    """Composable elementwise GPU pipeline stage fused via `|` into one dispatch.

    Example:
    ```mojo
    var stage = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](1.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 10.0)
    )
    ```
    """

    comptime device_type: AnyType = Self

    var op_table: GpuOpTable[Self.dtype, Self.MAX_OPS]

    def __init__(out self):
        self.op_table = GpuOpTable[Self.dtype, Self.MAX_OPS]()

    def __init__(out self, entry: GpuOpEntry[Self.dtype]):
        self.op_table = GpuOpTable[Self.dtype, Self.MAX_OPS](entry)

    def __init__(out self, var table: GpuOpTable[Self.dtype, Self.MAX_OPS]):
        self.op_table = table^

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return String(t"FusedGpuStage[{Self.dtype}, {Self.MAX_OPS}]")

    @inline(.always)
    def __len__(self) -> Int:
        return len(self.op_table)

    @inline(.always)
    def op_count(self) -> Int:
        return self.op_table.op_count()

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.op_table.is_empty()

    @inline(.always)
    def table(ref self) -> ref[self] GpuOpTable[Self.dtype, Self.MAX_OPS]:
        return self.op_table

    def __eq__(self, other: Self) -> Bool:
        return self.op_table == other.op_table

    def __ne__(self, other: Self) -> Bool:
        return self.op_table != other.op_table

    def __or__(self, other: Self) -> Self:
        """Fuses `self` followed by `other` into a single `GpuOpTable`."""
        return Self(self.op_table.concat(other.op_table))

    def __or__(self, entry: GpuOpEntry[Self.dtype]) -> Self:
        """Appends a single `GpuOpEntry` into this fused stage."""
        return Self(
            self.op_table.concat(GpuOpTable[Self.dtype, Self.MAX_OPS](entry))
        )

    def try_fuse(self, other: Self) raises -> Self:
        """Fuses `self` and `other`, raising `Error` if exceeding `MAX_OPS`."""
        return Self(self.op_table.try_concat(other.op_table))

    def optimize(self) -> Self:
        """Returns a compacted `FusedGpuStage` with `NOP`s stripped and affine ops folded.
        """
        return Self(self.op_table.fold_affine())

    @inline(.always)
    def eval_simd[
        width: SIMDLength, //
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.dtype, width]:
        return self.op_table.eval_simd(v)

    @inline(.always)
    def eval_scalar(self, x: Scalar[Self.dtype]) -> Scalar[Self.dtype]:
        return self.op_table.eval_scalar(x)

    def apply_spans(
        self,
        src: Span[Scalar[Self.dtype], _],
        dst: Span[mut=True, Scalar[Self.dtype], _],
    ) raises:
        """Evaluates this fused stage over `src` -> `dst` in one pass."""
        self.op_table.apply_host_span(src, dst)

    def apply_in_place(self, buf: Span[mut=True, Scalar[Self.dtype], _]):
        """Evaluates this fused stage in place over `buf` in one pass."""
        self.op_table.apply_host_in_place(buf)

    def apply_host_buffers(
        self,
        src: MaxHostBuffer[Self.dtype],
        mut dst: MaxHostBuffer[Self.dtype],
    ) raises:
        """Evaluates this fused stage across 4096B DMA-aligned `MaxHostBuffer`s.
        """
        self.op_table.apply_host_buffer(src, dst)

    def apply_host_buffer_in_place(self, mut buf: MaxHostBuffer[Self.dtype]):
        """Evaluates this fused stage in place on a 4096B `MaxHostBuffer`."""
        self.op_table.apply_host_buffer_in_place(buf)

    # Static stage factories
    @staticmethod
    def identity() -> Self:
        return Self()

    @staticmethod
    def scale(factor: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].scale(factor))

    @staticmethod
    def bias(offset: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].bias(offset))

    @staticmethod
    def linear(factor: Scalar[Self.dtype], offset: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].linear(factor, offset))

    @staticmethod
    def clamp(lo: Scalar[Self.dtype], hi: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].clamp(lo, hi))

    @staticmethod
    def relu() -> Self:
        return Self(GpuOpEntry[Self.dtype].relu())

    @staticmethod
    def leaky_relu(alpha: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].leaky_relu(alpha))

    @staticmethod
    def abs() -> Self:
        return Self(GpuOpEntry[Self.dtype].abs())

    @staticmethod
    def neg() -> Self:
        return Self(GpuOpEntry[Self.dtype].neg())

    @staticmethod
    def square() -> Self:
        return Self(GpuOpEntry[Self.dtype].square())

    @staticmethod
    def min_scalar(bound: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].min_scalar(bound))

    @staticmethod
    def max_scalar(bound: Scalar[Self.dtype]) -> Self:
        return Self(GpuOpEntry[Self.dtype].max_scalar(bound))

    @staticmethod
    def sigmoid() -> Self:
        return Self(GpuOpEntry[Self.dtype].sigmoid())

    @staticmethod
    def silu() -> Self:
        return Self(GpuOpEntry[Self.dtype].silu())

    # Fluent chain builders
    def then_scale(self, factor: Scalar[Self.dtype]) -> Self:
        return self | Self.scale(factor)

    def then_bias(self, offset: Scalar[Self.dtype]) -> Self:
        return self | Self.bias(offset)

    def then_linear(
        self, factor: Scalar[Self.dtype], offset: Scalar[Self.dtype]
    ) -> Self:
        return self | Self.linear(factor, offset)

    def then_clamp(
        self, lo: Scalar[Self.dtype], hi: Scalar[Self.dtype]
    ) -> Self:
        return self | Self.clamp(lo, hi)

    def then_relu(self) -> Self:
        return self | Self.relu()

    def then_leaky_relu(self, alpha: Scalar[Self.dtype]) -> Self:
        return self | Self.leaky_relu(alpha)

    def then_abs(self) -> Self:
        return self | Self.abs()

    def then_neg(self) -> Self:
        return self | Self.neg()

    def then_square(self) -> Self:
        return self | Self.square()

    def then_sigmoid(self) -> Self:
        return self | Self.sigmoid()

    def then_silu(self) -> Self:
        return self | Self.silu()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("FusedGpuStage(", self.op_table, ")")


def gpu_identity[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates an empty identity `FusedGpuStage`."""
    return FusedGpuStage[dtype, MAX_OPS].identity()


def gpu_scale[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](factor: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` scaling elements by `factor`."""
    return FusedGpuStage[dtype, MAX_OPS].scale(factor)


def gpu_bias[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](offset: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` adding `offset` to elements."""
    return FusedGpuStage[dtype, MAX_OPS].bias(offset)


def gpu_linear[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](factor: Scalar[dtype], offset: Scalar[dtype]) -> FusedGpuStage[
    dtype, MAX_OPS
]:
    """Creates a `FusedGpuStage` computing `x * factor + offset`."""
    return FusedGpuStage[dtype, MAX_OPS].linear(factor, offset)


def gpu_clamp[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](lo: Scalar[dtype], hi: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` clamping elements to `[lo, hi]`."""
    return FusedGpuStage[dtype, MAX_OPS].clamp(lo, hi)


def gpu_relu[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `max(x, 0)`."""
    return FusedGpuStage[dtype, MAX_OPS].relu()


def gpu_leaky_relu[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](alpha: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `x > 0 ? x : x * alpha`."""
    return FusedGpuStage[dtype, MAX_OPS].leaky_relu(alpha)


def gpu_abs[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `|x|`."""
    return FusedGpuStage[dtype, MAX_OPS].abs()


def gpu_neg[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `-x`."""
    return FusedGpuStage[dtype, MAX_OPS].neg()


def gpu_square[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `x * x`."""
    return FusedGpuStage[dtype, MAX_OPS].square()


def gpu_min_scalar[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](bound: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `min(x, bound)`."""
    return FusedGpuStage[dtype, MAX_OPS].min_scalar(bound)


def gpu_max_scalar[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](bound: Scalar[dtype]) -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `max(x, bound)`."""
    return FusedGpuStage[dtype, MAX_OPS].max_scalar(bound)


def gpu_sigmoid[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `1 / (1 + exp(-x))` (float dtypes).
    """
    return FusedGpuStage[dtype, MAX_OPS].sigmoid()


def gpu_silu[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
]() -> FusedGpuStage[dtype, MAX_OPS]:
    """Creates a `FusedGpuStage` computing `x / (1 + exp(-x))` (float dtypes).
    """
    return FusedGpuStage[dtype, MAX_OPS].silu()


# ===-----------------------------------------------------------------------===#
# Non-Blocking Dispatch Descriptor, Hooks, Receipts & Stats
# ===-----------------------------------------------------------------------===#


struct GpuDispatchDesc[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Copyable, Movable):
    """Non-blocking fused GPU dispatch descriptor passed to MAX or host-DMA backends.

    Carries 4096B DMA-aligned host buffer pointers, the `DevicePassable`
    `GpuOpTable`, 1D launch geometry (`grid_dim`, `block_dim`), the
    `MaxCompletionFlag` + `target_signal`, and optional `ShardWaker` /
    `DoorbellHandle` (`Gap 13.1`) so real async GPU backends wake parked shards
    immediately without blocking `DeviceEvent.synchronize()`.
    """

    var src_ptr: ImmPointer[Scalar[Self.dtype], ImmUnsafeUntrackedOrigin]
    var dst_ptr: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var elem_count: Int
    var table: GpuOpTable[Self.dtype, Self.MAX_OPS]
    var completion_flag: MaxCompletionFlag
    var target_signal: UInt64
    var grid_dim: Int
    var block_dim: Int
    var abi_version: UInt32
    var waker: Optional[ShardWaker]
    var doorbell: Optional[DoorbellHandle]

    def __init__(
        out self,
        src_ptr: ImmPointer[Scalar[Self.dtype], ImmUnsafeUntrackedOrigin],
        dst_ptr: MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        elem_count: Int,
        table: GpuOpTable[Self.dtype, Self.MAX_OPS],
        completion_flag: MaxCompletionFlag,
        target_signal: UInt64,
        grid_dim: Int,
        block_dim: Int,
        abi_version: UInt32,
        waker: Optional[ShardWaker] = None,
        doorbell: Optional[DoorbellHandle] = None,
    ):
        self.src_ptr = src_ptr
        self.dst_ptr = dst_ptr
        self.elem_count = elem_count
        self.table = table.copy()
        self.completion_flag = completion_flag.copy()
        self.target_signal = target_signal
        self.grid_dim = grid_dim
        self.block_dim = block_dim
        self.abi_version = abi_version
        self.waker = waker.copy()
        self.doorbell = doorbell.copy()

    @inline(.always)
    def is_dma_aligned(self) -> Bool:
        """Returns `True` iff both `src_ptr` and `dst_ptr` are 4096B DMA-aligned.
        """
        var s_addr = UInt(Int(self.src_ptr))
        var d_addr = UInt(Int(self.dst_ptr))
        return (s_addr & UInt(4095)) == UInt(0) and (
            d_addr & UInt(4095)
        ) == UInt(0)

    @inline(.always)
    def ring_doorbell(self):
        """Wakes a parked reactor shard after async GPU completion (`Gap 13.1`).
        """
        if case .some(ref db) = self.doorbell:
            db.ring_if_parked()

    @inline(.always)
    def wake_op(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ):
        """Injects `op` onto the owning shard via `ShardWaker` (`Gap 13.1`)."""
        if case .some(ref w) = self.waker:
            w.wake_header(op)


comptime GpuDispatchFn[dtype: DType, MAX_OPS: Int] = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ImmPointer[GpuDispatchDesc[dtype, MAX_OPS], ImmUnsafeUntrackedOrigin],
) thin -> Int32
"""Non-blocking MAX GPU dispatch callback returning `0` on enqueue success or negative `IoError.code`.

On a MAX GPU host, the callback enqueues H2D copy, a single fused
`ctx.enqueue_function[kernel](..., desc[].table, desc[].elem_count, grid_dim=..., block_dim=...)`,
D2H copy, and stream completion signaling of `desc[].completion_flag.signal(desc[].target_signal)`
WITHOUT calling `DeviceEvent.synchronize()` or `ctx.synchronize()`.
"""


struct MaxGpuDispatchHooks[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Copyable, Movable):
    """Guarded external MAX GPU dispatch hook configuration."""

    var dispatch_fn: GpuDispatchFn[Self.dtype, Self.MAX_OPS]
    var device_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var block_dim: Int
    var flag_load_fn: Optional[MaxFlagLoadFn]
    var flag_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        dispatch_fn: GpuDispatchFn[Self.dtype, Self.MAX_OPS],
        device_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        block_dim: Int = DEFAULT_GPU_BLOCK_DIM,
        flag_load_fn: Optional[MaxFlagLoadFn] = None,
        flag_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]] = None,
    ):
        self.dispatch_fn = dispatch_fn
        self.device_ctx = device_ctx
        self.block_dim = block_dim if block_dim > 0 else DEFAULT_GPU_BLOCK_DIM
        self.flag_load_fn = flag_load_fn
        self.flag_ctx = flag_ctx


@fieldwise_init
struct GpuDispatchStats(
    Copyable, Defaultable, Equatable, Movable, TrivialRegisterPassable, Writable
):
    """Counters proving single-dispatch fusion and zero blocking reactor syncs.
    """

    var total_dispatches: Int
    var total_ops_fused: Int
    var total_elements: Int
    var max_chain_len: Int
    var async_submissions: Int
    var external_hook_dispatches: Int
    var blocking_sync_calls: Int

    def __init__(out self):
        self.total_dispatches = 0
        self.total_ops_fused = 0
        self.total_elements = 0
        self.max_chain_len = 0
        self.async_submissions = 0
        self.external_hook_dispatches = 0
        self.blocking_sync_calls = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "GpuDispatchStats(dispatches=",
            self.total_dispatches,
            ", ops_fused=",
            self.total_ops_fused,
            ", elements=",
            self.total_elements,
            ", max_chain=",
            self.max_chain_len,
            ", async=",
            self.async_submissions,
            ", max_hooks=",
            self.external_hook_dispatches,
            ", blocking_syncs=",
            self.blocking_sync_calls,
            ")",
        )


@fieldwise_init
struct GpuDispatchReceipt(
    Copyable, Defaultable, Equatable, Movable, TrivialRegisterPassable, Writable
):
    """Completion metadata delivered by `GpuPipelineSender` or `execute_host_buffers`.
    """

    var elem_count: Int
    var ops_fused: Int
    var dispatch_count: Int
    var signal_value: UInt64
    var backend: GpuBackendKind

    def __init__(out self):
        self.elem_count = 0
        self.ops_fused = 0
        self.dispatch_count = 0
        self.signal_value = 0
        self.backend = GpuBackendKind.HOST_DMA_INLINE

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "GpuDispatchReceipt(elems=",
            self.elem_count,
            ", ops_fused=",
            self.ops_fused,
            ", dispatches=",
            self.dispatch_count,
            ", signal=",
            self.signal_value,
            ", backend=",
            self.backend,
            ")",
        )


# ===-----------------------------------------------------------------------===#
# Deferred Handle (`SimProactor` DST) & Off-Reactor Async Worker
# ===-----------------------------------------------------------------------===#


struct GpuPendingDispatch[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Deinitable, Movable):
    """Handle for a deferred non-blocking GPU dispatch (deterministic testing).

    Retains refcounted `MaxHostBuffer` and `MaxCompletionFlag` handles so
    DMA memory remains valid even if the caller drops its own references.
    Calling `complete()` executes the entire fused `GpuOpTable` in one pass,
    signals `MaxCompletionFlag`, and optionally rings the shard `DoorbellHandle`.
    """

    var src_buf: MaxHostBuffer[Self.dtype]
    var dst_buf: MaxHostBuffer[Self.dtype]
    var table: GpuOpTable[Self.dtype, Self.MAX_OPS]
    var flag: MaxCompletionFlag
    var target_signal: UInt64
    var doorbell: Optional[DoorbellHandle]
    var completed: Bool

    def __init__(
        out self,
        src_buf: MaxHostBuffer[Self.dtype],
        dst_buf: MaxHostBuffer[Self.dtype],
        table: GpuOpTable[Self.dtype, Self.MAX_OPS],
        flag: MaxCompletionFlag,
        target_signal: UInt64,
        doorbell: Optional[DoorbellHandle] = None,
    ):
        self.src_buf = src_buf.copy()
        self.dst_buf = dst_buf.copy()
        self.table = table.copy()
        self.flag = flag.copy()
        self.target_signal = target_signal
        self.doorbell = doorbell.copy()
        self.completed = False

    @inline(.always)
    def is_ready(self) -> Bool:
        """Strictly non-blocking `CompletionFlag.load() >= target_signal` check.
        """
        return self.flag.load() >= self.target_signal

    def complete(mut self):
        """Executes the fused op-table in one pass and signals completion."""
        if self.completed:
            return
        self.completed = True
        var n = len(self.src_buf)
        if n > 0 and n == len(self.dst_buf):
            var src_p = (
                self.src_buf.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            self.table.apply_host_ptrs(src_p, self.dst_buf.unsafe_ptr(), n)
        self.flag.signal(self.target_signal)
        if case .some(db) = self.doorbell:
            db.ring_if_parked()


struct _AsyncGpuJob[dtype: DType, MAX_OPS: Int](Copyable, Movable):
    var src_buf: MaxHostBuffer[Self.dtype]
    var dst_buf: MaxHostBuffer[Self.dtype]
    var table: GpuOpTable[Self.dtype, Self.MAX_OPS]
    var flag: MaxCompletionFlag
    var target_signal: UInt64
    var doorbell: Optional[DoorbellHandle]

    def __init__(
        out self,
        src_buf: MaxHostBuffer[Self.dtype],
        dst_buf: MaxHostBuffer[Self.dtype],
        table: GpuOpTable[Self.dtype, Self.MAX_OPS],
        flag: MaxCompletionFlag,
        target_signal: UInt64,
        doorbell: Optional[DoorbellHandle],
    ):
        self.src_buf = src_buf.copy()
        self.dst_buf = dst_buf.copy()
        self.table = table.copy()
        self.flag = flag.copy()
        self.target_signal = target_signal
        self.doorbell = doorbell.copy()


@inline(.always)
def _gpu_pt_mutex_init(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_mutex_init", c_int](m, null_attr)
    else:
        return -1


@inline(.always)
def _gpu_pt_mutex_destroy(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_destroy", c_int](m)
    else:
        return 0


@inline(.always)
def _gpu_pt_mutex_lock(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_lock", c_int](m)
    else:
        return -1


@inline(.always)
def _gpu_pt_mutex_unlock(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_unlock", c_int](m)
    else:
        return -1


@inline(.always)
def _gpu_pt_cond_init(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_cond_init", c_int](c, null_attr)
    else:
        return -1


@inline(.always)
def _gpu_pt_cond_destroy(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_destroy", c_int](c)
    else:
        return 0


@inline(.always)
def _gpu_pt_cond_wait(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_wait", c_int](c, m)
    else:
        return -1


@inline(.always)
def _gpu_pt_cond_signal(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_signal", c_int](c)
    else:
        return -1


@inline(.always)
def _gpu_pt_cond_broadcast(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_broadcast", c_int](c)
    else:
        return -1


struct _GpuWorkerShared[dtype: DType, MAX_OPS: Int](
    Defaultable, Deinitable, not Movable
):
    """Heap-pinned ring-buffered queue, condvar parking, and metrics for `GpuPipelineExecutor`.
    """

    var _mutex: Array[UInt64, 8]
    var _cond: Array[UInt64, 8]
    var _sync_init: Bool
    var _slots: List[Optional[_AsyncGpuJob[Self.dtype, Self.MAX_OPS]]]
    var _head: Int
    var _count: Int
    var _waiters: Int
    var _pending: Atomic[Int]
    var _stop: Atomic[UInt8]
    var _next_signal: Atomic[UInt64]
    var _total_dispatches: Atomic[Int]
    var _total_ops_fused: Atomic[Int]
    var _total_elements: Atomic[Int]
    var _max_chain_len: Atomic[Int]
    var _async_submissions: Atomic[Int]
    var _external_hook_dispatches: Atomic[Int]

    def __init__(out self):
        self._mutex = Array[UInt64, 8](fill=UInt64(0))
        self._cond = Array[UInt64, 8](fill=UInt64(0))
        self._sync_init = False
        self._slots = List[Optional[_AsyncGpuJob[Self.dtype, Self.MAX_OPS]]](
            length=16, fill=None
        )
        self._head = 0
        self._count = 0
        self._waiters = 0
        self._pending = Atomic[Int](0)
        self._stop = Atomic[UInt8](0)
        self._next_signal = Atomic[UInt64](UInt64(1))
        self._total_dispatches = Atomic[Int](0)
        self._total_ops_fused = Atomic[Int](0)
        self._total_elements = Atomic[Int](0)
        self._max_chain_len = Atomic[Int](0)
        self._async_submissions = Atomic[Int](0)
        self._external_hook_dispatches = Atomic[Int](0)

    def __deinit__(deinit self):
        if self._sync_init:
            var cp = (
                self._cond.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var mp = (
                self._mutex.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _ = _gpu_pt_cond_destroy(cp)
            _ = _gpu_pt_mutex_destroy(mp)

    @inline(.always)
    def _mutex_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._mutex.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def _cond_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._cond.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def ensure_sync_init(mut self) -> Bool:
        """Initializes POSIX mutex and condvar once pinned in heap storage."""
        if self._sync_init:
            return True
        if _gpu_pt_mutex_init(self._mutex_ptr()) != 0:
            return False
        if _gpu_pt_cond_init(self._cond_ptr()) != 0:
            _ = _gpu_pt_mutex_destroy(self._mutex_ptr())
            return False
        self._sync_init = True
        return True

    @inline(.always)
    def next_signal(mut self) -> UInt64:
        return self._next_signal.fetch_add[ordering=Ordering.relaxed](UInt64(1))

    @inline(.always)
    def record_dispatch(
        mut self,
        ops_fused: Int,
        elem_count: Int,
        is_async: Bool,
        is_external_hook: Bool,
    ):
        _ = self._total_dispatches.fetch_add[ordering=Ordering.relaxed](1)
        _ = self._total_ops_fused.fetch_add[ordering=Ordering.relaxed](
            ops_fused
        )
        _ = self._total_elements.fetch_add[ordering=Ordering.relaxed](
            elem_count
        )
        if is_async:
            _ = self._async_submissions.fetch_add[ordering=Ordering.relaxed](1)
        if is_external_hook:
            _ = self._external_hook_dispatches.fetch_add[
                ordering=Ordering.relaxed
            ](1)
        while True:
            var cur = self._max_chain_len.load[ordering=Ordering.relaxed]()
            if ops_fused <= cur:
                break
            if self._max_chain_len.compare_exchange[
                success_ordering=Ordering.relaxed,
                failure_ordering=Ordering.relaxed,
            ](cur, ops_fused):
                break

    def snapshot_stats(self) -> GpuDispatchStats:
        return GpuDispatchStats(
            total_dispatches=self._total_dispatches.load[
                ordering=Ordering.acquire
            ](),
            total_ops_fused=self._total_ops_fused.load[
                ordering=Ordering.acquire
            ](),
            total_elements=self._total_elements.load[
                ordering=Ordering.acquire
            ](),
            max_chain_len=self._max_chain_len.load[ordering=Ordering.acquire](),
            async_submissions=self._async_submissions.load[
                ordering=Ordering.acquire
            ](),
            external_hook_dispatches=self._external_hook_dispatches.load[
                ordering=Ordering.acquire
            ](),
            blocking_sync_calls=0,
        )

    def queue_capacity(mut self) -> Int:
        if not self._sync_init:
            return len(self._slots)
        _ = _gpu_pt_mutex_lock(self._mutex_ptr())
        var cap = len(self._slots)
        _ = _gpu_pt_mutex_unlock(self._mutex_ptr())
        return cap

    def push_job(mut self, var job: _AsyncGpuJob[Self.dtype, Self.MAX_OPS]):
        _ = _gpu_pt_mutex_lock(self._mutex_ptr())
        var cap = len(self._slots)
        if self._count == cap:
            var new_cap = cap * 2 if cap > 0 else 16
            var new_slots = List[
                Optional[_AsyncGpuJob[Self.dtype, Self.MAX_OPS]]
            ](length=new_cap, fill=None)
            var mask = cap - 1
            for i in range(self._count):
                var src_idx = (self._head + i) & mask
                new_slots[i] = self._slots[src_idx].copy()
                self._slots[src_idx] = None
            self._slots = new_slots^
            self._head = 0
            cap = new_cap
        var tail = (self._head + self._count) & (cap - 1)
        self._slots[tail] = Optional(job^)
        self._count += 1
        _ = self._pending.fetch_add[ordering=Ordering.release](1)
        if self._waiters > 0:
            _ = _gpu_pt_cond_signal(self._cond_ptr())
        _ = _gpu_pt_mutex_unlock(self._mutex_ptr())

    def wait_pop_job(
        mut self,
    ) -> Optional[_AsyncGpuJob[Self.dtype, Self.MAX_OPS]]:
        _ = _gpu_pt_mutex_lock(self._mutex_ptr())
        while self._count == 0:
            if self._stop.load[ordering=Ordering.acquire]() != UInt8(0):
                _ = _gpu_pt_mutex_unlock(self._mutex_ptr())
                return None
            self._waiters += 1
            _ = _gpu_pt_cond_wait(self._cond_ptr(), self._mutex_ptr())
            self._waiters -= 1
        var job_opt = self._slots[self._head].copy()
        self._slots[self._head] = None
        self._head = (self._head + 1) & (len(self._slots) - 1)
        self._count -= 1
        _ = _gpu_pt_mutex_unlock(self._mutex_ptr())
        return job_opt^

    def request_stop(mut self):
        if self._sync_init:
            _ = _gpu_pt_mutex_lock(self._mutex_ptr())
            self._stop.store[ordering=Ordering.release](UInt8(1))
            _ = _gpu_pt_cond_broadcast(self._cond_ptr())
            _ = _gpu_pt_mutex_unlock(self._mutex_ptr())
        else:
            self._stop.store[ordering=Ordering.release](UInt8(1))


def _gpu_worker_entry[
    dtype: DType, MAX_OPS: Int
](arg: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> MutOpaquePointer[
    MutUnsafeUntrackedOrigin
]:
    """Off-reactor worker executing fused op-tables and signaling `MaxCompletionFlag`.
    """
    _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var shared = arg.unsafe_bitcast[_GpuWorkerShared[dtype, MAX_OPS]]()
    while True:
        var job_opt = shared[].wait_pop_job()
        if case .some(job) = job_opt:
            var n = len(job.src_buf)
            if n > 0 and n == len(job.dst_buf):
                var src_p = (
                    job.src_buf.unsafe_ptr()
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                job.table.apply_host_ptrs(src_p, job.dst_buf.unsafe_ptr(), n)
            job.flag.signal(job.target_signal)
            if case .some(db) = job.doorbell:
                db.ring_if_parked()
            _ = shared[]._pending.fetch_sub[ordering=Ordering.release](1)
        else:
            break
    return arg


# ===-----------------------------------------------------------------------===#
# `GpuPipelineExecutor` (Non-Blocking Reactor Integration)
# ===-----------------------------------------------------------------------===#


struct GpuPipelineExecutor[
    dtype: DType = DType.float32, MAX_OPS: Int = DEFAULT_GPU_MAX_OPS
](Deinitable, not Movable):
    """Non-blocking fused GPU pipeline dispatcher integrated with `GpuCompletionBridge`.

    Supports:
      - `HOST_DMA_INLINE`: single-pass SIMD execution over 4096B `MaxHostBuffer`.
      - `HOST_DMA_DEFERRED`: deterministic deferred completion for `SimProactor`.
      - `HOST_DMA_ASYNC_WORKER`: lazy off-reactor thread signaling
        `MaxCompletionFlag` + `DoorbellHandle` so `CoreShard` never blocks.
      - `MAX_DEVICE_HOOK`: guarded external MAX GPU stream enqueue hook polling
        `CompletionFlag` via `MaxGpuEventPoller` (NEVER `DeviceEvent.synchronize()`).
    """

    var _backend: GpuBackendKind
    var _block_dim: Int
    var _max_hooks: Optional[MaxGpuDispatchHooks[Self.dtype, Self.MAX_OPS]]
    var _shared: OwnedPointer[_GpuWorkerShared[Self.dtype, Self.MAX_OPS]]
    var _worker_thread: Thread
    var _worker_started: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        backend: GpuBackendKind = GpuBackendKind.HOST_DMA_ASYNC_WORKER,
        block_dim: Int = DEFAULT_GPU_BLOCK_DIM,
    ):
        self._backend = backend
        self._block_dim = block_dim if block_dim > 0 else DEFAULT_GPU_BLOCK_DIM
        self._max_hooks = None

        def _mk_shared() -> _GpuWorkerShared[Self.dtype, Self.MAX_OPS]:
            return _GpuWorkerShared[Self.dtype, Self.MAX_OPS]()

        self._shared = OwnedPointer[_GpuWorkerShared[Self.dtype, Self.MAX_OPS]](
            init_with=_mk_shared
        )
        self._worker_thread = Thread()
        self._worker_started = False
        self._pin = None

    def __init__(
        out self,
        hooks: MaxGpuDispatchHooks[Self.dtype, Self.MAX_OPS],
    ):
        """Creates an executor configured for guarded `MAX_DEVICE_HOOK` dispatch.
        """
        self._backend = GpuBackendKind.MAX_DEVICE_HOOK
        self._block_dim = (
            hooks.block_dim if hooks.block_dim > 0 else DEFAULT_GPU_BLOCK_DIM
        )
        self._max_hooks = Optional(hooks.copy())

        def _mk_shared() -> _GpuWorkerShared[Self.dtype, Self.MAX_OPS]:
            return _GpuWorkerShared[Self.dtype, Self.MAX_OPS]()

        self._shared = OwnedPointer[_GpuWorkerShared[Self.dtype, Self.MAX_OPS]](
            init_with=_mk_shared
        )
        self._worker_thread = Thread()
        self._worker_started = False
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        var p = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._pin = Optional(p)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](p)

    @inline(.always)
    def backend_kind(self) -> GpuBackendKind:
        return self._backend

    @inline(.always)
    def block_dim(self) -> Int:
        return self._block_dim

    @inline(.always)
    def stats(self) -> GpuDispatchStats:
        return self._shared[].snapshot_stats()

    @inline(.always)
    def peek_next_signal(self) -> UInt64:
        """Returns the next monotonic `MaxCompletionFlag` signal value to be assigned.
        """
        return self._shared[]._next_signal.load[ordering=Ordering.acquire]()

    @inline(.always)
    def pending_jobs(self) -> Int:
        return self._shared[]._pending.load[ordering=Ordering.acquire]()

    def set_max_hooks(
        mut self, hooks: MaxGpuDispatchHooks[Self.dtype, Self.MAX_OPS]
    ):
        """Registers external MAX GPU dispatch hooks and switches to `MAX_DEVICE_HOOK`.
        """
        self._max_hooks = Optional(hooks.copy())
        self._block_dim = hooks.block_dim
        self._backend = GpuBackendKind.MAX_DEVICE_HOOK

    def worker_queue_capacity(self) -> Int:
        """Returns the current ring-buffer slot capacity of the async worker queue.
        """
        return self._shared.ptr().unsafe_mut_cast[True]()[].queue_capacity()

    def _ensure_worker_started(mut self) -> Bool:
        if self._worker_started:
            return True
        comptime if (
            not CompilationTarget.is_macos()
            and not CompilationTarget.is_linux()
        ):
            return False
        else:
            var sh_ptr = (
                self._shared.ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if not sh_ptr[].ensure_sync_init():
                return False
            try:
                self._worker_thread = Thread.spawn(
                    _gpu_worker_entry[Self.dtype, Self.MAX_OPS],
                    sh_ptr.unsafe_bitcast[NoneType](),
                )
                self._worker_started = True
                return True
            except:
                return False

    def execute_host_buffers(
        mut self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        mut dst: MaxHostBuffer[Self.dtype],
    ) raises -> GpuDispatchReceipt:
        """Executes `stage` across 4096B DMA-aligned `MaxHostBuffer`s in 1 pass.
        """
        var n = len(src)
        if n != len(dst):
            raise Error(
                String(
                    t"MaxHostBuffer length mismatch: src={n}, dst={len(dst)}"
                )
            )
        stage.apply_host_buffers(src, dst)
        var sh = self._shared.ptr().unsafe_mut_cast[True]()
        var sig = sh[].next_signal()
        sh[].record_dispatch(stage.op_count(), n, False, False)
        return GpuDispatchReceipt(
            elem_count=n,
            ops_fused=stage.op_count(),
            dispatch_count=1,
            signal_value=sig,
            backend=GpuBackendKind.HOST_DMA_INLINE,
        )

    def submit_deferred[
        Q: EventQueryProvider
    ](
        mut self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        mut bridge: GpuCompletionBridge[Q],
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ring_doorbell: Bool = False,
    ) raises -> GpuPendingDispatch[Self.dtype, Self.MAX_OPS]:
        """Registers a deferred non-blocking fused GPU submission on `bridge`.

        Does not execute or signal until `handle.complete()` is called, enabling
        deterministic tick-by-tick `SimProactor` reactor testing.
        """
        var n = len(src)
        if n != len(dst):
            raise Error(
                String(
                    t"MaxHostBuffer length mismatch: src={n}, dst={len(dst)}"
                )
            )
        var sh = self._shared.ptr().unsafe_mut_cast[True]()
        var sig = sh[].next_signal()
        var flag = MaxCompletionFlag()
        _ = bridge.register_poll[MaxGpuEventPoller](
            MaxGpuEventPoller(flag, target_value=sig), op
        )
        sh[].record_dispatch(stage.op_count(), n, True, False)
        var db: Optional[DoorbellHandle] = Optional(
            bridge.waker.doorbell.copy()
        ) if ring_doorbell else None
        return GpuPendingDispatch[Self.dtype, Self.MAX_OPS](
            src, dst, stage.op_table, flag, sig, db
        )

    def _submit_internal[
        Q: EventQueryProvider
    ](
        mut self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        mut bridge: GpuCompletionBridge[Q],
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ring_doorbell: Bool,
        completion_flag: Optional[MaxCompletionFlag] = None,
    ) -> Tuple[Int32, UInt64, MaxCompletionFlag]:
        var n = len(src)
        var flag: MaxCompletionFlag
        if case .some(ref f) = completion_flag:
            flag = f.copy()
        else:
            flag = MaxCompletionFlag()
        if n != len(dst):
            return (IoError.INVAL.code, UInt64(0), flag^)

        var sh = self._shared.ptr().unsafe_mut_cast[True]()
        var sig = sh[].next_signal()

        if self._backend == GpuBackendKind.MAX_DEVICE_HOOK:
            guard case .some(ref hooks) = self._max_hooks else:
                return (IoError.NOT_SUPPORTED.code, UInt64(0), flag^)

            var block_dim = hooks.block_dim
            var grid_dim = ceildiv(n, block_dim) if n > 0 else 0
            var src_p = (
                src.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var desc = GpuDispatchDesc[Self.dtype, Self.MAX_OPS](
                src_ptr=src_p,
                dst_ptr=dst.unsafe_ptr(),
                elem_count=n,
                table=stage.op_table.copy(),
                completion_flag=flag.copy(),
                target_signal=sig,
                grid_dim=grid_dim,
                block_dim=block_dim,
                abi_version=MAX_KERNEL_ABI_VERSION,
                waker=Optional(bridge.waker.copy()),
                doorbell=Optional(bridge.waker.doorbell.copy()),
            )
            var desc_ptr = (
                Pointer(to=desc)
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var rc = hooks.dispatch_fn(hooks.device_ctx, desc_ptr)
            _ = desc^
            if rc < 0:
                return (rc, UInt64(0), flag^)

            if case .some(lfn) = hooks.flag_load_fn:
                if case .some(fctx) = hooks.flag_ctx:
                    _ = bridge.register_poll[MaxGpuEventPoller](
                        MaxGpuEventPoller(lfn, fctx, target_value=sig), op
                    )
                else:
                    _ = bridge.register_poll[MaxGpuEventPoller](
                        MaxGpuEventPoller(flag, target_value=sig), op
                    )
            else:
                _ = bridge.register_poll[MaxGpuEventPoller](
                    MaxGpuEventPoller(flag, target_value=sig), op
                )
            sh[].record_dispatch(stage.op_count(), n, True, True)
            return (Int32(0), sig, flag^)

        if self._backend == GpuBackendKind.HOST_DMA_DEFERRED:
            _ = bridge.register_poll[MaxGpuEventPoller](
                MaxGpuEventPoller(flag, target_value=sig), op
            )
            sh[].record_dispatch(stage.op_count(), n, True, False)
            return (Int32(0), sig, flag^)

        if (
            self._backend == GpuBackendKind.HOST_DMA_ASYNC_WORKER
            and self._ensure_worker_started()
        ):
            _ = bridge.register_poll[MaxGpuEventPoller](
                MaxGpuEventPoller(flag, target_value=sig), op
            )
            var db: Optional[DoorbellHandle] = Optional(
                bridge.waker.doorbell.copy()
            ) if ring_doorbell else None
            var job = _AsyncGpuJob[Self.dtype, Self.MAX_OPS](
                src, dst, stage.op_table, flag, sig, db
            )
            var sh_w = self._shared.ptr().unsafe_mut_cast[True]()
            sh_w[].record_dispatch(stage.op_count(), n, True, False)
            sh_w[].push_job(job^)
            return (Int32(0), sig, flag^)

        # HOST_DMA_INLINE (single-thread fallback): 1-pass SIMD + non-blocking flag poll
        _ = bridge.register_poll[MaxGpuEventPoller](
            MaxGpuEventPoller(flag, target_value=sig), op
        )
        if n > 0:
            var src_p = (
                src.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            stage.op_table.apply_host_ptrs(src_p, dst.unsafe_ptr(), n)
        flag.signal(sig)
        var sh_i = self._shared.ptr().unsafe_mut_cast[True]()
        sh_i[].record_dispatch(stage.op_count(), n, True, False)
        return (Int32(0), sig, flag^)

    def submit_async[
        Q: EventQueryProvider
    ](
        mut self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        mut bridge: GpuCompletionBridge[Q],
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ring_doorbell: Bool = True,
        completion_flag: Optional[MaxCompletionFlag] = None,
    ) raises -> MaxCompletionFlag:
        """Submits `stage` non-blockingly and registers a `MaxGpuEventPoller` on `bridge`.

        NEVER calls `DeviceEvent.synchronize()` on the reactor thread.
        """
        var res = self._submit_internal(
            stage, src, dst, bridge, op, ring_doorbell, completion_flag
        )
        var rc = res[0]
        if rc < 0:
            raise Error(
                String(
                    t"GpuPipelineExecutor.submit_async failed: {IoError(rc)}"
                )
            )
        return res[2].copy()

    def submit_sender[
        Q: EventQueryProvider,
        exec_origin: MutOrigin,
        bridge_origin: MutOrigin,
        //,
    ](
        ref[exec_origin] self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        ref[bridge_origin] bridge: GpuCompletionBridge[Q],
        ring_doorbell: Bool = True,
        completion_flag: Optional[MaxCompletionFlag] = None,
    ) -> GpuPipelineSender[
        Self.dtype, Self.MAX_OPS, Q, exec_origin, bridge_origin
    ]:
        """Creates an origin-tracked Layer-0 P2300 `Sender` borrowing `self` and `bridge`.

        Tracks `exec_origin` and `bridge_origin` at compile time (`BL-07`, 0 B /
        0 ns overhead) so Mojo's ASAP pass guarantees both `self` and `bridge`
        outlive the returned `GpuPipelineSender` and its connected `GpuPipelineOp`.
        """
        self._ensure_pinned()
        bridge._ensure_pinned()
        return GpuPipelineSender[
            Self.dtype, Self.MAX_OPS, Q, exec_origin, bridge_origin
        ](
            Pointer(to=self),
            Pointer(to=bridge),
            stage,
            src,
            dst,
            ring_doorbell,
            completion_flag,
        )

    def submit_sender[
        Q: EventQueryProvider,
        exec_origin: MutOrigin,
        bridge_origin: MutOrigin,
        //,
    ](
        ref[exec_origin] self,
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        bridge: MutPointer[GpuCompletionBridge[Q], bridge_origin],
        ring_doorbell: Bool = True,
        completion_flag: Optional[MaxCompletionFlag] = None,
    ) -> GpuPipelineSender[
        Self.dtype, Self.MAX_OPS, Q, exec_origin, bridge_origin
    ]:
        """Creates a Layer-0 P2300 `Sender` tracking `exec_origin` and `bridge_origin`.
        """
        self._ensure_pinned()
        bridge[]._ensure_pinned()
        return GpuPipelineSender[
            Self.dtype, Self.MAX_OPS, Q, exec_origin, bridge_origin
        ](
            Pointer(to=self),
            bridge,
            stage,
            src,
            dst,
            ring_doorbell,
            completion_flag,
        )

    def drain(mut self):
        """Waits for all queued off-reactor worker jobs to finish (for cleanup/tests).
        """
        if not self._worker_started:
            return
        while self._shared[]._pending.load[ordering=Ordering.acquire]() > 0:
            cpu_relax()

    def shutdown(mut self):
        """Drains pending off-reactor jobs and joins the worker thread cleanly.
        """
        if self._worker_started:
            self.drain()
            var sh = self._shared.ptr().unsafe_mut_cast[True]()
            sh[].request_stop()
            _ = self._worker_thread.join()
            keep(self._shared)
            self._worker_started = False

    def __deinit__(deinit self):
        if self._worker_started:
            while self._shared[]._pending.load[ordering=Ordering.acquire]() > 0:
                cpu_relax()
            var sh = self._shared.ptr().unsafe_mut_cast[True]()
            sh[].request_stop()
            _ = self._worker_thread.join()
        # Keep `self._shared` alive until after `_worker_thread.join()` returns
        # so Mojo's ASAP field destruction cannot destroy/free `_GpuWorkerShared`
        # while `_gpu_worker_entry` is still waking from `pthread_cond_wait`.
        _ = self._shared^


# ===-----------------------------------------------------------------------===#
# Zero-Vtable Layer-0 P2300 `GpuPipelineSender` & `GpuPipelineOp`
# ===-----------------------------------------------------------------------===#


struct GpuPipelineOp[
    dtype: DType,
    MAX_OPS: Int,
    Q: EventQueryProvider,
    R: Receiver,
    exec_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    bridge_origin: MutOrigin = MutUnsafeUntrackedOrigin,
](not Movable, OperationState):
    """Pinned zero-vtable Layer-0 P2300 operation state for a fused GPU pipeline.

    Tracks `exec_origin` and `bridge_origin` at compile time (`BL-07`) so both
    the executor and completion bridge are guaranteed to outlive the in-flight
    operation without manual keep-alives. Polls `MaxCompletionFlag`
    non-blockingly via `CoreShard` Step C `TickPollHook` and supports
    cooperative `StopToken` cancellation via `GpuCompletionBridge.cancel_event`.
    """

    var _header: IntrusiveOpHeader
    var _executor: MutPointer[
        GpuPipelineExecutor[Self.dtype, Self.MAX_OPS], Self.exec_origin
    ]
    var _bridge: MutPointer[GpuCompletionBridge[Self.Q], Self.bridge_origin]
    var _stage: FusedGpuStage[Self.dtype, Self.MAX_OPS]
    var _src: MaxHostBuffer[Self.dtype]
    var _dst: MaxHostBuffer[Self.dtype]
    var _ring_doorbell: Bool
    var _completion_flag: Optional[MaxCompletionFlag]
    var _signal_val: UInt64
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _registered: Bool
    var _done: Bool

    def __init__(
        out self,
        executor: MutPointer[
            GpuPipelineExecutor[Self.dtype, Self.MAX_OPS], Self.exec_origin
        ],
        bridge: MutPointer[GpuCompletionBridge[Self.Q], Self.bridge_origin],
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        ring_doorbell: Bool,
        completion_flag: Optional[MaxCompletionFlag],
        var recv: Self.R,
    ):
        self._header = IntrusiveOpHeader(OpKind.POLL, Self._on_complete)
        self._executor = executor
        self._bridge = bridge
        self._stage = stage.copy()
        self._src = src.copy()
        self._dst = dst.copy()
        self._ring_doorbell = ring_doorbell
        self._completion_flag = completion_flag.copy()
        self._signal_val = UInt64(0)
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._registered = False
        self._done = False

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                var receipt = GpuDispatchReceipt(
                    elem_count=len(sp[]._src),
                    ops_fused=sp[]._stage.op_count(),
                    dispatch_count=1,
                    signal_value=sp[]._signal_val,
                    backend=sp[]._executor[].backend_kind(),
                )
                r^.set_value(worker, receipt)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        _ = sp[]._bridge[].cancel_event(hdr_ptr)
        sp[]._header.state = OpStateCode.DONE
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        # Escape whole `self` so LLVM SROA never splits fields past offset 32.
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self_ptr[]._done = True
                        self_ptr[]._header.state = OpStateCode.DONE
                        self_ptr[]._has_recv = False
                        var r = (
                            self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
                        )
                        r^.set_stopped(worker)
                        return
                    self_ptr[]._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )

        self_ptr[]._header.reset(OpKind.POLL, Self._on_complete)
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var res = (
            self_ptr[]
            ._executor[]
            ._submit_internal(
                self_ptr[]._stage,
                self_ptr[]._src,
                self_ptr[]._dst,
                self_ptr[]._bridge[],
                hdr_ptr,
                self_ptr[]._ring_doorbell,
                self_ptr[]._completion_flag,
            )
        )
        var rc = res[0]
        if rc < 0:
            self_ptr[]._done = True
            self_ptr[]._header.state = OpStateCode.DONE
            if self_ptr[]._has_recv:
                self_ptr[]._has_recv = False
                var r = self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
                r^.set_error(worker, IoError(rc))
            return

        self_ptr[]._signal_val = res[1]
        self_ptr[]._registered = True
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not self_ptr[]._done:
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._registered and not self._done:
            var hdr_ptr = (
                Pointer(to=self)
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                .unsafe_bitcast[IntrusiveOpHeader]()
            )
            _ = self._bridge[].cancel_event(hdr_ptr)
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct GpuPipelineSender[
    dtype: DType = DType.float32,
    MAX_OPS: Int = DEFAULT_GPU_MAX_OPS,
    Q: EventQueryProvider = MaxGpuEventPoller,
    exec_origin: MutOrigin = MutUnsafeUntrackedOrigin,
    bridge_origin: MutOrigin = MutUnsafeUntrackedOrigin,
](ComposableSender, StopAwareSender):
    """Layer-0 P2300 `Sender` & `StopAwareSender` for non-blocking fused GPU pipelines.

    Tracks `exec_origin` and `bridge_origin` at compile time (`BL-07`) and
    composes directly with `CoreShard.block_on`, `Then`, `WithTimeout`, and
    `WithStopToken` without blocking the reactor thread.
    """

    comptime Value = GpuDispatchReceipt
    comptime Error = IoError
    comptime OpState[R: Receiver] = GpuPipelineOp[
        Self.dtype,
        Self.MAX_OPS,
        Self.Q,
        R,
        Self.exec_origin,
        Self.bridge_origin,
    ]

    var _executor: MutPointer[
        GpuPipelineExecutor[Self.dtype, Self.MAX_OPS], Self.exec_origin
    ]
    var _bridge: MutPointer[GpuCompletionBridge[Self.Q], Self.bridge_origin]
    var _stage: FusedGpuStage[Self.dtype, Self.MAX_OPS]
    var _src: MaxHostBuffer[Self.dtype]
    var _dst: MaxHostBuffer[Self.dtype]
    var _ring_doorbell: Bool
    var _completion_flag: Optional[MaxCompletionFlag]

    def __init__(
        out self,
        executor: MutPointer[
            GpuPipelineExecutor[Self.dtype, Self.MAX_OPS], Self.exec_origin
        ],
        bridge: MutPointer[GpuCompletionBridge[Self.Q], Self.bridge_origin],
        stage: FusedGpuStage[Self.dtype, Self.MAX_OPS],
        src: MaxHostBuffer[Self.dtype],
        dst: MaxHostBuffer[Self.dtype],
        ring_doorbell: Bool = True,
        completion_flag: Optional[MaxCompletionFlag] = None,
    ):
        self._executor = executor
        self._bridge = bridge
        self._stage = stage.copy()
        self._src = src.copy()
        self._dst = dst.copy()
        self._ring_doorbell = ring_doorbell
        self._completion_flag = completion_flag.copy()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self._executor,
            self._bridge,
            self._stage,
            self._src,
            self._dst,
            self._ring_doorbell,
            self._completion_flag,
            receiver^,
        )


def await_gpu_pipeline[
    I: Io,
    dtype: DType = DType.float32,
    MAX_OPS: Int = DEFAULT_GPU_MAX_OPS,
    Q: EventQueryProvider = MaxGpuEventPoller,
](
    mut io: I,
    mut executor: GpuPipelineExecutor[dtype, MAX_OPS],
    mut bridge: GpuCompletionBridge[Q],
    stage: FusedGpuStage[dtype, MAX_OPS],
    src: MaxHostBuffer[dtype],
    dst: MaxHostBuffer[dtype],
    ring_doorbell: Bool = True,
) raises IoError -> GpuDispatchReceipt:
    """Cooperatively awaits a fused GPU pipeline stage on `io` (`FiberIo` / `ProactorIo`, Gap 13.1).
    """
    return io.async_op(
        executor.submit_sender(
            stage, src, dst, bridge, ring_doorbell=ring_doorbell
        )
    )
