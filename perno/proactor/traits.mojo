"""Monomorphized `Proactor` trait, capability profile, configuration, and completion types."""

from std.atomic import Atomic
from std.builtin.enum_like import EnumLike
from std.builtin.variadics import ParameterList, TypeList
from std.memory import ImmOpaquePointer, ImmPointer, MutPointer

from perno.core.header import IntrusiveOpHeader, WorkerHandle
from perno.core.traits import AsyncCancelSink, BufferRecycler
from perno.core.waker import DoorbellHandle


@fieldwise_init
struct RingProfile(EnumLike, Equatable, TrivialRegisterPassable, Writable):
    """Tuning profile guiding SQ/CQ sizing, polling, and batch thresholds."""

    var value: UInt8

    comptime LOW_LATENCY = Self(0)
    comptime THROUGHPUT = Self(1)
    comptime MINIMAL_MEMORY = Self(2)

    comptime _enum_case_names = ParameterList.of[
        "LOW_LATENCY".value, "THROUGHPUT".value, "MINIMAL_MEMORY".value
    ].values
    comptime _enum_case_types = TypeList.splat[3, Tuple[]].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        return Int(self.value) if self.value <= 2 else 2

    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[origin_of(self)._subtree] TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]:
        comptime assert False, "RingProfile has no payload"

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .LOW_LATENCY:
                writer.write("RingProfile.LOW_LATENCY")
            case .THROUGHPUT:
                writer.write("RingProfile.THROUGHPUT")
            case .MINIMAL_MEMORY:
                writer.write("RingProfile.MINIMAL_MEMORY")


@fieldwise_init
struct KernelCaps(Copyable, Defaultable, Movable, Writable):
    """Probed or configured backend I/O capability matrix."""

    var tier: UInt8
    var has_multishot_accept: Bool
    var has_multishot_recv: Bool
    var has_pbuf_ring: Bool
    var has_pbuf_ring_inc: Bool
    var has_send_zc: Bool
    var has_napi: Bool
    var has_sqpoll: Bool
    var has_zcrx: Bool
    var supports_registered_buffers: Bool
    var supports_registered_files: Bool

    def __init__(out self):
        self.tier = 0
        self.has_multishot_accept = False
        self.has_multishot_recv = False
        self.has_pbuf_ring = False
        self.has_pbuf_ring_inc = False
        self.has_send_zc = False
        self.has_napi = False
        self.has_sqpoll = False
        self.has_zcrx = False
        self.supports_registered_buffers = False
        self.supports_registered_files = False

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "KernelCaps(tier=",
            self.tier,
            ", multishot_accept=",
            self.has_multishot_accept,
            ", multishot_recv=",
            self.has_multishot_recv,
            ", pbuf_ring_inc=",
            self.has_pbuf_ring_inc,
            ", send_zc=",
            self.has_send_zc,
            ", napi=",
            self.has_napi,
            ", sqpoll=",
            self.has_sqpoll,
            ", zcrx=",
            self.has_zcrx,
            ")",
        )


@fieldwise_init
struct ProactorConfig(Copyable, Defaultable, Movable):
    """Configuration for `Proactor` construction across Linux/macOS/Windows/Sim.
    """

    var sq_entries: UInt32
    var cq_entries: UInt32
    var profile: RingProfile
    var allow_epoll_fallback: Bool
    var enable_sqpoll: Bool
    var enable_napi: Bool
    var send_zc_threshold: Int
    var pbuf_ring_entries: UInt32
    var pbuf_size: UInt32
    var seed: UInt64

    def __init__(out self):
        self.sq_entries = 256
        self.cq_entries = 1024
        self.profile = RingProfile.LOW_LATENCY
        self.allow_epoll_fallback = False
        self.enable_sqpoll = False
        self.enable_napi = False
        self.send_zc_threshold = 3072
        self.pbuf_ring_entries = 256
        self.pbuf_size = 4096
        self.seed = 0x9E3779B97F4A7C15


@fieldwise_init
struct CompletionEvent(TrivialRegisterPassable):
    """Normalized completion tuple harvested by a `Proactor`."""

    var op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var res: Int32
    var flags: UInt32


trait Proactor(AsyncCancelSink, BufferRecycler):
    """Zero-vtable per-shard I/O backend contract (`not Movable` in concrete impls).

    All `submit_*` methods accept `mut worker: WorkerHandle` so readiness-based
    backends can complete opportunistic non-blocking I/O inline via trampoline
    with zero extra poll syscalls.
    """

    comptime Fd: TrivialRegisterPassable

    def caps(self) -> KernelCaps:
        ...

    def should_flush_sq(self) -> Bool:
        ...

    def flush_sq(mut self) -> Int:
        ...

    def make_doorbell(
        mut self, park_state: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    ) -> DoorbellHandle:
        ...

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        listen_fd: Self.Fd,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        addr_ptr: ImmOpaquePointer[ImmUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Self.Fd,
        mut worker: WorkerHandle,
    ):
        ...
