"""Core Layer 0 traits: `Send`, `Sync`, proactor-separation leaf traits, P2300, and `IoBuffer`."""

from std.builtin.rebind import downcast, rebind_var
from std.io import IOError, IOErrorKind
from std.memory import MutPointer, Pointer, forget_deinit
from std.os import abort
from std.reflection import reflect

from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, WorkerHandle
from perno.core.markers import Send, Sync


# ===-----------------------------------------------------------------------===#
# Safe Zero-Cost `Send` Value Wrappers (Explicitly Whitelisted — Never Raw Ptrs)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct SendInt(
    Comparable, Defaultable, Equatable, Send, TrivialRegisterPassable, Writable
):
    """Zero-cost `Send` wrapper for `Int` (`size_of[SendInt]() == size_of[Int]()`).
    """

    var value: Int

    @inline(.always)
    def __init__(out self):
        self.value = 0

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @inline(.always)
    def __lt__(self, other: Self) -> Bool:
        return self.value < other.value

    @inline(.always)
    def __le__(self, other: Self) -> Bool:
        return self.value <= other.value

    @inline(.always)
    def __gt__(self, other: Self) -> Bool:
        return self.value > other.value

    @inline(.always)
    def __ge__(self, other: Self) -> Bool:
        return self.value >= other.value

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.value)


@fieldwise_init
struct SendScalar[dt: DType](
    Defaultable, Equatable, Send, TrivialRegisterPassable, Writable
):
    """Zero-cost `Send` wrapper for `Scalar[dt]` (`size_of == size_of[Scalar[dt]]()`).
    """

    var value: Scalar[Self.dt]

    @inline(.always)
    def __init__(out self):
        self.value = Scalar[Self.dt](0)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.value)


struct SendString(
    Copyable, Defaultable, Deinitable, Equatable, Movable, Send, Writable
):
    """Zero-cost `Send` wrapper for owned `String`."""

    var value: String

    @inline(.always)
    def __init__(out self):
        self.value = String()

    @inline(.always)
    def __init__(out self, var value: String):
        self.value = value^

    @inline(.always)
    def __init__(out self, value: StringSpan):
        self.value = String(value)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.value)


struct SendBytes(
    Copyable, Defaultable, Deinitable, Equatable, Movable, Send, Sized, Writable
):
    """Zero-cost `Send` wrapper for owned `List[UInt8]`."""

    var data: List[UInt8]

    @inline(.always)
    def __init__(out self):
        self.data = List[UInt8]()

    @inline(.always)
    def __init__(out self, var data: List[UInt8]):
        self.data = data^

    @inline(.always)
    def __len__(self) -> Int:
        return len(self.data)

    def __eq__(self, other: Self) -> Bool:
        if len(self.data) != len(other.data):
            return False
        for i in range(len(self.data)):
            if self.data[i] != other.data[i]:
                return False
        return True

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SendBytes(len=", len(self.data), ")")


struct SendOptional[T: Send](
    Boolable,
    Copyable where conforms_to(T, Copyable),
    Defaultable,
    Deinitable where conforms_to(T, Deinitable),
    Equatable where conforms_to(T, Equatable),
    Movable,
    Send,
    Writable where conforms_to(T, Writable),
):
    """Zero-cost `Send` wrapper for `Optional[T]` strictly constraining `T: Send`.
    """

    var value: Optional[Self.T]

    @inline(.always)
    def __init__(out self):
        self.value = None

    @inline(.always)
    def __init__(out self, var value: Self.T):
        self.value = Optional(value^)

    @inline(.always)
    def __init__(out self, var opt: Optional[Self.T]):
        self.value = opt^

    @staticmethod
    @inline(.always)
    def some(var value: Self.T) -> Self:
        return Self(value^)

    @staticmethod
    @inline(.always)
    def none() -> Self:
        return Self()

    @inline(.always)
    def __bool__(self) -> Bool:
        return Bool(self.value)

    @inline(.always)
    def is_some(self) -> Bool:
        return Bool(self.value)

    @inline(.always)
    def is_none(self) -> Bool:
        return not Bool(self.value)

    @inline(.always)
    def take(mut self) -> Optional[Self.T]:
        if self.value:
            return Optional(self.value.unsafe_take())
        return None

    @inline(.always)
    def into_optional(deinit self) -> Optional[Self.T]:
        return self.value^

    @inline(.always)
    def or_else(
        deinit self, var default: Self.T
    ) -> Self.T where conforms_to(Self.T, Deinitable):
        if self.value:
            return self.value.unsafe_take()
        return default^

    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T, Equatable):
        if case .some(ref a) = self.value:
            if case .some(ref b) = other.value:
                return a == b
            return False
        return not Bool(other.value)

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        if case .some(ref v) = self.value:
            writer.write("SendOptional(", v, ")")
        else:
            writer.write("SendOptional(None)")


struct SendList[T: Send](
    Copyable where conforms_to(T, Copyable),
    Defaultable,
    Deinitable where conforms_to(T, Deinitable),
    Equatable where conforms_to(T, Equatable),
    Movable,
    Send,
    Sized,
    Writable where conforms_to(T, Writable),
):
    """Zero-cost `Send` wrapper for owned `List[T]` strictly constraining `T: Send`.
    """

    var items: List[Self.T]

    @inline(.always)
    def __init__(out self):
        self.items = List[Self.T]()

    @inline(.always)
    def __init__(out self, *, capacity: Int):
        self.items = List[Self.T](capacity=capacity)

    @inline(.always)
    def __init__(out self, var items: List[Self.T]):
        self.items = items^

    @inline(.always)
    def __len__(self) -> Int:
        return len(self.items)

    @inline(.always)
    def is_empty(self) -> Bool:
        return len(self.items) == 0

    @inline(.always)
    def append(mut self, var item: Self.T):
        self.items.append(item^)

    @inline(.always)
    def pop(mut self) -> Self.T:
        return self.items.pop()

    @inline(.always)
    def clear(mut self) where conforms_to(Self.T, Deinitable):
        self.items.clear()

    @inline(.always)
    def __getitem__(
        ref self, idx: Int
    ) -> ref[List[Self.T]._InteriorOrigin[origin_of(self.items)]] Self.T:
        return self.items[idx]

    @inline(.always)
    def into_list(deinit self) -> List[Self.T]:
        return self.items^

    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T, Equatable):
        if len(self.items) != len(other.items):
            return False
        for i in range(len(self.items)):
            if self.items[i] != other.items[i]:
                return False
        return True

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        writer.write("SendList([")
        for i in range(len(self.items)):
            if i > 0:
                writer.write(", ")
            writer.write(self.items[i])
        writer.write("])")


union SendResult[V: Send, E: Send](
    Copyable where conforms_to(V, Copyable) and conforms_to(E, Copyable),
    Deinitable where conforms_to(V, Deinitable) and conforms_to(E, Deinitable),
    Equatable where conforms_to(V, Equatable) and conforms_to(E, Equatable),
    Movable,
    Send,
    Writable where conforms_to(V, Writable) and conforms_to(E, Writable),
):
    """Zero-cost `Send` tagged union (`ok(V)` / `err(E)`) constraining both arms to `Send`.
    """

    case ok(Self.V)
    case err(Self.E)

    @inline(.always)
    def is_ok(self) -> Bool:
        match self:
            case .ok(_):
                return True
            case .err(_):
                return False

    @inline(.always)
    def is_err(self) -> Bool:
        match self:
            case .err(_):
                return True
            case .ok(_):
                return False

    @inline(.always)
    def take_ok(deinit self) -> Self.V:
        match self:
            case .ok(ref v):
                var out = (
                    Pointer(to=v).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .err(_):
                abort(t"SendResult.take_ok() called on .err")

    @inline(.always)
    def take_err(deinit self) -> Self.E:
        match self:
            case .err(ref e):
                var out = (
                    Pointer(to=e).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .ok(_):
                abort(t"SendResult.take_err() called on .ok")

    @inline(.always)
    def unwrap_or(
        deinit self, var default: Self.V
    ) -> Self.V where conforms_to(Self.V, Deinitable) and conforms_to(
        Self.E, Deinitable
    ):
        match self:
            case .ok(ref v):
                var out = (
                    Pointer(to=v).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .err(_):
                return default^


# ===-----------------------------------------------------------------------===#
# Structural Compile-Time `SendValue[T]` (`reflect[T]` Whitelist, 11.2)
# ===-----------------------------------------------------------------------===#


def is_structurally_send[T: AnyType]() -> Bool:
    """Compile-time structural `Send` check via `std.reflection.reflect[T]`.

    Recursively approves values that either conform to `Send`, are owned
    value primitives (`Bool`, `Int`, `UInt`, `SIMD`/`Scalar`, `String`,
    `NoneType`), or are structs whose fields are ALL recursively
    `is_structurally_send` (explicitly rejecting raw `Pointer`, `Span`,
    `StringSpan`, and non-`Send` handles).

    Note on `StaticString`: in Mojo 1.3.0 `StaticString` is a type alias for
    `StringSpan[ImmStaticOrigin]`, and generic type equality `T == StaticString`
    erases origin parameters — whitelisting `StaticString` would unsoundly admit
    stack-borrowed `StringSpan[origin_of(local)]` values. `StaticString` is
    therefore intentionally excluded here; wrap immortal static strings in
    `SendStaticString` (which enforces `ImmStaticOrigin` at construction and
    conforms to `Send, Sync`) or convert to an owned `String`.
    """
    comptime if conforms_to(T, Send):
        return True
    comptime if (
        T == Bool
        or T == Int
        or T == UInt
        or T == Int8
        or T == Int16
        or T == Int32
        or T == Int64
        or T == UInt8
        or T == UInt16
        or T == UInt32
        or T == UInt64
        or T == Float16
        or T == Float32
        or T == Float64
        or T == String
        or T == NoneType
    ):
        return True
    comptime bname = reflect[T].base_name()
    comptime if bname == "SIMD" or bname == "Scalar":
        return True
    comptime if (
        bname == "Pointer"
        or bname == "UnsafePointer"
        or bname == "Span"
        or bname == "StringSpan"
        or bname == "StringSlice"
        or bname == "Origin"
    ):
        return False
    comptime if reflect[T].is_struct():
        comptime fields = reflect[T].field_types()
        comptime for i in range(fields.length):
            comptime if not is_structurally_send[fields[i]]():
                return False
        return True
    return False


struct SendStaticString(
    Defaultable,
    Equatable,
    Send,
    Sync,
    TrivialRegisterPassable,
    Writable,
):
    """Zero-cost `Send + Sync` wrapper for an immortal `StaticString` (`StringSpan[ImmStaticOrigin]`).

    Enforces `ImmStaticOrigin` at construction so stack-borrowed `StringSpan`
    values are rejected at compile time while immortal static strings can be
    embedded inside `SendValue[T]` structs.
    """

    var value: StaticString

    @inline(.always)
    def __init__(out self):
        self.value = StaticString("")

    @inline(.always)
    def __init__(out self, value: StaticString):
        self.value = value

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.value)


struct SendValue[T: Movable & Deinitable](
    Copyable where conforms_to(T, Copyable),
    Defaultable where conforms_to(T, Defaultable),
    Deinitable,
    Equatable where conforms_to(T, Equatable),
    Movable,
    Send,
    Writable where conforms_to(T, Writable),
) where (
    is_structurally_send[T]()
) else (
    "SendValue[T] rejected non-Send type (contains raw Pointer/Span or"
    " non-Send field); only owned Send-safe structs and primitives are allowed"
):
    """Zero-cost structurally verified `Send` wrapper backed by `reflect[T]`.

    Unlike an unsafe raw-bytes wrapper, `SendValue[T]` walks every field of
    struct `T` at compile time via `std.reflection.reflect[T]` and rejects any
    type containing raw `Pointer`, `Span`, `StringSpan`, or non-`Send` fields.
    """

    var value: Self.T

    @inline(.always)
    def __init__(out self) where conforms_to(Self.T, Defaultable):
        self.value = rebind_var[Self.T](downcast[Self.T, Defaultable]())

    @inline(.always)
    def __init__(out self, var value: Self.T):
        self.value = value^

    @inline(.always)
    def into_inner(deinit self) -> Self.T:
        return self.value^

    @inline(.always)
    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T, Equatable):
        return (
            Pointer(to=self.value).unsafe_bitcast[
                downcast[Self.T, Equatable]
            ]()[]
            == Pointer(to=other.value).unsafe_bitcast[
                downcast[Self.T, Equatable]
            ]()[]
        )

    def write_to(
        self, mut writer: Some[Writer]
    ) where conforms_to(Self.T, Writable):
        writer.write(
            Pointer(to=self.value).unsafe_bitcast[
                downcast[Self.T, Writable]
            ]()[]
        )


# ===-----------------------------------------------------------------------===#
# Cold-Path `std.io.IOError` / `IOErrorKind` Interop (11.3, IoError stays 4B)
# ===-----------------------------------------------------------------------===#


@inline(.never)
def io_error_kind(err: IoError) -> IOErrorKind:
    """Maps a 4-byte Perno `IoError` to Mojo 1.3's portable `std.io.IOErrorKind`.
    """
    match err.code:
        case == IoError.NOENT.code:
            return .not_found
        case == IoError.PERM.code | == IoError.ACCES.code:
            return .permission_denied
        case == IoError.EXIST.code:
            return .already_exists
        case == IoError.INVAL.code:
            return .invalid_input
        case == IoError.CONNREFUSED.code:
            return .connection_refused
        case == IoError.CONNRESET.code:
            return .connection_reset
        case == IoError.CONNABORTED.code:
            return .connection_aborted
        case == IoError.NOTCONN.code:
            return .not_connected
        case == IoError.ADDRINUSE.code:
            return .address_in_use
        case == IoError.ADDRNOTAVAIL.code:
            return .address_not_available
        case == IoError.PIPE.code:
            return .broken_pipe
        case == IoError.AGAIN.code:
            return .would_block
        case == IoError.TIMED_OUT.code:
            return .timed_out
        case == IoError.INTR.code:
            return .interrupted
        case _:
            return .uncategorized


@inline(.never)
def to_std_io_error(
    err: IoError,
    operation: StaticString = "io",
    message: StaticString = "",
) -> IOError:
    """Cold-path conversion from Perno's 4-byte `IoError` to `std.io.IOError`.
    """
    var msg: StaticString = (
        message if message.byte_length() > 0 else "perno io error"
    )
    return IOError(io_error_kind(err), msg, operation=operation)


trait LinearCancelable(Movable):
    """Optional capability for linear (`not Deinitable`) values that can release themselves on cancellation.
    """

    def release_on_cancel(deinit self):
        ...


trait BufferRecycler:
    """Leaf trait allowing `BufLease` to recycle or ref-clone buffers without importing `proactor`.
    """

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        ...

    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        """Increments refcount (`active_leases[bid]++`) for zero-copy `BufLease.try_clone`.

        Backends supporting lease cloning override this to return `True` when
        the buffer is currently active and its refcount was incremented.
        """
        return False


trait AsyncCancelSink:
    """Leaf trait allowing `InFlightOp` / `OwnedInFlightOp` to cancel and pump.
    """

    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        ...

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        ...

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        ...


trait ProactorDrainer(AsyncCancelSink, BufferRecycler):
    """Combined leaf trait for proactor buffer recycling and async cancel/drain.
    """

    pass


trait Receiver(Deinitable, Movable):
    """P2300 completion receiver supporting linear `Movable` values (e.g., `BufLease`).
    """

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        ...

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        ...

    def set_stopped(deinit self, mut worker: WorkerHandle):
        ...


trait OperationState(Deinitable):
    """Pinned (`not Movable` in concrete impls) P2300 operation state."""

    def start(mut self, mut worker: WorkerHandle):
        ...


trait Sender(Movable):
    """Zero-vtable P2300 sender producing `Value` or `Error` into a connected `Receiver`.

    Senders holding linear (`not Deinitable`) values (such as `Just[BufLease]`)
    are themselves linear (`not Deinitable`) so dropping them without `.connect()`
    is rejected at compile time.
    """

    comptime Value: Movable
    comptime Error: Movable & Deinitable
    comptime OpState[R: Receiver]: OperationState

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        ...


trait IoBuffer(Movable):
    """Memory-domain descriptor bridging host, registered, slab, and GPU pinned buffers.
    """

    def io_ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        ...

    def io_len(self) -> Int:
        ...

    def io_domain_kind(self) -> IoBufferDomain:
        ...

    def io_reg_index(self) -> Int32:
        ...


enum IoBufferDomain(Equatable, TrivialRegisterPassable, Writable):
    """Domain kind constants returned by `IoBuffer.io_domain_kind()`."""

    case HOST
    case REGISTERED
    case SLAB
    case GPU_PINNED

    @inline(.always)
    def raw_value(self) -> UInt8:
        return UInt8(self._get_enum_discriminant())

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .HOST:
                writer.write("IoBufferDomain.HOST")
            case .REGISTERED:
                writer.write("IoBufferDomain.REGISTERED")
            case .SLAB:
                writer.write("IoBufferDomain.SLAB")
            case .GPU_PINNED:
                writer.write("IoBufferDomain.GPU_PINNED")


struct RawIoBuffer(IoBuffer):
    """Lightweight host `IoBuffer` view over a caller-managed byte range."""

    var ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var len: Int
    var domain_kind: IoBufferDomain
    var reg_index: Int32

    def __init__(
        out self,
        ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        domain_kind: IoBufferDomain = IoBufferDomain.HOST,
        reg_index: Int32 = -1,
    ):
        self.ptr = ptr
        self.len = len
        self.domain_kind = domain_kind
        self.reg_index = reg_index

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self.ptr

    @inline(.always)
    def io_len(self) -> Int:
        return self.len

    @inline(.always)
    def io_domain_kind(self) -> IoBufferDomain:
        return self.domain_kind

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self.reg_index
