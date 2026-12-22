"""Linux 5.15–6.15+ `IoUringProactor` with 4-tier probe ladder, `PBUF_RING_INC`, and `SEND_ZC`."""

from std.atomic import Atomic, Ordering, fence
from std.collections import Array
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import getenv
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of

from perno.core.error import IoError
from perno.core.header import (
    CANCEL_TAG_BIT,
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.trampoline import run_or_defer
from perno.core.waker import (
    DoorbellHandle,
    PARK_PARKED,
    PARK_RUNNING,
    ShardWaker,
)
from perno.proactor.readiness import (
    FILE_POOL_DEFAULT_THREADS,
    BlockingFilePool,
)
from perno.proactor.traits import (
    BlockingWorkFn,
    KernelCaps,
    Proactor,
    ProactorConfig,
    ProactorStatBuf,
    RingProfile,
)
from perno.sync.mpsc import VyukovMpscQueue
from perno.sys.linux_epoll import EFD_CLOEXEC, EFD_NONBLOCK, eventfd
from perno.sys.linux_uring import (
    AT_FDCWD_LINUX,
    AT_REMOVEDIR_LINUX,
    AT_STATX_SYNC_AS_STAT,
    AT_SYMLINK_NOFOLLOW_LINUX,
    IO_URING_OP_SUPPORTED,
    IORING_ACCEPT_MULTISHOT,
    IORING_ASYNC_CANCEL_ANY,
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_BUF_MORE,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
    IORING_CQE_F_SOCK_NONEMPTY,
    IORING_ENTER_EXT_ARG,
    IORING_ENTER_GETEVENTS,
    IORING_ENTER_REGISTERED_RING,
    IORING_ENTER_SQ_WAIT,
    STATX_BASIC_STATS,
    IORING_ENTER_SQ_WAKEUP,
    IORING_FEAT_EXT_ARG,
    IORING_FEAT_NODROP,
    IORING_FEAT_RECVSEND_BUNDLE,
    IORING_FEAT_REG_REG_RING,
    IORING_FEAT_SINGLE_MMAP,
    IORING_FSYNC_DATASYNC,
    IORING_NAPI_REGISTER_OP_ADD,
    IORING_NAPI_REGISTER_OP_REMOVE,
    IORING_OFF_CQ_RING,
    IORING_OFF_PBUF_RING,
    IORING_OFF_SQ_RING,
    IORING_OFF_SQES,
    IORING_OP_ACCEPT,
    IORING_OP_ASYNC_CANCEL,
    IORING_OP_CLOSE,
    IORING_OP_CONNECT,
    IORING_OP_FSYNC,
    IORING_OP_FTRUNCATE,
    IORING_OP_MKDIRAT,
    IORING_OP_MSG_RING,
    IORING_OP_OPENAT,
    IORING_OP_POLL_ADD,
    IORING_OP_PROVIDE_BUFFERS,
    IORING_OP_READ,
    IORING_OP_READV,
    IORING_OP_RECV,
    IORING_OP_RECVMSG,
    IORING_OP_RENAMEAT,
    IORING_OP_SEND,
    IORING_OP_SEND_ZC,
    IORING_OP_SENDMSG,
    IORING_OP_SENDMSG_ZC,
    IORING_OP_STATX,
    IORING_OP_UNLINKAT,
    IORING_OP_WRITE,
    IORING_OP_WRITEV,
    IORING_POLLIN,
    IORING_RECV_MULTISHOT,
    IORING_RECVSEND_BUNDLE,
    IORING_REGISTER_NAPI,
    IORING_REGISTER_PBUF_RING,
    IORING_REGISTER_PROBE,
    IORING_REGISTER_RING_FDS,
    IORING_REGISTER_ZCRX_IFQ,
    IORING_SEND_ZC_REPORT_USAGE,
    IORING_SETUP_CLAMP,
    IORING_SETUP_COOP_TASKRUN,
    IORING_SETUP_CQE32,
    IORING_SETUP_CQSIZE,
    IORING_SETUP_DEFER_TASKRUN,
    IORING_SETUP_NO_SQARRAY,
    IORING_SETUP_SINGLE_ISSUER,
    IORING_SETUP_SQ_AFF,
    IORING_SETUP_SQE128,
    IORING_SETUP_SQPOLL,
    IORING_SETUP_SUBMIT_ALL,
    IORING_SETUP_TASKRUN_FLAG,
    IORING_SOCK_CLOEXEC,
    IORING_SOCK_NONBLOCK,
    IORING_SQ_CQ_OVERFLOW,
    IORING_SQ_NEED_WAKEUP,
    IORING_SQ_TASKRUN,
    IORING_UNREGISTER_FILES,
    IORING_UNREGISTER_NAPI,
    IORING_UNREGISTER_PBUF_RING,
    IORING_UNREGISTER_RING_FDS,
    IOSQE_BUFFER_SELECT,
    IOSQE_FIXED_FILE,
    IOU_PBUF_RING_INC,
    IOU_PBUF_RING_MMAP,
    io_uring_buf,
    io_uring_buf_reg,
    io_uring_buf_ring,
    io_uring_cqe,
    io_uring_cqe32,
    io_uring_getevents_arg,
    io_uring_napi,
    io_uring_params,
    io_uring_probe_64,
    io_uring_sqe,
    io_uring_sqe128,
    io_uring_zcrx_ifq_reg,
    io_uring_zcrx_offsets,
    io_uring_enter,
    io_uring_register,
    io_uring_setup,
)
from perno.sys.posix import (
    AT_EMPTY_PATH_LINUX,
    MAP_ANONYMOUS,
    MAP_PRIVATE,
    MAP_SHARED,
    PROT_READ,
    PROT_WRITE,
    errno_val,
    mmap,
    munmap,
    pidfd_open,
    timespec_t,
)
from perno.sys.socket import MSG_NOSIGNAL, close, iovec, msghdr
from perno.sys.thread import set_current_thread_affinity


# ===-----------------------------------------------------------------------===#
# Extended io_uring UAPI constants & structs (files2 / msg_ring / uname)
# ===-----------------------------------------------------------------------===#

comptime IORING_REGISTER_FILES2: UInt32 = 13
comptime IORING_REGISTER_FILES_UPDATE2: UInt32 = 14
comptime IORING_RSRC_REGISTER_SPARSE: UInt32 = 1
comptime IORING_FILE_INDEX_ALLOC: UInt32 = ~UInt32(0)

comptime IORING_MSG_DATA: UInt32 = 0
comptime IORING_MSG_SEND_FD: UInt32 = 1

comptime URING_DOORBELL_USER_DATA: UInt64 = ~UInt64(1)  # even (bit 0 == 0)
comptime URING_CANCEL_ANY_USER_DATA: UInt64 = ~UInt64(3)  # even (bit 0 == 0)
comptime URING_MAX_FIXED_FILES: Int = 4096
comptime URING_MAX_PBUF_ENTRIES: Int = 32768
comptime URING_MIN_KERNEL_MAJOR: UInt16 = 5
comptime URING_MIN_KERNEL_MINOR: UInt16 = 15
comptime _URING_MAX_RW_LEN: Int = 0x7FFF_F000  # Linux MAX_RW_COUNT (2 GiB - 4 KiB)
comptime _URING_HARVEST_BATCH_CAP: Int = 64
comptime _SIGPIPE_LINUX_URING: c_int = 13


@inline(.always)
def _clamp_uring_io_len(length: Int) -> Int:
    """Clamps a non-negative `Int` I/O length to Linux `MAX_RW_COUNT` (prevents `UInt32` truncation).
    """
    if length > _URING_MAX_RW_LEN:
        return _URING_MAX_RW_LEN
    return length


@inline(.always)
def uring_fsync_op_flags(full_sync: Bool) -> UInt32:
    """Returns Linux `IORING_OP_FSYNC` `op_flags`: `0` for full `fsync`, `IORING_FSYNC_DATASYNC` (`1`) for `fdatasync`.
    """
    return UInt32(0) if full_sync else IORING_FSYNC_DATASYNC


@inline(.always)
def uring_prep_openat(
    mut sqe: io_uring_sqe,
    path_addr: UInt64,
    flags: Int32,
    mode: Int32,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_OPENAT(AT_FDCWD, path, flags, mode)`.
    """
    sqe.opcode = IORING_OP_OPENAT
    sqe.fd = AT_FDCWD_LINUX
    sqe.addr = path_addr
    sqe.len = UInt32(mode)
    sqe.op_flags = UInt32(flags)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_openat_dirfd(
    mut sqe: io_uring_sqe,
    dirfd: Int32,
    path_addr: UInt64,
    flags: Int32,
    mode: Int32,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_OPENAT(dirfd, path, flags, mode)`.
    """
    sqe.opcode = IORING_OP_OPENAT
    sqe.fd = dirfd
    sqe.addr = path_addr
    sqe.len = UInt32(mode)
    sqe.op_flags = UInt32(flags)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_fstatx(
    mut sqe: io_uring_sqe,
    fd: Int32,
    empty_path_addr: UInt64,
    statx_addr: UInt64,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_STATX(fd, "", AT_EMPTY_PATH)`.
    """
    sqe.opcode = IORING_OP_STATX
    sqe.fd = fd
    sqe.addr = empty_path_addr
    sqe.len = STATX_BASIC_STATS
    sqe.off = statx_addr
    sqe.op_flags = UInt32(AT_EMPTY_PATH_LINUX)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_statx(
    mut sqe: io_uring_sqe,
    path_addr: UInt64,
    statx_addr: UInt64,
    follow_symlinks: Bool,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_STATX`."""
    sqe.opcode = IORING_OP_STATX
    sqe.fd = AT_FDCWD_LINUX
    sqe.addr = path_addr
    sqe.len = STATX_BASIC_STATS
    sqe.off = statx_addr
    sqe.op_flags = UInt32(AT_STATX_SYNC_AS_STAT) if follow_symlinks else UInt32(
        AT_SYMLINK_NOFOLLOW_LINUX
    )
    sqe.user_data = user_data


@inline(.always)
def uring_prep_mkdirat(
    mut sqe: io_uring_sqe,
    path_addr: UInt64,
    mode: Int32,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_MKDIRAT(AT_FDCWD, path, mode)`.
    """
    sqe.opcode = IORING_OP_MKDIRAT
    sqe.fd = AT_FDCWD_LINUX
    sqe.addr = path_addr
    sqe.len = UInt32(mode)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_unlinkat_dirfd(
    mut sqe: io_uring_sqe,
    dirfd: Int32,
    path_addr: UInt64,
    is_dir: Bool,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_UNLINKAT(dirfd, path, flags)`.
    """
    sqe.opcode = IORING_OP_UNLINKAT
    sqe.fd = dirfd
    sqe.addr = path_addr
    sqe.op_flags = UInt32(AT_REMOVEDIR_LINUX) if is_dir else UInt32(0)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_unlinkat(
    mut sqe: io_uring_sqe,
    path_addr: UInt64,
    is_dir: Bool,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_UNLINKAT`."""
    uring_prep_unlinkat_dirfd(sqe, AT_FDCWD_LINUX, path_addr, is_dir, user_data)


@inline(.always)
def uring_prep_renameat(
    mut sqe: io_uring_sqe,
    src_addr: UInt64,
    dst_addr: UInt64,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_RENAMEAT(AT_FDCWD, src, AT_FDCWD, dst)`.
    """
    sqe.opcode = IORING_OP_RENAMEAT
    sqe.fd = AT_FDCWD_LINUX
    sqe.off = dst_addr
    sqe.addr = src_addr
    sqe.len = ~UInt32(99)  # AT_FDCWD (-100) as UInt32
    sqe.op_flags = UInt32(0)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_ftruncate(
    mut sqe: io_uring_sqe,
    fd: Int32,
    size: Int64,
    user_data: UInt64,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_FTRUNCATE(fd, size)`."""
    sqe.opcode = IORING_OP_FTRUNCATE
    sqe.fd = fd
    sqe.off = UInt64(size)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_recv_buffered(
    mut sqe: io_uring_sqe,
    fd: Int32,
    bgid: UInt16,
    buf_len: UInt32,
    fixed_slot: Int32 = -1,
    use_recvsend_bundle: Bool = False,
    user_data: UInt64 = 0,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_RECV` with `IOSQE_BUFFER_SELECT`.

    Sets `IORING_RECVSEND_BUNDLE` in `sqe.ioprio` when `use_recvsend_bundle` is `True`.
    """
    sqe.opcode = IORING_OP_RECV
    if fixed_slot >= 0:
        sqe.fd = fixed_slot
        sqe.flags |= IOSQE_FIXED_FILE
    else:
        sqe.fd = fd
    sqe.flags |= IOSQE_BUFFER_SELECT
    if use_recvsend_bundle:
        sqe.ioprio |= IORING_RECVSEND_BUNDLE
    sqe.buf_index = bgid
    sqe.addr = UInt64(0)
    sqe.len = buf_len
    sqe.user_data = user_data


@fieldwise_init
struct DirectFixedFd(
    Copyable, Equatable, Movable, TrivialRegisterPassable, Writable
):
    """Type-safe wrapper for a ring-local `io_uring` direct fixed-file slot index.

    Distinct from OS file descriptors (`Int32`): direct accepts using
    `IORING_FILE_INDEX_ALLOC` yield ring-local fixed indices (`0..N-1`) that
    must only be used with `IOSQE_FIXED_FILE` operations on the same ring and
    never passed to OS syscalls or `TcpStream` OS-FD wrappers.
    """

    var slot: Int32

    @inline(.always)
    def is_valid(self) -> Bool:
        return self.slot >= 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DirectFixedFd(slot=", self.slot, ")")


@inline(.always)
def uring_prep_accept_multishot(
    mut sqe: io_uring_sqe,
    listen_fd: Int32,
    fixed_slot: Int32 = -1,
    use_multishot: Bool = True,
    direct_fixed: Bool = False,
    user_data: UInt64 = 0,
):
    """Populates a Linux `io_uring_sqe` for persistent multishot `IORING_OP_ACCEPT`.

    When `direct_fixed == False`, leaves `sqe.splice_fd_in = 0` so completions
    return normal non-blocking OS FDs. When `direct_fixed == True`, arms
    `IORING_FILE_INDEX_ALLOC` so completions yield `DirectFixedFd` ring indices.
    """
    sqe.opcode = IORING_OP_ACCEPT
    if fixed_slot >= 0:
        sqe.fd = fixed_slot
        sqe.flags |= IOSQE_FIXED_FILE
    else:
        sqe.fd = listen_fd
    sqe.op_flags = IORING_SOCK_NONBLOCK | IORING_SOCK_CLOEXEC
    if use_multishot:
        sqe.ioprio = UInt16(IORING_ACCEPT_MULTISHOT)
    if direct_fixed:
        sqe.splice_fd_in = Int32(IORING_FILE_INDEX_ALLOC)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_writev(
    mut sqe: io_uring_sqe,
    fd: Int32,
    iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
    iovcnt: Int,
    fixed_slot: Int32 = -1,
    user_data: UInt64 = 0,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_WRITEV` at current offset (`off = -1`).

    Uses `off = ~UInt64(0)` (`-1`) so seekable regular files and `O_APPEND`
    descriptors advance/respect the current file position (matching POSIX
    `writev` and `KqueueProactor`/`EpollProactor`).
    """
    sqe.opcode = IORING_OP_WRITEV
    if fixed_slot >= 0:
        sqe.fd = fixed_slot
        sqe.flags |= IOSQE_FIXED_FILE
    else:
        sqe.fd = fd
    sqe.addr = UInt64(Int(iov))
    sqe.len = UInt32(iovcnt)
    sqe.off = ~UInt64(0)
    sqe.user_data = user_data


@inline(.always)
def uring_prep_readv(
    mut sqe: io_uring_sqe,
    fd: Int32,
    iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
    iovcnt: Int,
    fixed_slot: Int32 = -1,
    user_data: UInt64 = 0,
):
    """Populates a Linux `io_uring_sqe` for `IORING_OP_READV` at current offset (`off = -1`).

    Uses `off = ~UInt64(0)` (`-1`) so seekable regular files read from the
    current file position (matching POSIX `readv` and `KqueueProactor`/`EpollProactor`).
    """
    sqe.opcode = IORING_OP_READV
    if fixed_slot >= 0:
        sqe.fd = fixed_slot
        sqe.flags |= IOSQE_FIXED_FILE
    else:
        sqe.fd = fd
    sqe.addr = UInt64(Int(iov))
    sqe.len = UInt32(iovcnt)
    sqe.off = ~UInt64(0)
    sqe.user_data = user_data


@inline(.always)
def uring_zero_sqe_slot(
    sqe_addr: Int, sqe_stride: UInt
) -> MutPointer[io_uring_sqe, MutUnsafeUntrackedOrigin]:
    """Zeroes a full SQE ring slot (64B standard or 128B `IORING_SETUP_SQE128`).

    Clears bytes `[0 .. size_of[io_uring_sqe]())` via `io_uring_sqe()` and
    explicitly zeroes bytes `[size_of[io_uring_sqe]() .. sqe_stride)` whenever
    `sqe_stride > UInt(size_of[io_uring_sqe]())` so reused 128B SQE slots never
    retain stale ring contents in the extended command area (`bytes 64..127`).
    """
    var sqe_ptr = MutPointer[io_uring_sqe, MutUnsafeUntrackedOrigin](
        unsafe_from_address=sqe_addr
    )
    sqe_ptr[] = io_uring_sqe()
    comptime base_sz = UInt(size_of[io_uring_sqe]())
    if sqe_stride > base_sz:
        var off = base_sz
        while off + UInt(8) <= sqe_stride:
            MutPointer[UInt64, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(UInt(sqe_addr) + off)
            )[] = UInt64(0)
            off += UInt(8)
        while off < sqe_stride:
            MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(UInt(sqe_addr) + off)
            )[] = UInt8(0)
            off += UInt(1)
    return sqe_ptr


def _ignore_sigpipe_uring_once():
    comptime if CompilationTarget.is_linux():
        _ = external_call["signal", UInt](_SIGPIPE_LINUX_URING, UInt(1))


@inline(.always)
def _uring_pin_ptr[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / LLVM DSE across syscalls.
    """
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p.unsafe_bitcast[NoneType]())


@fieldwise_init
struct io_uring_rsrc_register(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_rsrc_register` (32 bytes, align 8)."""

    var nr: UInt32
    var flags: UInt32
    var resv2: UInt64
    var data: UInt64
    var tags: UInt64

    def __init__(out self):
        self.nr = 0
        self.flags = 0
        self.resv2 = 0
        self.data = 0
        self.tags = 0


@fieldwise_init
struct io_uring_rsrc_update(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_rsrc_update` (16 bytes, align 8)."""

    var offset: UInt32
    var resv: UInt32
    var data: UInt64

    def __init__(out self):
        self.offset = 0
        self.resv = 0
        self.data = 0


@fieldwise_init
struct io_uring_rsrc_update2(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_rsrc_update2` (32 bytes, align 8)."""

    var offset: UInt32
    var resv: UInt32
    var data: UInt64
    var tags: UInt64
    var nr: UInt32
    var resv2: UInt32

    def __init__(out self):
        self.offset = 0
        self.resv = 0
        self.data = 0
        self.tags = 0
        self.nr = 0
        self.resv2 = 0


@fieldwise_init
struct utsname_linux(Copyable, Defaultable, Movable):
    """Linux `struct utsname` (390 bytes, 6 x 65-byte fields)."""

    var sysname: Array[UInt8, 65]
    var nodename: Array[UInt8, 65]
    var release: Array[UInt8, 65]
    var version: Array[UInt8, 65]
    var machine: Array[UInt8, 65]
    var domainname: Array[UInt8, 65]

    def __init__(out self):
        self.sysname = Array[UInt8, 65](fill=0)
        self.nodename = Array[UInt8, 65](fill=0)
        self.release = Array[UInt8, 65](fill=0)
        self.version = Array[UInt8, 65](fill=0)
        self.machine = Array[UInt8, 65](fill=0)
        self.domainname = Array[UInt8, 65](fill=0)

    def release_string(self) -> String:
        var s = String("")
        for i in range(65):
            var ch = self.release[i]
            if ch == 0:
                break
            s += chr(Int(ch))
        return s


# ===-----------------------------------------------------------------------===#
# Kernel Version, 4-Tier Ladder, Profiles & LD-3 Loud-Fail Gate
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct LinuxKernelVersion(Equatable, TrivialRegisterPassable, Writable):
    """Parsed Linux `(major, minor, patch)` kernel version."""

    var major: UInt16
    var minor: UInt16
    var patch: UInt16

    def __init__(out self):
        self.major = 0
        self.minor = 0
        self.patch = 0

    @inline(.always)
    def is_at_least(
        self, major: UInt16, minor: UInt16, patch: UInt16 = 0
    ) -> Bool:
        if self.major != major:
            return self.major > major
        if self.minor != minor:
            return self.minor > minor
        return self.patch >= patch

    @staticmethod
    def parse(release: String) -> Self:
        """Parses a Linux `uname -r` string (e.g. `6.12.4-arch1`) without raising.
        """
        var parts = Array[UInt16, 3](fill=0)
        var part_idx = 0
        var cur: UInt32 = 0
        var saw_digit = False

        for cp in release.codepoints():
            var v = Int(cp)
            if v >= 48 and v <= 57:
                cur = cur * 10 + UInt32(v - 48)
                if cur > 65535:
                    cur = 65535
                saw_digit = True
            elif v == 46:  # '.'
                if not saw_digit:
                    break
                parts[part_idx] = UInt16(cur)
                part_idx += 1
                if part_idx >= 3:
                    break
                cur = 0
                saw_digit = False
            else:
                break

        if part_idx < 3 and saw_digit:
            parts[part_idx] = UInt16(cur)

        return Self(parts[0], parts[1], parts[2])

    @staticmethod
    def parse_release_bytes(release: Array[UInt8, 65]) -> Self:
        """Zero-allocation parser for Linux `utsname.release` byte arrays."""
        var parts = Array[UInt16, 3](fill=0)
        var part_idx = 0
        var cur: UInt32 = 0
        var saw_digit = False

        for i in range(65):
            var b = Int(release[i])
            if b == 0:
                break
            if b >= 48 and b <= 57:
                cur = cur * 10 + UInt32(b - 48)
                if cur > 65535:
                    cur = 65535
                saw_digit = True
            elif b == 46:  # '.'
                if not saw_digit:
                    break
                parts[part_idx] = UInt16(cur)
                part_idx += 1
                if part_idx >= 3:
                    break
                cur = 0
                saw_digit = False
            else:
                break

        if part_idx < 3 and saw_digit:
            parts[part_idx] = UInt16(cur)

        return Self(parts[0], parts[1], parts[2])

    @staticmethod
    def detect() -> Self:
        """Detects running Linux kernel version via `uname(2)` with zero heap allocations.
        """
        comptime if CompilationTarget.is_linux():
            var u = utsname_linux()
            var u_ptr = Pointer(to=u).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(u_ptr)
            var rc = external_call["uname", c_int](u_ptr)
            _uring_pin_ptr(u_ptr)
            if rc == 0:
                return Self.parse_release_bytes(u.release)
        return Self(0, 0, 0)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.major, ".", self.minor, ".", self.patch)


enum UringTier(Equatable, TrivialRegisterPassable, Writable):
    """4-tier `io_uring` capability ladder (5.15 floor -> 6.12+ optimal)."""

    case TIER0_6_12
    case TIER1_6_6
    case TIER2_6_1
    case TIER3_5_15
    case UNSUPPORTED

    @inline(.always)
    def to_u8(self) -> UInt8:
        match self:
            case .TIER0_6_12:
                return UInt8(0)
            case .TIER1_6_6:
                return UInt8(1)
            case .TIER2_6_1:
                return UInt8(2)
            case .TIER3_5_15:
                return UInt8(3)
            case .UNSUPPORTED:
                return UInt8(255)

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .TIER0_6_12:
                writer.write("Tier0_6_12")
            case .TIER1_6_6:
                writer.write("Tier1_6_6")
            case .TIER2_6_1:
                writer.write("Tier2_6_1")
            case .TIER3_5_15:
                writer.write("Tier3_5_15")
            case .UNSUPPORTED:
                writer.write("Unsupported")


enum UringRingProfile(Equatable, TrivialRegisterPassable, Writable):
    """Opt-in `io_uring` ring setup modes (`SqPoll`, `Extended`, `Default`)."""

    case DEFAULT
    case SQ_POLL
    case EXTENDED
    case SQ_POLL_EXTENDED

    # Aliases matching SPEC / milestone naming
    comptime SqPoll = Self.SQ_POLL
    comptime Extended = Self.EXTENDED

    @inline(.always)
    def is_sqpoll(self) -> Bool:
        return self == Self.SQ_POLL or self == Self.SQ_POLL_EXTENDED

    @inline(.always)
    def is_extended(self) -> Bool:
        return self == Self.EXTENDED or self == Self.SQ_POLL_EXTENDED

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .DEFAULT:
                writer.write("UringRingProfile.DEFAULT")
            case .SQ_POLL:
                writer.write("UringRingProfile.SqPoll")
            case .EXTENDED:
                writer.write("UringRingProfile.Extended")
            case .SQ_POLL_EXTENDED:
                writer.write("UringRingProfile.SQ_POLL_EXTENDED")


@fieldwise_init
struct UringProbePlan(Copyable, Defaultable, Movable, Writable):
    """Resolved `io_uring` setup flags, tier, and probed kernel capabilities."""

    var kernel_version: LinuxKernelVersion
    var tier: UringTier
    var setup_flags: UInt32
    var use_sqe128: Bool
    var use_cqe32: Bool
    var use_sqpoll: Bool
    var use_registered_ring_fd: Bool
    var use_pbuf_ring: Bool
    var use_pbuf_ring_inc: Bool
    var use_recvsend_bundle: Bool
    var use_napi: Bool
    var use_zcrx: Bool
    var use_send_zc: Bool
    var use_multishot_accept: Bool
    var use_multishot_recv: Bool
    var use_fixed_files_sparse: Bool
    var use_msg_ring: Bool
    var use_ftruncate: Bool
    var caps: KernelCaps

    def __init__(out self):
        self.kernel_version = LinuxKernelVersion()
        self.tier = UringTier.UNSUPPORTED
        self.setup_flags = 0
        self.use_sqe128 = False
        self.use_cqe32 = False
        self.use_sqpoll = False
        self.use_registered_ring_fd = False
        self.use_pbuf_ring = False
        self.use_pbuf_ring_inc = False
        self.use_recvsend_bundle = False
        self.use_napi = False
        self.use_zcrx = False
        self.use_send_zc = False
        self.use_multishot_accept = False
        self.use_multishot_recv = False
        self.use_fixed_files_sparse = False
        self.use_msg_ring = False
        self.use_ftruncate = False
        self.caps = KernelCaps()

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "UringProbePlan(ver=",
            self.kernel_version,
            ", tier=",
            self.tier,
            ", setup_flags=",
            self.setup_flags,
            ", sqpoll=",
            self.use_sqpoll,
            ", sqe128=",
            self.use_sqe128,
            ", pbuf_inc=",
            self.use_pbuf_ring_inc,
            ", bundle=",
            self.use_recvsend_bundle,
            ", send_zc=",
            self.use_send_zc,
            ", napi=",
            self.use_napi,
            ", zcrx=",
            self.use_zcrx,
            ")",
        )


@inline(.always)
def should_allow_epoll_fallback(config: ProactorConfig) -> Bool:
    """LD-3 gate: `True` only if `config.allow_epoll_fallback` or `PERNO_ALLOW_EPOLL_FALLBACK=1`.
    """
    if config.allow_epoll_fallback:
        return True
    var env_val = getenv("PERNO_ALLOW_EPOLL_FALLBACK", "")
    return env_val == "1"


def format_uring_fallback_diagnostic(err: IoError) -> String:
    """Actionable diagnostic message for LD-3 loud failure on `io_uring_setup` failure.
    """
    return String(
        t"io_uring_setup failed with {err} (e.g. seccomp/container EPERM or"
        t" disabled ENOSYS). "
    ) + String(
        "Silent fallback to epoll is disabled by Perno policy (Locked Decision"
        " 3). Set ProactorConfig.allow_epoll_fallback=True or export"
        " PERNO_ALLOW_EPOLL_FALLBACK=1 to explicitly opt into EpollProactor."
    )


def handle_uring_init_failure(
    err: IoError, config: ProactorConfig
) raises IoError -> Bool:
    """Enforces Locked Decision 3 on `io_uring_setup` failure.

    Returns `True` if explicit opt-in allows falling back to `EpollProactor`;
    raises `IoError.NOT_SUPPORTED` for `< 5.15` kernels, `IoError.EPOLL_FALLBACK_REQUIRED`
    on `-EPERM`/`-ENOSYS` when fallback is not explicitly opted in, or `err` otherwise.
    """
    if err == IoError.NOT_SUPPORTED or err == IoError.KERNEL_TOO_OLD:
        raise IoError.NOT_SUPPORTED
    if (
        err == IoError.PERM
        or err == IoError.NOSYS
        or err == IoError.OPNOTSUPP
        or err == IoError.EPOLL_FALLBACK_REQUIRED
    ):
        if should_allow_epoll_fallback(config):
            return True
        raise IoError.EPOLL_FALLBACK_REQUIRED
    raise err


@inline(.always)
def probe_supports_op(probe: io_uring_probe_64, opcode: UInt8) -> Bool:
    """Checks whether `opcode` is reported supported in `io_uring_probe_64`."""
    var limit = Int(probe.header.ops_len)
    if limit > 64:
        limit = 64
    for i in range(limit):
        if probe.ops[i].op == opcode:
            return (probe.ops[i].flags & IO_URING_OP_SUPPORTED) != 0
    return False


def build_uring_probe_plan(
    version: LinuxKernelVersion,
    config: ProactorConfig,
    ring_profile: UringRingProfile = UringRingProfile.DEFAULT,
) raises IoError -> UringProbePlan:
    """Computes the 4-tier capability plan for `version`, enforcing the Linux 5.15 floor.
    """
    if not version.is_at_least(URING_MIN_KERNEL_MAJOR, URING_MIN_KERNEL_MINOR):
        raise IoError.NOT_SUPPORTED

    var plan = UringProbePlan()
    plan.kernel_version = version
    var want_sqpoll = config.enable_sqpoll or ring_profile.is_sqpoll()
    var want_ext = ring_profile.is_extended()
    plan.use_sqpoll = want_sqpoll
    plan.use_sqe128 = want_ext
    plan.use_cqe32 = want_ext

    var flags: UInt32 = IORING_SETUP_CLAMP
    if config.cq_entries > 0:
        flags |= IORING_SETUP_CQSIZE

    if version.is_at_least(6, 12):
        plan.tier = UringTier.TIER0_6_12
        flags |= (
            IORING_SETUP_SINGLE_ISSUER
            | IORING_SETUP_DEFER_TASKRUN
            | IORING_SETUP_TASKRUN_FLAG
            | IORING_SETUP_SUBMIT_ALL
            | IORING_SETUP_NO_SQARRAY
        )
        plan.use_registered_ring_fd = True
        plan.use_pbuf_ring = True
        plan.use_pbuf_ring_inc = True
        plan.use_recvsend_bundle = True
        plan.use_napi = config.enable_napi
        plan.use_send_zc = True
        plan.use_multishot_accept = True
        plan.use_multishot_recv = True
        plan.use_fixed_files_sparse = True
        plan.use_msg_ring = True
        plan.use_ftruncate = True
        plan.use_zcrx = version.is_at_least(6, 15) and want_ext
    elif version.is_at_least(6, 6):
        plan.tier = UringTier.TIER1_6_6
        flags |= (
            IORING_SETUP_SINGLE_ISSUER
            | IORING_SETUP_DEFER_TASKRUN
            | IORING_SETUP_TASKRUN_FLAG
            | IORING_SETUP_SUBMIT_ALL
            | IORING_SETUP_NO_SQARRAY
        )
        plan.use_registered_ring_fd = True
        plan.use_pbuf_ring = True
        plan.use_pbuf_ring_inc = False
        plan.use_recvsend_bundle = version.is_at_least(6, 10)
        plan.use_napi = config.enable_napi and version.is_at_least(6, 8)
        plan.use_send_zc = True
        plan.use_multishot_accept = True
        plan.use_multishot_recv = True
        plan.use_fixed_files_sparse = True
        plan.use_msg_ring = True
        plan.use_ftruncate = version.is_at_least(6, 9)
        plan.use_zcrx = False
    elif version.is_at_least(6, 1):
        plan.tier = UringTier.TIER2_6_1
        # Drop NO_SQARRAY (introduced in 6.6)
        flags |= (
            IORING_SETUP_SINGLE_ISSUER
            | IORING_SETUP_DEFER_TASKRUN
            | IORING_SETUP_TASKRUN_FLAG
            | IORING_SETUP_SUBMIT_ALL
        )
        plan.use_registered_ring_fd = True
        plan.use_pbuf_ring = True
        plan.use_pbuf_ring_inc = False
        plan.use_recvsend_bundle = False
        plan.use_napi = False
        plan.use_send_zc = True
        plan.use_multishot_accept = True
        plan.use_multishot_recv = True
        plan.use_fixed_files_sparse = True
        plan.use_msg_ring = True
        plan.use_ftruncate = version.is_at_least(6, 9)
        plan.use_zcrx = False
    else:
        # Tier 3: Linux 5.15 - 6.0 (drop DEFER_TASKRUN & SINGLE_ISSUER)
        plan.tier = UringTier.TIER3_5_15
        if version.is_at_least(5, 19):
            flags |= (
                IORING_SETUP_COOP_TASKRUN
                | IORING_SETUP_TASKRUN_FLAG
                | IORING_SETUP_SUBMIT_ALL
            )
        elif version.is_at_least(5, 18):
            flags |= IORING_SETUP_SUBMIT_ALL

        plan.use_registered_ring_fd = version.is_at_least(5, 18)
        plan.use_pbuf_ring = version.is_at_least(5, 19)
        plan.use_pbuf_ring_inc = False
        plan.use_recvsend_bundle = False
        plan.use_napi = False
        plan.use_send_zc = version.is_at_least(6, 0)
        plan.use_multishot_accept = version.is_at_least(5, 19)
        plan.use_multishot_recv = version.is_at_least(6, 0)
        plan.use_fixed_files_sparse = version.is_at_least(5, 19)
        plan.use_msg_ring = version.is_at_least(5, 18)
        plan.use_zcrx = False

    if want_sqpoll:
        # SQPOLL is incompatible with DEFER_TASKRUN, COOP_TASKRUN, and TASKRUN_FLAG.
        flags &= ~(
            IORING_SETUP_DEFER_TASKRUN
            | IORING_SETUP_COOP_TASKRUN
            | IORING_SETUP_TASKRUN_FLAG
        )
        if not version.is_at_least(6, 0):
            flags &= ~IORING_SETUP_SINGLE_ISSUER
        flags |= IORING_SETUP_SQPOLL

    if want_ext:
        flags |= IORING_SETUP_SQE128 | IORING_SETUP_CQE32

    plan.setup_flags = flags
    plan.caps.tier = plan.tier.to_u8()
    plan.caps.has_multishot_accept = plan.use_multishot_accept
    plan.caps.has_multishot_recv = plan.use_multishot_recv
    plan.caps.has_pbuf_ring = plan.use_pbuf_ring
    plan.caps.has_pbuf_ring_inc = plan.use_pbuf_ring_inc
    plan.caps.has_send_zc = plan.use_send_zc
    plan.caps.has_napi = plan.use_napi
    plan.caps.has_sqpoll = plan.use_sqpoll
    plan.caps.has_zcrx = plan.use_zcrx
    plan.caps.supports_registered_buffers = True
    plan.caps.supports_registered_files = plan.use_fixed_files_sparse
    return plan^


def refine_plan_with_probe(
    mut plan: UringProbePlan,
    probe: io_uring_probe_64,
    params: io_uring_params,
):
    """Cross-checks `UringProbePlan` against live `IORING_REGISTER_PROBE` & `params.features`.
    """
    if probe.header.ops_len > 0:
        if not probe_supports_op(probe, IORING_OP_SEND_ZC):
            plan.use_send_zc = False
            plan.caps.has_send_zc = False
        if not probe_supports_op(probe, IORING_OP_MSG_RING):
            plan.use_msg_ring = False
        if not probe_supports_op(probe, IORING_OP_ACCEPT):
            plan.use_multishot_accept = False
            plan.caps.has_multishot_accept = False
        if not probe_supports_op(probe, IORING_OP_RECV):
            plan.use_multishot_recv = False
            plan.caps.has_multishot_recv = False
        if not probe_supports_op(probe, IORING_OP_FTRUNCATE):
            plan.use_ftruncate = False

    if (params.features & IORING_FEAT_RECVSEND_BUNDLE) == 0:
        plan.use_recvsend_bundle = False
    if (
        params.features & IORING_FEAT_REG_REG_RING
    ) == 0 and plan.tier == UringTier.TIER3_5_15:
        plan.use_registered_ring_fd = False


def step_down_tier(
    mut plan: UringProbePlan,
    config: ProactorConfig,
    ring_profile: UringRingProfile,
) -> Bool:
    """Steps down one tier on `-EINVAL` during `io_uring_setup` ladder probing.
    """
    if plan.tier == UringTier.TIER0_6_12:
        try:
            plan = build_uring_probe_plan(
                LinuxKernelVersion(6, 6, 0), config, ring_profile
            )
            return True
        except:
            return False
    if plan.tier == UringTier.TIER1_6_6:
        try:
            plan = build_uring_probe_plan(
                LinuxKernelVersion(6, 1, 0), config, ring_profile
            )
            return True
        except:
            return False
    if plan.tier == UringTier.TIER2_6_1:
        try:
            plan = build_uring_probe_plan(
                LinuxKernelVersion(5, 15, 0), config, ring_profile
            )
            return True
        except:
            return False
    return False


# ===-----------------------------------------------------------------------===#
# IOU_PBUF_RING_INC Refcounted Buffer Ring State Machine (All Platforms)
# ===-----------------------------------------------------------------------===#

comptime _BUF_F_KERNEL_DONE: UInt8 = 1
comptime _BUF_F_IN_RING: UInt8 = 2
comptime _URING_OP_BUNDLE_FLAG: UInt16 = 1 << 0

# Internal per-CQE slice-offset tag packed into unused CQE flags bits [5..15]
# (kernel IORING_CQE_F_* uses bits [0..4]; buffer ID uses bits [16..31]).
comptime _URING_SLICE_TAG_BIT: UInt32 = 1 << 15
comptime _URING_SLICE_IDX_SHIFT: UInt32 = 5
comptime _URING_SLICE_RING_LEN: Int = 1024
comptime _URING_SLICE_IDX_MASK: UInt32 = UInt32(_URING_SLICE_RING_LEN - 1)
comptime _URING_SLICE_CLEAR_MASK: UInt32 = ~UInt32(0xFFE0)


struct _BufSlotMeta(Copyable, Movable):
    """Packed 16-byte per-buffer-ID metadata (single cache-line touch, `shl 4` indexing).
    """

    var active_leases: UInt32
    var cqe_offset: Int32
    var take_offset: Int32
    var flags: UInt8
    var _pad0: UInt8
    var _pad1: UInt16

    @inline(.always)
    def __init__(out self):
        self.active_leases = 0
        self.cqe_offset = 0
        self.take_offset = 0
        self.flags = _BUF_F_KERNEL_DONE | _BUF_F_IN_RING
        self._pad0 = 0
        self._pad1 = 0


struct _UringActiveLeasesView(TrivialRegisterPassable):
    """Zero-allocation indexed view of `active_leases[bid]` over `_BufSlotMeta`.
    """

    var _meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin]
    var _mask: Int

    @inline(.always)
    def __init__(
        out self,
        meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin],
        mask: Int,
    ):
        self._meta = meta
        self._mask = mask

    @inline(.always)
    def __getitem__(self, idx: Int) -> UInt32:
        return self._meta.unsafe_offset(idx & self._mask)[].active_leases


struct _UringConsumedOffsetView(TrivialRegisterPassable):
    """Zero-allocation indexed view of `consumed_offset[bid]` over `_BufSlotMeta`.
    """

    var _meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin]
    var _mask: Int

    @inline(.always)
    def __init__(
        out self,
        meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin],
        mask: Int,
    ):
        self._meta = meta
        self._mask = mask

    @inline(.always)
    def __getitem__(self, idx: Int) -> Int:
        var m = self._meta.unsafe_offset(idx & self._mask)
        var c = m[].cqe_offset
        var t = m[].take_offset
        return Int(c if c >= t else t)


struct _UringKernelDoneView(TrivialRegisterPassable):
    """Zero-allocation indexed view of `kernel_done[bid]` over `_BufSlotMeta`.
    """

    var _meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin]
    var _mask: Int

    @inline(.always)
    def __init__(
        out self,
        meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin],
        mask: Int,
    ):
        self._meta = meta
        self._mask = mask

    @inline(.always)
    def __getitem__(self, idx: Int) -> Bool:
        return (
            self._meta.unsafe_offset(idx & self._mask)[].flags
            & _BUF_F_KERNEL_DONE
        ) != 0


struct _UringInKernelRingView(TrivialRegisterPassable):
    """Zero-allocation indexed view of `in_kernel_ring[bid]` over `_BufSlotMeta`.
    """

    var _meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin]
    var _mask: Int

    @inline(.always)
    def __init__(
        out self,
        meta: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin],
        mask: Int,
    ):
        self._meta = meta
        self._mask = mask

    @inline(.always)
    def __getitem__(self, idx: Int) -> Bool:
        return (
            self._meta.unsafe_offset(idx & self._mask)[].flags & _BUF_F_IN_RING
        ) != 0


@fieldwise_init
struct UringBundleSlice(Defaultable, TrivialRegisterPassable):
    """Single contiguous slice harvested from an `IORING_RECVSEND_BUNDLE` CQE.
    """

    var bid: UInt16
    var offset: Int32
    var length: Int32

    def __init__(out self):
        self.bid = 0
        self.offset = 0
        self.length = 0


struct UringBufRingState(Deinitable, not Movable):
    """Refcounted `IOU_PBUF_RING` / `IOU_PBUF_RING_INC` pool state machine.

    Uses a single contiguous 16-byte AoS `_BufSlotMeta` allocation with
    power-of-2 bitmask indexing (zero `idiv`, zero `List` bounds checks) and
    tracks per-CQE incremental slice offsets so batched or out-of-order CQE
    completions never clobber one another or read out of bounds.
    """

    # Hot fields packed together in the leading cache line
    var _ring_mask: Int
    var buf_size: Int
    var _buf_base_ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var _meta_ptr: MutPointer[_BufSlotMeta, MutUnsafeUntrackedOrigin]
    var _acquired_count: Int
    var _recycled_count: Int
    var registered_on_kernel: Bool
    var incremental: Bool
    var kernel_mmap_ring: Bool
    var bgid: UInt16
    var _local_tail: UInt16
    var _ring_head: UInt16
    var ring_entries: Int

    var _ring_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _ring_mmap_len: Int
    var _buf_mem: Allocation[UInt8]
    var _meta_mem: Allocation[_BufSlotMeta]
    var _ring_bids_ptr: MutPointer[UInt16, MutUnsafeUntrackedOrigin]
    var _ring_bids_mem: Allocation[UInt16]

    # Zero-alloc compatibility views (cold; untouched by hot paths)
    var active_leases: _UringActiveLeasesView
    var consumed_offset: _UringConsumedOffsetView
    var kernel_done: _UringKernelDoneView
    var in_kernel_ring: _UringInKernelRingView

    # Per-CQE incremental slice offset ring (indexed by bits [5..14] of flags)
    var _cqe_slice_seq: UInt32
    var _cqe_slice_offsets: Array[Int32, _URING_SLICE_RING_LEN]

    def __init__(
        out self,
        bgid: UInt16 = 0,
        ring_entries: Int = 256,
        buf_size: Int = 4096,
        incremental: Bool = True,
    ):
        var entries = ring_entries if ring_entries > 0 else 256
        if entries > URING_MAX_PBUF_ENTRIES:
            entries = URING_MAX_PBUF_ENTRIES
        # Ensure power of 2
        var pow2 = 1
        while pow2 < entries:
            pow2 <<= 1
        entries = pow2

        self._ring_mask = entries - 1
        self.buf_size = buf_size if buf_size > 0 else 4096
        self._buf_mem = alloc(Layout[UInt8](length=entries * self.buf_size))
        self._buf_base_ptr = self._buf_mem.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._meta_mem = alloc(Layout[_BufSlotMeta](length=entries))
        self._meta_ptr = self._meta_mem.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._ring_bids_mem = alloc(Layout[UInt16](length=entries))
        self._ring_bids_ptr = (
            self._ring_bids_mem.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        for i in range(entries):
            self._meta_ptr.unsafe_offset(i).unsafe_write(_BufSlotMeta())
            self._ring_bids_ptr.unsafe_offset(i)[] = UInt16(i)

        self._acquired_count = 0
        self._recycled_count = 0
        self.registered_on_kernel = False
        self.incremental = incremental
        self.kernel_mmap_ring = False
        self.bgid = bgid
        self._local_tail = UInt16(entries)
        self._ring_head = UInt16(0)
        self.ring_entries = entries

        self._ring_ptr = None
        self._ring_mmap_len = 0

        self.active_leases = _UringActiveLeasesView(
            self._meta_ptr, self._ring_mask
        )
        self.consumed_offset = _UringConsumedOffsetView(
            self._meta_ptr, self._ring_mask
        )
        self.kernel_done = _UringKernelDoneView(self._meta_ptr, self._ring_mask)
        self.in_kernel_ring = _UringInKernelRingView(
            self._meta_ptr, self._ring_mask
        )

        self._cqe_slice_seq = 0
        self._cqe_slice_offsets = Array[Int32, _URING_SLICE_RING_LEN](
            fill=Int32(0)
        )

    def __deinit__(deinit self):
        comptime if CompilationTarget.is_linux():
            if self.kernel_mmap_ring:
                if case .some(rp) = self._ring_ptr:
                    _ = munmap(rp, self._ring_mmap_len)
        dealloc(self._ring_bids_mem^)
        dealloc(self._meta_mem^)
        dealloc(self._buf_mem^)

    @inline(.always)
    def buf_ptr(
        self, bid: UInt16
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        var b = Int(bid) & self._ring_mask
        return self._buf_base_ptr.unsafe_offset(b * self.buf_size)

    @inline(.always)
    def buf_ptr_at(
        self, bid: UInt16, offset: Int
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        var b = Int(bid) & self._ring_mask
        return self._buf_base_ptr.unsafe_offset(b * self.buf_size + offset)

    @inline(.always)
    def peek_head_bid(self) -> UInt16:
        return self._ring_bids_ptr.unsafe_offset(
            Int(self._ring_head) & self._ring_mask
        )[]

    def register_on_ring(
        mut self, ring_fd: c_int, incremental: Bool
    ) -> IoError:
        """Registers the `io_uring_buf_ring` on Linux via `IORING_REGISTER_PBUF_RING`.
        """
        self.incremental = incremental
        comptime if CompilationTarget.is_linux():
            if ring_fd < 0:
                return IoError.BADF
            var ring_bytes = self.ring_entries * size_of[io_uring_buf]()
            var mapped_opt = mmap(
                None,
                ring_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
            guard case .some(ring_raw) = mapped_opt else:
                return IoError.from_errno(errno_val())

            var reg = io_uring_buf_reg()
            reg.ring_addr = UInt64(Int(ring_raw))
            reg.ring_entries = UInt32(self.ring_entries)
            reg.bgid = self.bgid
            reg.flags = IOU_PBUF_RING_INC if incremental else UInt16(0)
            var reg_ptr = Pointer(to=reg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(reg_ptr)

            var rc = io_uring_register(
                ring_fd,
                IORING_REGISTER_PBUF_RING,
                reg_ptr.unsafe_bitcast[NoneType](),
                1,
            )
            _uring_pin_ptr(reg_ptr)
            if rc < 0 and incremental:
                # Retry without IOU_PBUF_RING_INC if kernel lacks 6.12 support
                reg.flags = 0
                self.incremental = False
                _uring_pin_ptr(reg_ptr)
                rc = io_uring_register(
                    ring_fd,
                    IORING_REGISTER_PBUF_RING,
                    reg_ptr.unsafe_bitcast[NoneType](),
                    1,
                )
                _uring_pin_ptr(reg_ptr)
            _ = reg
            if rc < 0:
                var err = IoError.from_errno(errno_val())
                _ = munmap(ring_raw, ring_bytes)
                return err

            self._ring_ptr = ring_raw
            self._ring_mmap_len = ring_bytes
            self.kernel_mmap_ring = True
            self.registered_on_kernel = True

            # Populate all initial buffer entries into the ring (do not clobber bufs[0].resv == br->tail)
            var bufs = ring_raw.unsafe_bitcast[io_uring_buf]()
            for i in range(self.ring_entries):
                bufs[unsafe_offset=i].addr = UInt64(
                    Int(self.buf_ptr(UInt16(i)))
                )
                bufs[unsafe_offset=i].len = UInt32(self.buf_size)
                bufs[unsafe_offset=i].bid = UInt16(i)
                self._ring_bids_ptr.unsafe_offset(i)[] = UInt16(i)
            var br = ring_raw.unsafe_bitcast[io_uring_buf_ring]()
            var tail_ptr = (
                Pointer(to=br[].tail)
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                .unsafe_bitcast[Atomic[UInt16]]()
            )
            self._ring_head = UInt16(0)
            self._local_tail = UInt16(self.ring_entries)
            tail_ptr[].store[ordering=Ordering.release](self._local_tail)
            return IoError.OK
        else:
            return IoError.OK

    def unregister_from_ring(mut self, ring_fd: c_int):
        comptime if CompilationTarget.is_linux():
            if self.registered_on_kernel and ring_fd >= 0:
                var reg = io_uring_buf_reg()
                reg.bgid = self.bgid
                var reg_ptr = Pointer(to=reg).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(reg_ptr)
                _ = io_uring_register(
                    ring_fd,
                    IORING_UNREGISTER_PBUF_RING,
                    reg_ptr.unsafe_bitcast[NoneType](),
                    1,
                )
                _uring_pin_ptr(reg_ptr)
                _ = reg
                self.registered_on_kernel = False
            if self.kernel_mmap_ring:
                if case .some(rp) = self._ring_ptr:
                    _ = munmap(rp, self._ring_mmap_len)
                self._ring_ptr = None
                self._ring_mmap_len = 0
                self.kernel_mmap_ring = False

    @inline(.always)
    def on_cqe_buffer_offset(
        mut self, bid: UInt16, flags: UInt32, res: Int32 = 0
    ) -> Int:
        """Updates slot refcount/cursor on a buffered CQE and returns this CQE's exact byte offset.
        """
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        var leases = m[].active_leases
        if leases < UInt32.max:
            m[].active_leases = leases + 1
        self._acquired_count += 1
        var f = m[].flags & ~_BUF_F_IN_RING
        var slice_off = Int(m[].cqe_offset)
        if res > 0:
            var next_off = slice_off + Int(res)
            if next_off > self.buf_size:
                next_off = self.buf_size
            m[].cqe_offset = Int32(next_off)
        # Under IOU_PBUF_RING_INC, IORING_CQE_F_BUF_MORE means kernel still holds remaining slice.
        if (flags & IORING_CQE_F_BUF_MORE) != 0:
            f &= ~_BUF_F_KERNEL_DONE
        else:
            f |= _BUF_F_KERNEL_DONE
            if (
                self._ring_bids_ptr.unsafe_offset(
                    Int(self._ring_head) & self._ring_mask
                )[]
                == bid
            ):
                self._ring_head += 1
        m[].flags = f
        return slice_off

    def resolve_bundle_cqe(
        mut self,
        first_bid: UInt16,
        total_bytes: Int,
        flags: UInt32,
        out_slices: MutPointer[UringBundleSlice, MutUnsafeUntrackedOrigin],
        max_slices: Int,
    ) -> Tuple[Int, Int]:
        """Walks ring-order `io_uring_buf` entries consumed by a multi-buffer
        `IORING_RECVSEND_BUNDLE` CQE starting at `first_bid`.

        Updates `active_leases`, `cqe_offset`, `_BUF_F_IN_RING`, `_BUF_F_KERNEL_DONE`,
        and `_ring_head` for every consumed buffer and returns `(slice_count, remaining_bytes)`.
        """
        if total_bytes <= 0 or max_slices <= 0:
            return (0, 0)

        var pos = self._ring_head
        var found = False
        var avail_slots = Int(self._local_tail - self._ring_head)
        if avail_slots <= 0 or avail_slots > self.ring_entries:
            avail_slots = self.ring_entries
        for _ in range(avail_slots):
            if (
                self._ring_bids_ptr.unsafe_offset(Int(pos) & self._ring_mask)[]
                == first_bid
            ):
                found = True
                break
            pos += 1
        if not found:
            pos = self._ring_head

        var rem = total_bytes
        var count = 0
        var steps = 0
        while rem > 0 and count < max_slices and steps < self.ring_entries:
            var bid = self._ring_bids_ptr.unsafe_offset(
                Int(pos) & self._ring_mask
            )[]
            var b = Int(bid) & self._ring_mask
            var m = self._meta_ptr.unsafe_offset(b)
            var slice_off = Int(m[].cqe_offset)
            if slice_off < 0:
                slice_off = 0
            elif slice_off > self.buf_size:
                slice_off = self.buf_size
            var avail = self.buf_size - slice_off
            if avail <= 0:
                pos += 1
                steps += 1
                continue

            var chunk = rem if rem <= avail else avail
            out_slices.unsafe_offset(count)[] = UringBundleSlice(
                bid, Int32(slice_off), Int32(chunk)
            )
            count += 1

            var leases = m[].active_leases
            if leases < UInt32.max:
                m[].active_leases = leases + 1
            self._acquired_count += 1

            var f = m[].flags & ~_BUF_F_IN_RING
            m[].cqe_offset = Int32(slice_off + chunk)
            rem -= chunk
            if rem == 0 and (flags & IORING_CQE_F_BUF_MORE) != 0:
                f &= ~_BUF_F_KERNEL_DONE
                m[].flags = f
            else:
                f |= _BUF_F_KERNEL_DONE
                m[].flags = f
                pos += 1
            steps += 1

        self._ring_head = pos
        return (count, rem)

    @inline(.always)
    def on_cqe_buffer(mut self, bid: UInt16, flags: UInt32, res: Int32 = 0):
        """Updates `active_leases[bid]`, `consumed_offset[bid]`, and `kernel_done[bid]` on a buffered CQE.
        """
        _ = self.on_cqe_buffer_offset(bid, flags, res)

    @inline(.always)
    def record_cqe_slice_offset(
        mut self, slice_off: Int, raw_flags: UInt32
    ) -> UInt32:
        """Stores per-CQE `slice_off` in the ring and returns tagged `flags` for deferred extraction.
        """
        var idx = self._cqe_slice_seq & _URING_SLICE_IDX_MASK
        self._cqe_slice_seq += 1
        self._cqe_slice_offsets.unsafe_ptr().unsafe_offset(Int(idx))[] = Int32(
            slice_off
        )
        return (
            (raw_flags & _URING_SLICE_CLEAR_MASK)
            | _URING_SLICE_TAG_BIT
            | (idx << _URING_SLICE_IDX_SHIFT)
        )

    @inline(.always)
    def resolve_cqe_slice(
        mut self, bid: UInt16, res: Int, flags: UInt32
    ) -> Tuple[MutPointer[UInt8, MutUnsafeUntrackedOrigin], Int]:
        """Resolves `(ptr, clamped_len)` for a buffered CQE, preventing OOB bleed past `buf_size`.
        """
        var b = Int(bid) & self._ring_mask
        var slice_off: Int
        if (flags & _URING_SLICE_TAG_BIT) != 0:
            var idx = Int(
                (flags >> _URING_SLICE_IDX_SHIFT) & _URING_SLICE_IDX_MASK
            )
            slice_off = Int(
                self._cqe_slice_offsets.unsafe_ptr().unsafe_offset(idx)[]
            )
        else:
            var m = self._meta_ptr.unsafe_offset(b)
            slice_off = Int(m[].take_offset)
            if res > 0:
                var next_off = slice_off + res
                if next_off > self.buf_size:
                    next_off = self.buf_size
                m[].take_offset = Int32(next_off)
        if slice_off < 0:
            slice_off = 0
        elif slice_off > self.buf_size:
            slice_off = self.buf_size
        var avail = self.buf_size - slice_off
        var clamped_len = res if res <= avail else avail
        if clamped_len < 0:
            clamped_len = 0
        var ptr = self._buf_base_ptr.unsafe_offset(
            b * self.buf_size + slice_off
        )
        return (ptr, clamped_len)

    @inline(.always)
    def take_slice_ptr(
        mut self, bid: UInt16, length: Int
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        """Returns the pointer for the current incremental buffer slice of `bid`.
        """
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        var slice_off = Int(m[].take_offset)
        if length > 0:
            var next_off = slice_off + length
            if next_off > self.buf_size:
                next_off = self.buf_size
            m[].take_offset = Int32(next_off)
        return self._buf_base_ptr.unsafe_offset(b * self.buf_size + slice_off)

    @inline(.always)
    def on_cqe_buffer_empty(mut self, bid: UInt16, flags: UInt32):
        """Handles a `res <= 0` CQE carrying `IORING_CQE_F_BUFFER` without leaking a lease.
        """
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        m[].flags &= ~_BUF_F_IN_RING
        if (flags & IORING_CQE_F_BUF_MORE) == 0:
            if self._ring_bids_ptr.unsafe_offset(
                Int(self._ring_head) & self._ring_mask
            )[] == UInt16(b):
                self._ring_head += 1
            self.mark_kernel_done(UInt16(b))
        else:
            m[].flags &= ~_BUF_F_KERNEL_DONE

    @inline(.always)
    def mark_kernel_done(mut self, bid: UInt16):
        """Explicitly marks kernel finished with `bid`; recycles if `active_leases[bid] == 0`.
        """
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        var f = m[].flags | _BUF_F_KERNEL_DONE
        m[].flags = f
        if m[].active_leases == 0 and (f & _BUF_F_IN_RING) == 0:
            self._push_back_to_ring_slot(b, UInt16(b))

    @inline(.always)
    def retain_buf(mut self, bid: UInt16) -> Bool:
        """Increments `active_leases[bid]` if currently leased (`> 0`)."""
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        var leases = m[].active_leases
        if leases == 0 or leases == UInt32.max:
            return False
        m[].active_leases = leases + 1
        return True

    @inline(.always)
    def recycle_buf(mut self, bid: UInt16):
        """Decrements `active_leases[bid]`; recycles ONLY when `active == 0 and kernel_done`.
        """
        var b = Int(bid) & self._ring_mask
        var m = self._meta_ptr.unsafe_offset(b)
        var leases = m[].active_leases
        if leases == 0:
            return
        leases -= 1
        m[].active_leases = leases
        if (
            leases == 0
            and (m[].flags & (_BUF_F_KERNEL_DONE | _BUF_F_IN_RING))
            == _BUF_F_KERNEL_DONE
        ):
            self._push_back_to_ring_slot(b, UInt16(b))

    @inline(.always)
    def _push_back_to_ring_slot(mut self, b: Int, bid: UInt16):
        var m = self._meta_ptr.unsafe_offset(b)
        m[].flags = _BUF_F_KERNEL_DONE | _BUF_F_IN_RING
        m[].cqe_offset = 0
        m[].take_offset = 0
        self._recycled_count += 1

        var slot = Int(self._local_tail) & self._ring_mask
        self._ring_bids_ptr.unsafe_offset(slot)[] = bid
        self._local_tail += 1

        if self.registered_on_kernel:
            if case .some(ring_raw) = self._ring_ptr:
                var bufs = ring_raw.unsafe_bitcast[io_uring_buf]()
                bufs[unsafe_offset=slot].addr = UInt64(
                    Int(self._buf_base_ptr.unsafe_offset(b * self.buf_size))
                )
                bufs[unsafe_offset=slot].len = UInt32(self.buf_size)
                bufs[unsafe_offset=slot].bid = bid
                var br = ring_raw.unsafe_bitcast[io_uring_buf_ring]()
                var tail_ptr = (
                    Pointer(to=br[].tail)
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    .unsafe_bitcast[Atomic[UInt16]]()
                )
                tail_ptr[].store[ordering=Ordering.release](self._local_tail)

    @inline(.always)
    def _push_back_to_ring(mut self, bid: UInt16):
        var b = Int(bid) & self._ring_mask
        self._push_back_to_ring_slot(b, UInt16(b))

    @inline(.always)
    def active_lease_total(self) -> Int:
        var total = 0
        for i in range(self.ring_entries):
            total += Int(self._meta_ptr.unsafe_offset(i)[].active_leases)
        return total

    @inline(.always)
    def recycled_count(self) -> Int:
        return self._recycled_count

    @inline(.always)
    def acquired_count(self) -> Int:
        return self._acquired_count


# ===-----------------------------------------------------------------------===#
# CQE State Transition Helpers (Pure Cross-Platform)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def apply_send_zc_cqe(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    res: Int32,
    flags: UInt32,
):
    """Applies adaptive `SEND_ZC` `CQE_F_MORE` -> `WAIT_NOTIF` -> `CQE_F_NOTIF` state rules.
    """
    if (flags & IORING_CQE_F_NOTIF) != 0:
        if op[].state != OpStateCode.WAIT_NOTIF:
            op[].res = res
        op[].flags = flags
        op[].state = OpStateCode.DONE
        return

    op[].res = res
    op[].flags = flags
    if op[].op_kind == OpKind.SEND_ZC and (flags & IORING_CQE_F_MORE) != 0:
        op[].state = OpStateCode.WAIT_NOTIF
    else:
        op[].state = OpStateCode.DONE


@inline(.always)
def is_cancel_cqe_user_data(user_data: UInt64) -> Bool:
    """2-CQE cancellation rule: returns `True` if CQE belongs to `ASYNC_CANCEL` SQE.
    """
    return (user_data & CANCEL_TAG_BIT) != 0


@inline(.always)
def multishot_needs_rearm(
    op_kind: OpKind, op_state: OpStateCode, res: Int32, flags: UInt32
) -> Bool:
    """Returns `True` if a multishot `ACCEPT` or `RECV_BUFFERED` lost `IORING_CQE_F_MORE`.
    """
    if op_kind != OpKind.ACCEPT and op_kind != OpKind.RECV_BUFFERED:
        return False
    if op_state == OpStateCode.CANCEL_PENDING or res == IoError.CANCELED.code:
        return False
    if res < 0 and res != IoError.NO_BUFS.code:
        return False
    return (flags & IORING_CQE_F_MORE) == 0


@inline(.always)
def cqe_has_sock_nonempty(flags: UInt32) -> Bool:
    """Returns `True` if CQE carries `IORING_CQE_F_SOCK_NONEMPTY` (Linux 6.10+).
    """
    return (flags & IORING_CQE_F_SOCK_NONEMPTY) != 0


@inline(.always)
def cqe_sock_nonempty_needs_immediate_rearm(
    op_kind: OpKind, op_state: OpStateCode, res: Int32, flags: UInt32
) -> Bool:
    """Returns `True` when `IORING_CQE_F_SOCK_NONEMPTY` signals unread socket data
    after a terminating `RECV` or `RECV_BUFFERED` CQE so callers can re-arm immediately
    without an extra poll round-trip.
    """
    if op_kind != OpKind.RECV and op_kind != OpKind.RECV_BUFFERED:
        return False
    if op_state == OpStateCode.CANCEL_PENDING or res <= 0:
        return False
    if (flags & IORING_CQE_F_MORE) != 0:
        return False
    return (flags & IORING_CQE_F_SOCK_NONEMPTY) != 0


# ===-----------------------------------------------------------------------===#
# Doorbell Callback
# ===-----------------------------------------------------------------------===#


def _uring_noop_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


@fieldwise_init
struct _UringDoorbellCtx(Defaultable, TrivialRegisterPassable):
    var wakeup_efd: c_int

    def __init__(out self):
        self.wakeup_efd = -1


def _uring_doorbell_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    comptime if CompilationTarget.is_linux():
        var dctx = ctx.unsafe_bitcast[_UringDoorbellCtx]()
        if dctx[].wakeup_efd >= 0:
            var one: UInt64 = 1
            var one_ptr = Pointer(to=one).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(one_ptr)
            _ = external_call["write", c_ssize_t](
                dctx[].wakeup_efd,
                one_ptr.unsafe_bitcast[NoneType](),
                c_size_t(8),
            )
            _uring_pin_ptr(one_ptr)
            _ = one


def _drain_uring_eventfd(efd: c_int):
    comptime if CompilationTarget.is_linux():
        if efd >= 0:
            var buf: UInt64 = 0
            var buf_ptr = Pointer(to=buf).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(buf_ptr)
            _ = external_call["read", c_ssize_t](
                efd,
                buf_ptr.unsafe_bitcast[NoneType](),
                c_size_t(8),
            )
            _uring_pin_ptr(buf_ptr)
            _ = buf


# ===-----------------------------------------------------------------------===#
# IoUringProactor
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _UringProcWaiter(Copyable, Movable):
    var op_addr: Int
    var pidfd: Int32


struct IoUringProactor(Deinitable, not Movable, Proactor):
    """Linux 5.15–6.15+ `io_uring` per-shard `Proactor` (`not Movable`)."""

    comptime Fd = Int32

    var config: ProactorConfig
    var ring_profile: UringRingProfile
    var plan: UringProbePlan
    var initialized: Bool
    var _auto_init_shard: Bool
    var _init_attempted: Bool
    var _synthetic_mode: Bool
    var _last_init_err: IoError
    var shard_id: Int
    var cpu_id: Int

    var ring_fd: c_int
    var registered_ring_idx: Int32
    var wakeup_efd: c_int
    var _doorbell_ctx: _UringDoorbellCtx
    var _doorbell_dummy_op: IntrusiveOpHeader
    var _doorbell_armed: Bool

    # Mapped ring pointers & offsets
    var _sq_ring_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _sq_ring_size: Int
    var _cq_ring_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _cq_ring_size: Int
    var _sqes_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _sqes_size: Int
    var _single_mmap: Bool

    var _sq_head_off: UInt32
    var _sq_tail_off: UInt32
    var _sq_mask: UInt32
    var _sq_entries: UInt32
    var _sq_flags_off: UInt32
    var _sq_array_off: UInt32
    var _local_sq_tail: UInt32
    var _cached_sq_head: UInt32
    var _sq_unsubmitted: UInt32
    var _sqe_stride: UInt
    var _use_sq_array: Bool

    var _cq_head_off: UInt32
    var _cq_tail_off: UInt32
    var _cq_mask: UInt32
    var _cq_entries: UInt32
    var _cq_cqes_off: UInt32
    var _cqe_stride: UInt

    # Sparse fixed-file table (IORING_REGISTER_FILES2 + ACCEPT_DIRECT)
    var _fixed_files_registered: Bool
    var _fixed_active_count: Int
    var _fixed_file_slots: List[Int32]
    var _fd_to_fixed_slot: List[Int32]
    var _next_fixed_slot: Int

    # Buffer ring (IOU_PBUF_RING_INC refcount state machine)
    var pbuf_pool: UringBufRingState

    # Telemetry & state counters
    var _inflight_ops: Int
    var _cancel_cqes_ignored: Int
    var _multishot_rearms: Int
    var _sock_nonempty_hints: Int
    var _sock_nonempty_rearm_hints: Int
    var _send_zc_count: Int
    var _send_copy_count: Int
    var doorbell_wake_events: Int
    var io_uring_enter_syscalls: Int
    var _napi_registered: Bool
    var _zcrx_registered: Bool

    # Lazy bounded BlockingFilePool for submit_blocking & < 6.9 ftruncate fallback
    var _fallback_mpsc: VyukovMpscQueue
    var _fallback_local_park: Atomic[UInt8]
    var _fallback_doorbell_bound: Bool
    var _fallback_pool: BlockingFilePool
    var _proc_waiters: List[_UringProcWaiter]

    def __init__(
        out self,
        config: ProactorConfig = ProactorConfig(),
        ring_profile: UringRingProfile = UringRingProfile.DEFAULT,
    ):
        self.config = config.copy()
        self.ring_profile = ring_profile
        self.plan = UringProbePlan()
        self.initialized = False
        self._auto_init_shard = False
        self._init_attempted = False
        self._synthetic_mode = False
        self._last_init_err = IoError.OK
        self.shard_id = 0
        self.cpu_id = -1

        self.ring_fd = -1
        self.registered_ring_idx = -1
        self.wakeup_efd = -1
        self._doorbell_ctx = _UringDoorbellCtx(-1)
        self._doorbell_dummy_op = IntrusiveOpHeader(OpKind.POLL)
        self._doorbell_armed = False

        self._sq_ring_ptr = None
        self._sq_ring_size = 0
        self._cq_ring_ptr = None
        self._cq_ring_size = 0
        self._sqes_ptr = None
        self._sqes_size = 0
        self._single_mmap = False

        self._sq_head_off = 0
        self._sq_tail_off = 0
        self._sq_mask = 0
        self._sq_entries = 0
        self._sq_flags_off = 0
        self._sq_array_off = 0
        self._local_sq_tail = 0
        self._cached_sq_head = 0
        self._sq_unsubmitted = 0
        self._sqe_stride = UInt(size_of[io_uring_sqe]())
        self._use_sq_array = True

        self._cq_head_off = 0
        self._cq_tail_off = 0
        self._cq_mask = 0
        self._cq_entries = 0
        self._cq_cqes_off = 0
        self._cqe_stride = UInt(size_of[io_uring_cqe]())

        self._fixed_files_registered = False
        self._fixed_active_count = 0
        self._fixed_file_slots = List[Int32]()
        self._fd_to_fixed_slot = List[Int32]()
        self._next_fixed_slot = 0

        self.pbuf_pool = UringBufRingState(
            bgid=0,
            ring_entries=config.validated_uring_pbuf_entries(),
            buf_size=config.validated_pbuf_size(),
            incremental=True,
        )

        self._inflight_ops = 0
        self._cancel_cqes_ignored = 0
        self._multishot_rearms = 0
        self._sock_nonempty_hints = 0
        self._sock_nonempty_rearm_hints = 0
        self._send_zc_count = 0
        self._send_copy_count = 0
        self.doorbell_wake_events = 0
        self.io_uring_enter_syscalls = 0
        self._napi_registered = False
        self._zcrx_registered = False

        self._fallback_mpsc = VyukovMpscQueue()
        self._fallback_local_park = Atomic[UInt8](PARK_RUNNING)
        self._fallback_doorbell_bound = False
        var dummy_db = DoorbellHandle(
            MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            ),
            _uring_noop_wake,
            MutOpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=8),
        )
        var dummy_waker = ShardWaker(
            MutPointer[VyukovMpscQueue, MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            ),
            dummy_db^,
        )
        self._fallback_pool = BlockingFilePool(
            dummy_waker, FILE_POOL_DEFAULT_THREADS
        )
        self._proc_waiters = List[_UringProcWaiter]()

    def __deinit__(deinit self):
        self.shutdown_cleanup()

    def shutdown_cleanup(mut self):
        """Drains ring and unmaps/unregisters all Linux `io_uring` resources."""
        self._fallback_pool.shutdown()
        comptime if CompilationTarget.is_linux():
            if self.ring_fd >= 0:
                if self._inflight_ops > 0:
                    _ = self._submit_cancel_any_and_drain()
            for i in range(len(self._proc_waiters)):
                if self._proc_waiters[i].pidfd >= 0:
                    _ = close(self._proc_waiters[i].pidfd)
            self._proc_waiters.clear()
            if self.ring_fd >= 0:
                if self._fixed_files_registered:
                    _ = io_uring_register(
                        self.ring_fd, IORING_UNREGISTER_FILES, None, 0
                    )
                    self._fixed_files_registered = False
                self.pbuf_pool.unregister_from_ring(self.ring_fd)
                if self._napi_registered:
                    var napi = io_uring_napi()
                    napi.opcode = IORING_NAPI_REGISTER_OP_REMOVE
                    var napi_ptr = Pointer(to=napi).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                    _uring_pin_ptr(napi_ptr)
                    _ = io_uring_register(
                        self.ring_fd,
                        IORING_UNREGISTER_NAPI,
                        napi_ptr.unsafe_bitcast[NoneType](),
                        1,
                    )
                    _uring_pin_ptr(napi_ptr)
                    _ = napi
                    self._napi_registered = False
                if self.registered_ring_idx >= 0:
                    var upd = io_uring_rsrc_update(
                        UInt32(self.registered_ring_idx), UInt32(0), UInt64(0)
                    )
                    var upd_ptr = Pointer(to=upd).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                    _uring_pin_ptr(upd_ptr)
                    _ = io_uring_register(
                        self.ring_fd,
                        IORING_UNREGISTER_RING_FDS,
                        upd_ptr.unsafe_bitcast[NoneType](),
                        1,
                    )
                    _uring_pin_ptr(upd_ptr)
                    _ = upd
                    self.registered_ring_idx = -1
                if case .some(sqes) = self._sqes_ptr:
                    _ = munmap(sqes, self._sqes_size)
                    self._sqes_ptr = None
                if not self._single_mmap:
                    if case .some(cq) = self._cq_ring_ptr:
                        _ = munmap(cq, self._cq_ring_size)
                self._cq_ring_ptr = None
                if case .some(sq) = self._sq_ring_ptr:
                    _ = munmap(sq, self._sq_ring_size)
                    self._sq_ring_ptr = None
                _ = close(self.ring_fd)
                self.ring_fd = -1
            if self.wakeup_efd >= 0:
                _ = close(self.wakeup_efd)
                self.wakeup_efd = -1
                self._doorbell_ctx.wakeup_efd = -1
        self._doorbell_armed = False
        self._fixed_files_registered = False
        self._fixed_active_count = 0
        self._synthetic_mode = False
        self.initialized = False

    def prepare_for_shard(mut self, shard_id: Int):
        """Non-raising shard preparation called by `CoreShard.__init__`.

        Creates the cross-thread `wakeup_efd` eagerly so `DoorbellHandle`s wired
        before worker threads spawn never lose wakes, while deferring
        `io_uring_setup` (`SINGLE_ISSUER` / `DEFER_TASKRUN` / `REGISTER_RING_FDS`)
        to the OS thread that executes the shard loop.
        """
        self.shard_id = shard_id
        self._auto_init_shard = True
        comptime if CompilationTarget.is_linux():
            _ignore_sigpipe_uring_once()
            if len(self._fixed_file_slots) != URING_MAX_FIXED_FILES:
                self._fixed_file_slots.resize(URING_MAX_FIXED_FILES, Int32(-1))
            if self.wakeup_efd < 0:
                self.wakeup_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)
                if self.wakeup_efd >= 0:
                    self._doorbell_ctx.wakeup_efd = self.wakeup_efd

    def init_synthetic_plan(
        mut self, version: LinuxKernelVersion = LinuxKernelVersion(6, 12, 0)
    ) raises IoError:
        """Initializes offline probe plan and synthetic submission mode without `io_uring_setup`.

        Intended for pure state-machine unit tests that must run identically on
        macOS, Linux bare metal, and Linux seccomp containers where `io_uring_setup`
        returns `EPERM`.
        """
        self.plan = build_uring_probe_plan(
            version, self.config, self.ring_profile
        )
        self._synthetic_mode = True
        self._init_attempted = True
        self._last_init_err = IoError.OK
        self.initialized = True

    @inline(.always)
    def ensure_shard_initialized(mut self):
        """Lazily initializes the kernel `io_uring` on the executing shard thread.
        """
        if (
            not self.initialized
            and self._auto_init_shard
            and not self._init_attempted
        ):
            self._ensure_shard_initialized_slow()

    @inline(.never)
    def _ensure_shard_initialized_slow(mut self):
        self._init_attempted = True
        try:
            self.init_for_shard(self.shard_id, self.cpu_id)
        except err:
            self._last_init_err = err

    def unregister_ring_fd_for_thread(mut self):
        """Unregisters per-thread `IORING_REGISTER_RING_FDS` slot before worker exit.
        """
        comptime if CompilationTarget.is_linux():
            if self.registered_ring_idx >= 0 and self.ring_fd >= 0:
                var upd = io_uring_rsrc_update(
                    UInt32(self.registered_ring_idx), UInt32(0), UInt64(0)
                )
                var upd_ptr = Pointer(to=upd).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(upd_ptr)
                _ = io_uring_register(
                    self.ring_fd,
                    IORING_UNREGISTER_RING_FDS,
                    upd_ptr.unsafe_bitcast[NoneType](),
                    1,
                )
                _uring_pin_ptr(upd_ptr)
                _ = upd
                self.registered_ring_idx = -1

    def init_for_shard(
        mut self, shard_id: Int, cpu_id: Int = -1
    ) raises IoError:
        """Pins thread affinity and initializes thread-local `io_uring` on Linux.

        Idempotent if already initialized. Enforces the Linux 5.15 floor
        (`IoError.NOT_SUPPORTED`) and LD-3 loud-fail gate
        (`IoError.EPOLL_FALLBACK_REQUIRED` unless explicit opt-in).
        """
        self.shard_id = shard_id
        self.cpu_id = cpu_id
        if self.initialized:
            return

        comptime if CompilationTarget.is_linux():
            _ignore_sigpipe_uring_once()
            if cpu_id >= 0:
                _ = set_current_thread_affinity(cpu_id)

            var ver = LinuxKernelVersion.detect()
            var plan = build_uring_probe_plan(
                ver, self.config, self.ring_profile
            )

            var params: io_uring_params
            var fd: c_int
            while True:
                params = io_uring_params()
                params.flags = plan.setup_flags
                params.cq_entries = self.config.cq_entries
                if plan.use_sqpoll and cpu_id >= 0:
                    params.flags |= IORING_SETUP_SQ_AFF
                    params.sq_thread_cpu = UInt32(cpu_id)
                    params.sq_thread_idle = 1000

                var params_ptr = Pointer(to=params).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(params_ptr)
                fd = io_uring_setup(self.config.sq_entries, params_ptr)
                _uring_pin_ptr(params_ptr)
                if fd >= 0:
                    break
                var err = IoError.from_errno(errno_val())
                if err == IoError.INVAL and step_down_tier(
                    plan, self.config, self.ring_profile
                ):
                    continue
                if (
                    err == IoError.PERM
                    or err == IoError.NOSYS
                    or err == IoError.OPNOTSUPP
                ):
                    self._last_init_err = IoError.EPOLL_FALLBACK_REQUIRED
                    raise IoError.EPOLL_FALLBACK_REQUIRED
                self._last_init_err = err
                raise err

            self.ring_fd = fd

            # Dynamic IORING_REGISTER_PROBE
            var probe = io_uring_probe_64()
            var probe_ptr = Pointer(to=probe).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(probe_ptr)
            var probe_rc = io_uring_register(
                self.ring_fd,
                IORING_REGISTER_PROBE,
                probe_ptr.unsafe_bitcast[NoneType](),
                64,
            )
            _uring_pin_ptr(probe_ptr)
            if probe_rc == 0:
                refine_plan_with_probe(plan, probe, params)

            self.plan = plan^

            # Map SQ / CQ rings and SQEs
            var map_err = self._mmap_rings(params)
            if map_err != IoError.OK:
                self._last_init_err = map_err
                self.shutdown_cleanup()
                raise map_err

            # Register ring fd for faster io_uring_enter (IORING_REGISTER_RING_FDS)
            if self.plan.use_registered_ring_fd:
                var upd = io_uring_rsrc_update(
                    ~UInt32(0), UInt32(0), UInt64(self.ring_fd)
                )
                var upd_ptr = Pointer(to=upd).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(upd_ptr)
                var reg_rc = io_uring_register(
                    self.ring_fd,
                    IORING_REGISTER_RING_FDS,
                    upd_ptr.unsafe_bitcast[NoneType](),
                    1,
                )
                _uring_pin_ptr(upd_ptr)
                if reg_rc == 1:
                    self.registered_ring_idx = Int32(upd.offset)
                _ = upd

            # Sparse fixed-file table (IORING_REGISTER_FILES2)
            if self.plan.use_fixed_files_sparse:
                _ = self.register_sparse_files(UInt32(URING_MAX_FIXED_FILES))

            # Registered incremental/whole buffer ring
            if self.plan.use_pbuf_ring:
                _ = self.pbuf_pool.register_on_ring(
                    self.ring_fd, self.plan.use_pbuf_ring_inc
                )

            # Optional NAPI busy polling (>= 6.8)
            if self.plan.use_napi:
                var napi = io_uring_napi()
                napi.busy_poll_to = 50
                napi.prefer_busy_poll = 1
                napi.opcode = IORING_NAPI_REGISTER_OP_ADD
                var napi_ptr = Pointer(to=napi).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(napi_ptr)
                if (
                    io_uring_register(
                        self.ring_fd,
                        IORING_REGISTER_NAPI,
                        napi_ptr.unsafe_bitcast[NoneType](),
                        1,
                    )
                    == 0
                ):
                    self._napi_registered = True
                _uring_pin_ptr(napi_ptr)
                _ = napi

            # Wakeup eventfd for inbound cross-thread DoorbellHandle via IORING_OP_POLL_ADD
            # (never IORING_REGISTER_EVENTFD, which is outbound-only and causes feedback loops).
            if self.wakeup_efd < 0:
                self.wakeup_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)
            if self.wakeup_efd >= 0:
                self._doorbell_ctx.wakeup_efd = self.wakeup_efd
            self._doorbell_armed = False

            self._synthetic_mode = False
            self._init_attempted = True
            self._last_init_err = IoError.OK
            self.initialized = True
        else:
            # Non-Linux host: initialize probe plan using simulated 6.12 version for policy checks
            self.plan = build_uring_probe_plan(
                LinuxKernelVersion(6, 12, 0), self.config, self.ring_profile
            )
            self._synthetic_mode = True
            self._init_attempted = True
            self._last_init_err = IoError.OK
            self.initialized = True

    def _mmap_rings(mut self, params: io_uring_params) -> IoError:
        comptime if CompilationTarget.is_linux():
            var sqe_stride = size_of[
                io_uring_sqe128
            ]() if self.plan.use_sqe128 else size_of[io_uring_sqe]()
            var cqe_stride = size_of[
                io_uring_cqe32
            ]() if self.plan.use_cqe32 else size_of[io_uring_cqe]()
            var use_sq_array = (params.flags & IORING_SETUP_NO_SQARRAY) == 0
            var sq_sz = (
                Int(params.sq_off.array)
                + Int(params.sq_entries) * 4 if use_sq_array else 4096
            )
            var cq_sz = (
                Int(params.cq_off.cqes) + Int(params.cq_entries) * cqe_stride
            )
            var single = (params.features & IORING_FEAT_SINGLE_MMAP) != 0
            if single and cq_sz > sq_sz:
                sq_sz = cq_sz

            var sq_opt = mmap(
                None,
                sq_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                self.ring_fd,
                IORING_OFF_SQ_RING,
            )
            guard case .some(sq_ptr) = sq_opt else:
                return IoError.from_errno(errno_val())

            self._sq_ring_ptr = sq_ptr
            self._sq_ring_size = sq_sz
            self._single_mmap = single

            if single:
                self._cq_ring_ptr = sq_ptr
                self._cq_ring_size = sq_sz
            else:
                var cq_opt = mmap(
                    None,
                    cq_sz,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    self.ring_fd,
                    IORING_OFF_CQ_RING,
                )
                guard case .some(cq_ptr) = cq_opt else:
                    return IoError.from_errno(errno_val())
                self._cq_ring_ptr = cq_ptr
                self._cq_ring_size = cq_sz

            var sqes_sz = Int(params.sq_entries) * sqe_stride
            var sqes_opt = mmap(
                None,
                sqes_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                self.ring_fd,
                IORING_OFF_SQES,
            )
            guard case .some(sqes_ptr) = sqes_opt else:
                return IoError.from_errno(errno_val())
            self._sqes_ptr = sqes_ptr
            self._sqes_size = sqes_sz

            self._sq_head_off = params.sq_off.head
            self._sq_tail_off = params.sq_off.tail
            self._sq_mask = self._read_u32(sq_ptr, params.sq_off.ring_mask)
            self._sq_entries = self._read_u32(
                sq_ptr, params.sq_off.ring_entries
            )
            self._sq_flags_off = params.sq_off.flags
            self._sq_array_off = params.sq_off.array
            self._local_sq_tail = self._read_u32(sq_ptr, params.sq_off.tail)
            self._cached_sq_head = self._read_u32(sq_ptr, params.sq_off.head)
            self._sq_unsubmitted = 0
            self._sqe_stride = UInt(sqe_stride)
            self._use_sq_array = use_sq_array

            if case .some(cq_ptr) = self._cq_ring_ptr:
                self._cq_head_off = params.cq_off.head
                self._cq_tail_off = params.cq_off.tail
                self._cq_mask = self._read_u32(cq_ptr, params.cq_off.ring_mask)
                self._cq_entries = self._read_u32(
                    cq_ptr, params.cq_off.ring_entries
                )
                self._cq_cqes_off = params.cq_off.cqes
                self._cqe_stride = UInt(cqe_stride)

            return IoError.OK
        else:
            return IoError.OK

    @inline(.always)
    def _read_u32(
        self, base: MutOpaquePointer[MutUnsafeUntrackedOrigin], byte_off: UInt32
    ) -> UInt32:
        var addr = Int(UInt(Int(base)) + UInt(byte_off))
        return MutPointer[UInt32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=addr
        )[]

    @inline(.always)
    def _atomic_u32(
        self, base: MutOpaquePointer[MutUnsafeUntrackedOrigin], byte_off: UInt32
    ) -> MutPointer[Atomic[UInt32], MutUnsafeUntrackedOrigin]:
        var addr = Int(UInt(Int(base)) + UInt(byte_off))
        return MutPointer[Atomic[UInt32], MutUnsafeUntrackedOrigin](
            unsafe_from_address=addr
        )

    # ===-------------------------------------------------------------------===#
    # Sparse Fixed-File Registration & Slot Allocation
    # ===-------------------------------------------------------------------===#

    def register_sparse_files(mut self, capacity: UInt32) -> IoError:
        """Registers a sparse fixed-file table (`IORING_REGISTER_FILES2`)."""
        var cap = Int(capacity) if capacity > 0 else 64
        if cap > URING_MAX_FIXED_FILES:
            cap = URING_MAX_FIXED_FILES
        if len(self._fixed_file_slots) != cap:
            self._fixed_file_slots.resize(cap, Int32(-1))
        for i in range(cap):
            self._fixed_file_slots[i] = Int32(-1)
        self._fd_to_fixed_slot.clear()
        self._fixed_active_count = 0
        self._next_fixed_slot = 0

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode and self.ring_fd < 0:
                self._fixed_files_registered = True
                return IoError.OK
            if self.ring_fd < 0:
                self._fixed_files_registered = False
                return IoError.BADF
            if self._fixed_files_registered:
                _ = io_uring_register(
                    self.ring_fd, IORING_UNREGISTER_FILES, None, 0
                )
                self._fixed_files_registered = False
            var reg = io_uring_rsrc_register(
                UInt32(cap),
                IORING_RSRC_REGISTER_SPARSE,
                UInt64(0),
                UInt64(0),
                UInt64(0),
            )
            var reg_ptr = Pointer(to=reg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(reg_ptr)
            var rc = io_uring_register(
                self.ring_fd,
                IORING_REGISTER_FILES2,
                reg_ptr.unsafe_bitcast[NoneType](),
                UInt32(size_of[io_uring_rsrc_register]()),
            )
            _uring_pin_ptr(reg_ptr)
            _ = reg
            if rc < 0:
                return IoError.from_errno(errno_val())
            self._fixed_files_registered = True
            return IoError.OK
        else:
            self._fixed_files_registered = True
            return IoError.OK

    def register_fixed_fd(mut self, raw_fd: Int32) -> Int32:
        """Inserts `raw_fd` into the sparse fixed-file table, returning its slot index.

        Verifies `IORING_REGISTER_FILES_UPDATE2` succeeds on Linux before updating
        userspace slot tables so failed registrations never corrupt state.
        """
        if raw_fd < 0 or not self._fixed_files_registered:
            return -1
        var existing = self.lookup_fixed_slot(raw_fd)
        if existing >= 0:
            return existing
        var n = len(self._fixed_file_slots)
        for step in range(n):
            var idx = (self._next_fixed_slot + step) % n
            if self._fixed_file_slots[idx] < 0:
                comptime if CompilationTarget.is_linux():
                    if self.ring_fd >= 0:
                        var fd_val = raw_fd
                        var fd_ptr = Pointer(to=fd_val).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                        var upd = io_uring_rsrc_update2(
                            UInt32(idx),
                            UInt32(0),
                            UInt64(Int(fd_ptr)),
                            UInt64(0),
                            UInt32(1),
                            UInt32(0),
                        )
                        var upd_ptr = Pointer(to=upd).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                        _uring_pin_ptr(fd_ptr)
                        _uring_pin_ptr(upd_ptr)
                        var rc = io_uring_register(
                            self.ring_fd,
                            IORING_REGISTER_FILES_UPDATE2,
                            upd_ptr.unsafe_bitcast[NoneType](),
                            UInt32(size_of[io_uring_rsrc_update2]()),
                        )
                        _uring_pin_ptr(upd_ptr)
                        _uring_pin_ptr(fd_ptr)
                        _ = upd
                        _ = fd_val
                        if rc < 0:
                            return -1
                self._fixed_file_slots[idx] = raw_fd
                self._next_fixed_slot = (idx + 1) % n
                var fidx = Int(raw_fd)
                if fidx >= len(self._fd_to_fixed_slot):
                    var new_len = len(self._fd_to_fixed_slot) * 2
                    if new_len < 256:
                        new_len = 256
                    while new_len <= fidx:
                        new_len *= 2
                    self._fd_to_fixed_slot.resize(new_len, Int32(-1))
                if self._fd_to_fixed_slot[fidx] < 0:
                    self._fixed_active_count += 1
                self._fd_to_fixed_slot[fidx] = Int32(idx)
                return Int32(idx)
        return -1

    def release_fixed_slot(mut self, slot: Int32):
        var idx = Int(slot)
        if idx >= 0 and idx < len(self._fixed_file_slots):
            var old_fd = self._fixed_file_slots[idx]
            if old_fd >= 0:
                comptime if CompilationTarget.is_linux():
                    if self._fixed_files_registered and self.ring_fd >= 0:
                        var empty_fd: Int32 = -1
                        var empty_ptr = Pointer(to=empty_fd).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                        var upd = io_uring_rsrc_update2(
                            UInt32(idx),
                            UInt32(0),
                            UInt64(Int(empty_ptr)),
                            UInt64(0),
                            UInt32(1),
                            UInt32(0),
                        )
                        var upd_ptr = Pointer(to=upd).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                        _uring_pin_ptr(empty_ptr)
                        _uring_pin_ptr(upd_ptr)
                        _ = io_uring_register(
                            self.ring_fd,
                            IORING_REGISTER_FILES_UPDATE2,
                            upd_ptr.unsafe_bitcast[NoneType](),
                            UInt32(size_of[io_uring_rsrc_update2]()),
                        )
                        _uring_pin_ptr(upd_ptr)
                        _uring_pin_ptr(empty_ptr)
                        _ = upd
                        _ = empty_fd
            self._fixed_file_slots[idx] = -1
            if old_fd >= 0:
                var fidx = Int(old_fd)
                if (
                    fidx < len(self._fd_to_fixed_slot)
                    and self._fd_to_fixed_slot[fidx] == slot
                ):
                    self._fd_to_fixed_slot[fidx] = -1
                    if self._fixed_active_count > 0:
                        self._fixed_active_count -= 1

    @inline(.always)
    def lookup_fixed_slot(self, raw_fd: Int32) -> Int32:
        """Returns fixed slot if `raw_fd` is registered, else `-1` (O(1))."""
        if self._fixed_active_count == 0 or not self._fixed_files_registered:
            return -1
        var f = Int(raw_fd)
        if UInt(f) < UInt(len(self._fd_to_fixed_slot)):
            return self._fd_to_fixed_slot.unsafe_ptr().unsafe_offset(f)[]
        return -1

    # ===-------------------------------------------------------------------===#
    # Proactor Capability & Flush / Doorbell Contracts
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def caps(self) -> KernelCaps:
        return self.plan.caps.copy()

    @inline(.always)
    def should_flush_sq(self) -> Bool:
        """Returns `True` only when pending SQEs hit the batch watermark so
        `poll_and_wait` fuses submission + wait into a single `io_uring_enter`.
        """
        var half = self._sq_entries >> 1
        var thresh = half if (half > 0 and half < 64) else UInt32(64)
        return self._sq_unsubmitted >= thresh

    def flush_sq(mut self) -> Int:
        self.ensure_shard_initialized()
        var n = Int(self._sq_unsubmitted)
        if n == 0:
            return 0

        comptime if CompilationTarget.is_linux():
            if case .some(sq_ref) = self._sq_ring_ptr:
                var sq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(sq_ref)
                )
                self._atomic_u32(sq_ptr, self._sq_tail_off)[].store[
                    ordering=Ordering.release
                ](self._local_sq_tail)

                var enter_fd = (
                    self.registered_ring_idx if self.registered_ring_idx
                    >= 0 else self.ring_fd
                )
                var enter_flags: UInt32 = (
                    IORING_ENTER_REGISTERED_RING if self.registered_ring_idx
                    >= 0 else 0
                )
                var sq_flags = self._atomic_u32(
                    sq_ptr, self._sq_flags_off
                )[].load[ordering=Ordering.acquire]()
                if (
                    sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)
                ) != 0:
                    enter_flags |= IORING_ENTER_GETEVENTS

                if self.plan.use_sqpoll:
                    if (sq_flags & IORING_SQ_NEED_WAKEUP) != 0 or (
                        enter_flags & IORING_ENTER_GETEVENTS
                    ) != 0:
                        if (sq_flags & IORING_SQ_NEED_WAKEUP) != 0:
                            enter_flags |= IORING_ENTER_SQ_WAKEUP
                        _ = io_uring_enter(
                            enter_fd,
                            UInt32(n),
                            0,
                            enter_flags,
                            None,
                            0,
                        )
                        self.io_uring_enter_syscalls += 1
                else:
                    _ = io_uring_enter(
                        enter_fd, UInt32(n), 0, enter_flags, None, 0
                    )
                    self.io_uring_enter_syscalls += 1
        self._sq_unsubmitted = 0
        return n

    def make_doorbell(
        mut self,
        park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ) -> DoorbellHandle:
        comptime if CompilationTarget.is_linux():
            if self.wakeup_efd < 0:
                self.wakeup_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)
                if self.wakeup_efd >= 0:
                    self._doorbell_ctx.wakeup_efd = self.wakeup_efd
        var dh = DoorbellHandle(
            park_state,
            _uring_doorbell_wake,
            Pointer(to=self._doorbell_ctx)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
        )
        var mpsc_ptr = Pointer(to=self._fallback_mpsc).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._fallback_pool.set_waker(ShardWaker(mpsc_ptr, dh.copy()))
        self._fallback_doorbell_bound = True
        return dh^

    def _ensure_fallback_waker(mut self):
        self.ensure_shard_initialized()
        if not self._fallback_doorbell_bound:
            comptime if CompilationTarget.is_linux():
                if self.wakeup_efd < 0:
                    self.wakeup_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)
                    if self.wakeup_efd >= 0:
                        self._doorbell_ctx.wakeup_efd = self.wakeup_efd
            var park_ptr = Pointer(
                to=self._fallback_local_park
            ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            var dctx_ptr = (
                Pointer(to=self._doorbell_ctx)
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                .unsafe_bitcast[NoneType]()
            )
            var dh = DoorbellHandle(park_ptr, _uring_doorbell_wake, dctx_ptr)
            var mpsc_ptr = Pointer(to=self._fallback_mpsc).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._fallback_pool.set_waker(ShardWaker(mpsc_ptr, dh^))

    @inline(.always)
    def _drain_fallback_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        if not self._fallback_pool.is_started():
            return 0
        var dispatched = 0
        while dispatched < max_events:
            var res = self._fallback_mpsc.try_pop()
            if res.is_item():
                var node_ptr = res.take_item()
                var op = IntrusiveOpHeader.from_mpsc_node_ptr(node_ptr)
                op[].next = None
                run_or_defer(worker, op, op[].res, op[].flags)
                dispatched += 1
            else:
                break
        return dispatched

    def _ensure_doorbell_armed(mut self):
        """Arms a single-shot `IORING_OP_POLL_ADD(POLLIN)` SQE on `wakeup_efd`.
        """
        comptime if CompilationTarget.is_linux():
            if self._doorbell_armed or self.ring_fd < 0 or self.wakeup_efd < 0:
                return
            if case .some(sqe) = self._acquire_sqe():
                sqe[].opcode = IORING_OP_POLL_ADD
                sqe[].fd = self.wakeup_efd
                sqe[].op_flags = IORING_POLLIN
                sqe[].len = UInt32(0)
                sqe[].user_data = URING_DOORBELL_USER_DATA
                self._doorbell_armed = True

    # ===-------------------------------------------------------------------===#
    # SQE Acquisition & MSG_RING Cross-Ring Doorbell
    # ===-------------------------------------------------------------------===#

    @inline(.never)
    def _acquire_sqe_flush_slow(
        mut self, sq_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ) -> Bool:
        """Cold SQ-full path: refreshes cached `sq_head`, flushes if still full.
        """
        comptime if CompilationTarget.is_linux():
            var head = self._atomic_u32(sq_ptr, self._sq_head_off)[].load[
                ordering=Ordering.acquire
            ]()
            self._cached_sq_head = head
            if (self._local_sq_tail - head) < self._sq_entries:
                return True
            _ = self.flush_sq()
            head = self._atomic_u32(sq_ptr, self._sq_head_off)[].load[
                ordering=Ordering.acquire
            ]()
            self._cached_sq_head = head
            if (self._local_sq_tail - head) < self._sq_entries:
                return True
            if self.plan.use_sqpoll and self.ring_fd >= 0:
                var enter_fd = (
                    self.registered_ring_idx if self.registered_ring_idx
                    >= 0 else self.ring_fd
                )
                var enter_flags: UInt32 = (
                    IORING_ENTER_SQ_WAIT | IORING_ENTER_SQ_WAKEUP
                )
                if self.registered_ring_idx >= 0:
                    enter_flags |= IORING_ENTER_REGISTERED_RING
                _ = io_uring_enter(enter_fd, 0, 0, enter_flags, None, 0)
                self.io_uring_enter_syscalls += 1
                head = self._atomic_u32(sq_ptr, self._sq_head_off)[].load[
                    ordering=Ordering.acquire
                ]()
                self._cached_sq_head = head
                return (self._local_sq_tail - head) < self._sq_entries
            return False
        else:
            return False

    @inline(.never)
    def _fail_submit_sq_full(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Fails a submission cleanly without leaking `_inflight_ops` or hanging.
        """
        var err_code: Int32
        if self._last_init_err != IoError.OK:
            err_code = self._last_init_err.code
        elif self.ring_fd >= 0:
            err_code = IoError.RING_FULL.code
        else:
            err_code = IoError.BADF.code
        run_or_defer(worker, op, err_code, UInt32(0))

    @inline(.always)
    def _acquire_sqe(
        mut self,
    ) -> Optional[MutPointer[io_uring_sqe, MutUnsafeUntrackedOrigin]]:
        self.ensure_shard_initialized()
        comptime if CompilationTarget.is_linux():
            guard case .some(sq_ref) = self._sq_ring_ptr else:
                return None
            guard case .some(sqes_ref) = self._sqes_ptr else:
                return None
            var sq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(sq_ref)
            )
            var sqes_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(sqes_ref)
            )

            var tail = self._local_sq_tail
            if (tail - self._cached_sq_head) >= self._sq_entries:
                if not self._acquire_sqe_flush_slow(sq_ptr):
                    return None
                tail = self._local_sq_tail

            var idx = tail & self._sq_mask
            var sqe_addr = Int(
                UInt(Int(sqes_ptr)) + UInt(idx) * self._sqe_stride
            )
            var sqe_ptr = uring_zero_sqe_slot(sqe_addr, self._sqe_stride)

            if self._use_sq_array:
                var arr_addr = Int(
                    UInt(Int(sq_ptr))
                    + UInt(self._sq_array_off)
                    + UInt(idx) * UInt(4)
                )
                MutPointer[UInt32, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=arr_addr
                )[] = idx

            self._local_sq_tail = tail + 1
            self._sq_unsubmitted += 1
            return sqe_ptr
        else:
            return None

    def submit_msg_ring_wake(
        mut self,
        target_ring_fd: Int32,
        user_data: UInt64 = URING_DOORBELL_USER_DATA,
        res_val: UInt32 = 0,
    ) -> Bool:
        """Enqueues an `IORING_OP_MSG_RING` doorbell message to `target_ring_fd`.
        """
        if not self.plan.use_msg_ring:
            return False
        if case .some(sqe) = self._acquire_sqe():
            sqe[].opcode = IORING_OP_MSG_RING
            sqe[].fd = target_ring_fd
            sqe[].len = res_val
            sqe[].off = user_data
            sqe[].op_flags = IORING_MSG_DATA
            sqe[].user_data = URING_DOORBELL_USER_DATA
            return True
        return False

    # ===-------------------------------------------------------------------===#
    # Proactor Submission Methods
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        """Submits a single-shot `IORING_OP_ACCEPT` returning a normal non-blocking OS FD.

        Single-shot `AcceptOp` / `WaitNode` callers destroy `op` on the first CQE,
        so `Proactor.submit_accept_multi` MUST NOT arm `IORING_ACCEPT_MULTISHOT`
        or `ACCEPT_DIRECT` (`IORING_FILE_INDEX_ALLOC`) against stack-pinned ops.
        Persistent multishot callers should use `submit_accept_multishot_persistent`.
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_ACCEPT
                var fixed_slot = self.lookup_fixed_slot(listen_fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = listen_fd
                sqe[].op_flags = IORING_SOCK_NONBLOCK | IORING_SOCK_CLOEXEC
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_accept_multishot_persistent(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
        direct_fixed: Bool = False,
    ):
        """Opt-in multishot `IORING_OP_ACCEPT` returning normal OS FDs for persistent ops.

        Rejects `direct_fixed=True` with `IoError.NOT_SUPPORTED` so ring-local
        fixed-file slot indices (`DirectFixedFd`) can never be confused with OS
        FDs expected by `TcpStream` / `lookup_fixed_slot`. Callers explicitly
        handling `DirectFixedFd` indices must use `submit_accept_multishot_direct`.
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.ACCEPT
        if direct_fixed:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, UInt32(0))
            return
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_accept_multishot(
                    sqe[],
                    listen_fd,
                    fixed_slot=self.lookup_fixed_slot(listen_fd),
                    use_multishot=self.plan.use_multishot_accept,
                    direct_fixed=False,
                    user_data=UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_accept_multishot_direct(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        """Opt-in direct multishot `IORING_OP_ACCEPT` yielding `DirectFixedFd` slot indices.

        Fails with `IoError.NOT_SUPPORTED` unless sparse fixed files are
        configured and registered on this ring (never silently falls back to OS
        FDs where callers expect `DirectFixedFd(res)` indices).
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.ACCEPT
        if not (
            self.plan.use_fixed_files_sparse and self._fixed_files_registered
        ):
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, UInt32(0))
            return
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_accept_multishot(
                    sqe[],
                    listen_fd,
                    fixed_slot=self.lookup_fixed_slot(listen_fd),
                    use_multishot=self.plan.use_multishot_accept,
                    direct_fixed=True,
                    user_data=UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV
        if len < 0:
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_RECV
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        """Submits a single-shot `IORING_OP_RECV` with `IOSQE_BUFFER_SELECT`.

        Single-shot `RecvBufferedOp` / `WaitNode` callers destroy `op` on the
        first CQE, so `Proactor.submit_recv_buffered` MUST NOT arm
        `IORING_RECV_MULTISHOT` against stack-pinned ops. Persistent multishot
        callers should use `submit_recv_multishot_persistent`.
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        op[]._pad &= ~_URING_OP_BUNDLE_FLAG

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                var fixed_slot = self.lookup_fixed_slot(fd)
                uring_prep_recv_buffered(
                    sqe[],
                    fd,
                    bgid,
                    UInt32(_clamp_uring_io_len(self.pbuf_pool.buf_size)),
                    fixed_slot,
                    False,
                    UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_recv_multishot_persistent(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        """Opt-in multishot `IORING_OP_RECV` strictly for persistent (non-stack-shot) ops.
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        op[]._pad &= ~_URING_OP_BUNDLE_FLAG

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_RECV
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].flags |= IOSQE_BUFFER_SELECT
                sqe[].buf_index = bgid
                sqe[].addr = UInt64(0)
                if self.plan.use_multishot_recv:
                    sqe[].ioprio = UInt16(IORING_RECV_MULTISHOT)
                    sqe[].len = UInt32(0)
                else:
                    sqe[].len = UInt32(
                        _clamp_uring_io_len(self.pbuf_pool.buf_size)
                    )
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_recv_bundle_persistent(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
        max_len: Int = 0,
        multishot: Bool = True,
    ):
        """Opt-in multi-buffer `IORING_RECVSEND_BUNDLE` receive for bundle-aware
        callers harvesting slices via `for_each_bundle_slice`."""
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        op[]._pad |= _URING_OP_BUNDLE_FLAG

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                var fixed_slot = self.lookup_fixed_slot(fd)
                var req_len = UInt32(
                    _clamp_uring_io_len(max_len)
                ) if max_len > 0 else (
                    UInt32(0) if (multishot and self.plan.use_multishot_recv)
                    or self.should_use_recvsend_bundle() else UInt32(
                        _clamp_uring_io_len(self.pbuf_pool.buf_size)
                    )
                )
                uring_prep_recv_buffered(
                    sqe[],
                    fd,
                    bgid,
                    req_len,
                    fixed_slot,
                    self.should_use_recvsend_bundle(),
                    UInt64(Int(op)),
                )
                if multishot and self.plan.use_multishot_recv:
                    sqe[].ioprio |= UInt16(IORING_RECV_MULTISHOT)
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def should_use_recvsend_bundle(self) -> Bool:
        """Returns `True` when Linux 6.10+ `IORING_RECVSEND_BUNDLE` is probed and
        the provided buffer ring is registered."""
        return (
            self.plan.use_recvsend_bundle
            and self.pbuf_pool.registered_on_kernel
        )

    @inline(.always)
    def sock_nonempty_hints(self) -> Int:
        return self._sock_nonempty_hints

    @inline(.always)
    def sock_nonempty_rearm_hints(self) -> Int:
        return self._sock_nonempty_rearm_hints

    def should_use_send_zc(self, length: Int) -> Bool:
        """Adaptive zero-copy threshold policy (`>= 3072` B by default)."""
        return self.plan.use_send_zc and length >= self.config.send_zc_threshold

    @inline(.always)
    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        if len < 0:
            op[].op_kind = OpKind.SEND
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        var use_zc = self.should_use_send_zc(clamped_len)
        op[].op_kind = OpKind.SEND_ZC if use_zc else OpKind.SEND
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                if use_zc:
                    self._send_zc_count += 1
                else:
                    self._send_copy_count += 1
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                if use_zc:
                    self._send_zc_count += 1
                else:
                    self._send_copy_count += 1
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_SEND_ZC if use_zc else IORING_OP_SEND
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].op_flags = UInt32(MSG_NOSIGNAL)
                if use_zc and self.plan.kernel_version.is_at_least(6, 2):
                    sqe[].ioprio = UInt16(IORING_SEND_ZC_REPORT_USAGE)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            if use_zc:
                self._send_zc_count += 1
            else:
                self._send_copy_count += 1
            self._inflight_ops += 1

    @inline(.always)
    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_CONNECT
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].addr = UInt64(Int(addr_ptr))
                sqe[].off = UInt64(addr_len)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.READ_AT
        if len < 0:
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_READ
                sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].off = UInt64(offset)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.WRITE_AT
        if len < 0:
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_WRITE
                sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].off = UInt64(offset)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.FSYNC
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_FSYNC
                sqe[].fd = fd
                sqe[].op_flags = uring_fsync_op_flags(full_sync)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.CLOSE
        op[].state = OpStateCode.SUBMITTED
        var fixed_slot = self.lookup_fixed_slot(fd)
        if fixed_slot >= 0:
            # Synchronously clear kernel fixed slot via FILES_UPDATE2(-1) before
            # releasing the userspace slot (prevents ABA) and close the real OS fd.
            self.release_fixed_slot(fixed_slot)

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_CLOSE
                sqe[].fd = fd
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits `IORING_OP_RECVMSG` for event-driven datagram receive."""
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV_FROM
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_RECVMSG
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].addr = UInt64(Int(msg))
                sqe[].len = UInt32(1)
                sqe[].op_flags = UInt32(0)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits `IORING_OP_SENDMSG` (`MSG_NOSIGNAL`) for event-driven datagram send.
        """
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.SEND_TO
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_SENDMSG
                var fixed_slot = self.lookup_fixed_slot(fd)
                if fixed_slot >= 0:
                    sqe[].fd = fixed_slot
                    sqe[].flags |= IOSQE_FIXED_FILE
                else:
                    sqe[].fd = fd
                sqe[].addr = UInt64(Int(msg))
                sqe[].len = UInt32(1)
                sqe[].op_flags = UInt32(MSG_NOSIGNAL)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        """Submits `IORING_OP_READ` with `off = -1` (current pipe position)."""
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.RECV
        if len < 0:
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_READ
                sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].off = ~UInt64(0)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    @inline(.always)
    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        """Submits `IORING_OP_WRITE` with `off = -1` (current pipe position)."""
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.SEND
        if len < 0:
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        var clamped_len = _clamp_uring_io_len(len)
        op[].state = OpStateCode.SUBMITTED

        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_WRITE
                sqe[].fd = fd
                sqe[].addr = UInt64(Int(buf))
                sqe[].len = UInt32(clamped_len)
                sqe[].off = ~UInt64(0)
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self._ensure_fallback_waker()
        self._fallback_pool.submit_blocking(op, work_fn, ctx, worker)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_openat(
                    sqe[], UInt64(Int(path_cstr)), flags, mode, UInt64(Int(op))
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        stat_buf[].has_norm = False
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                var stx_addr = UInt64(Int(Pointer(to=stat_buf[].statx)))
                uring_prep_statx(
                    sqe[],
                    UInt64(Int(path_cstr)),
                    stx_addr,
                    follow_symlinks,
                    UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_openat_dirfd(
                    sqe[],
                    dirfd,
                    UInt64(Int(path_cstr)),
                    flags,
                    mode,
                    UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        stat_buf[].has_norm = False
        stat_buf[]._empty_path = UInt8(0)
        comptime if CompilationTarget.is_linux():
            if fd < 0:
                run_or_defer(worker, op, IoError.BADF.code, UInt32(0))
                return
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                var stx_addr = UInt64(Int(Pointer(to=stat_buf[].statx)))
                var empty_addr = UInt64(Int(Pointer(to=stat_buf[]._empty_path)))
                uring_prep_fstatx(
                    sqe[], fd, empty_addr, stx_addr, UInt64(Int(op))
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_poll_fd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if fd < 0:
                run_or_defer(worker, op, IoError.BADF.code, UInt32(0))
                return
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                sqe[].opcode = IORING_OP_POLL_ADD
                sqe[].fd = fd
                sqe[].op_flags = UInt32(UInt16(events))
                sqe[].user_data = UInt64(Int(op))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, UInt32(0))

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_mkdirat(
                    sqe[], UInt64(Int(path_cstr)), mode, UInt64(Int(op))
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self.submit_unlinkat_dirfd(
            op, AT_FDCWD_LINUX, path_cstr, is_dir, worker
        )

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_unlinkat_dirfd(
                    sqe[],
                    dirfd,
                    UInt64(Int(path_cstr)),
                    is_dir,
                    UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_renameat(
                    sqe[],
                    UInt64(Int(src_cstr)),
                    UInt64(Int(dst_cstr)),
                    UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        if not self.plan.use_ftruncate:
            self._ensure_fallback_waker()
            self._fallback_pool.submit_ftruncate(op, fd, size, worker)
            return
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_ftruncate(sqe[], fd, size, UInt64(Int(op)))
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        if iovcnt < 0:
            op[].op_kind = OpKind.SEND
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._send_copy_count += 1
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._send_copy_count += 1
                self._inflight_ops += 1
                uring_prep_writev(
                    sqe[],
                    fd,
                    iov,
                    iovcnt,
                    fixed_slot=self.lookup_fixed_slot(fd),
                    user_data=UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._send_copy_count += 1
            self._inflight_ops += 1

    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        if iovcnt < 0:
            op[].op_kind = OpKind.RECV
            run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
            return
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                uring_prep_readv(
                    sqe[],
                    fd,
                    iov,
                    iovcnt,
                    fixed_slot=self.lookup_fixed_slot(fd),
                    user_data=UInt64(Int(op)),
                )
            else:
                self._fail_submit_sq_full(op, worker)
        else:
            self._inflight_ops += 1

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        self.ensure_shard_initialized()
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if pid <= 0:
                run_or_defer(worker, op, IoError.INVAL.code, UInt32(0))
                return
            if self._synthetic_mode:
                self._inflight_ops += 1
                return
            var pfd = pidfd_open(pid, UInt32(0))
            if pfd < 0:
                var err = IoError.from_errno(errno_val())
                if err.code == Int32(-3):  # ESRCH: child already exited
                    run_or_defer(worker, op, Int32(0), UInt32(0))
                else:
                    run_or_defer(worker, op, err.code, UInt32(0))
                return
            if case .some(sqe) = self._acquire_sqe():
                self._inflight_ops += 1
                self._proc_waiters.append(_UringProcWaiter(Int(op), pfd))
                sqe[].opcode = IORING_OP_POLL_ADD
                sqe[].fd = pfd
                sqe[].op_flags = IORING_POLLIN
                sqe[].user_data = UInt64(Int(op))
            else:
                _ = close(pfd)
                self._fail_submit_sq_full(op, worker)
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, UInt32(0))

    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        """Submits `IORING_OP_ASYNC_CANCEL` tagged with `CANCEL_TAG_BIT` (2-CQE rule).
        """
        if (
            target_op[].state == OpStateCode.DONE
            or target_op[].state == OpStateCode.INIT
        ):
            return
        target_op[].state = OpStateCode.CANCEL_PENDING
        if case .some(sqe) = self._acquire_sqe():
            sqe[].opcode = IORING_OP_ASYNC_CANCEL
            sqe[].addr = UInt64(Int(target_op))
            sqe[].user_data = UInt64(Int(target_op)) | CANCEL_TAG_BIT

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        return self.pbuf_pool.retain_buf(bid)

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        """Returns a `BufLease` slice to `pbuf_pool`; recycles iff `active==0 and kernel_done`.
        """
        self.pbuf_pool.recycle_buf(bid)

    @inline(.always)
    def take_lease_from_cqe(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) -> Optional[BufLease]:
        if res <= 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            return None
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        var resolved = self.pbuf_pool.resolve_cqe_slice(bid, Int(res), flags)
        return BufLease(
            bgid,
            bid,
            resolved[0],
            resolved[1],
            flags & _URING_SLICE_CLEAR_MASK,
        )

    @inline(.always)
    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        if res < 0:
            raise IoError(res)
        if res == 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            raise IoError.EOF
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        var resolved = self.pbuf_pool.resolve_cqe_slice(bid, Int(res), flags)
        return BufLease(
            bgid,
            bid,
            resolved[0],
            resolved[1],
            flags & _URING_SLICE_CLEAR_MASK,
        )

    @inline(.always)
    def make_bundle_lease(
        self, bgid: UInt16, slice: UringBundleSlice, flags: UInt32
    ) -> BufLease:
        """Materializes a linear `BufLease` for a `UringBundleSlice` resolved by
        `pbuf_pool.resolve_bundle_cqe`."""
        return BufLease(
            bgid,
            slice.bid,
            self.pbuf_pool.buf_ptr_at(slice.bid, Int(slice.offset)),
            Int(slice.length),
            flags & _URING_SLICE_CLEAR_MASK,
        )

    def for_each_bundle_slice[
        F: def(Span[UInt8, MutUnsafeUntrackedOrigin], UInt32) raises -> None
    ](
        mut self, bgid: UInt16, res: Int32, flags: UInt32, handler: F
    ) raises -> Int:
        """Zero-allocation multi-buffer `IORING_RECVSEND_BUNDLE` CQE harvester.

        Walks every ring-order `io_uring_buf` consumed by `res` bytes starting
        at `bid = flags >> 16`, acquires a lease on every consumed `bid`, invokes
        `handler(slice_span, base_flags)` in exact arrival order, and recycles
        every consumed `bid` on both normal and `raise` exits.
        """
        if res < 0:
            raise IoError(res)
        if res == 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            raise IoError.EOF

        var cur_bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        var rem = Int(res)
        var delivered = 0
        var base_flags = flags & _URING_SLICE_CLEAR_MASK
        var slices = Array[UringBundleSlice, 64](fill=UringBundleSlice())
        var slices_ptr = slices.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        while rem > 0:
            var step = self.pbuf_pool.resolve_bundle_cqe(
                cur_bid, rem, flags, slices_ptr, 64
            )
            var count = step[0]
            var next_rem = step[1]
            if count <= 0:
                break
            var i = 0
            try:
                while i < count:
                    var s = slices_ptr.unsafe_offset(i)[]
                    var ptr = self.pbuf_pool.buf_ptr_at(s.bid, Int(s.offset))
                    var span = Span[UInt8, MutUnsafeUntrackedOrigin](
                        unsafe_ptr=ptr, length=Int(s.length)
                    )
                    handler(span, base_flags)
                    self.pbuf_pool.recycle_buf(s.bid)
                    delivered += Int(s.length)
                    i += 1
            except err:
                while i < count:
                    var rem_s = slices_ptr.unsafe_offset(i)[]
                    self.pbuf_pool.recycle_buf(rem_s.bid)
                    i += 1
                raise err
            rem = next_rem
            if rem > 0:
                cur_bid = self.pbuf_pool.peek_head_bid()

        return delivered

    @inline(.always)
    def active_lease_total(self) -> Int:
        return self.pbuf_pool.active_lease_total()

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return (
            self.pbuf_pool.active_lease_total() == 0 and self._inflight_ops == 0
        )

    def register_zcrx_ifq(
        mut self,
        if_idx: UInt32,
        if_rxq: UInt32,
        rq_entries: UInt32 = 256,
    ) -> IoError:
        """Registers Linux 6.15+ zero-copy RX interface queue (`IORING_REGISTER_ZCRX_IFQ`).
        """
        if not self.plan.use_zcrx:
            return IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_linux():
            if self.ring_fd < 0:
                return IoError.BADF
            var reg = io_uring_zcrx_ifq_reg(
                if_idx,
                if_rxq,
                rq_entries,
                UInt32(0),
                UInt64(0),
                UInt64(0),
                io_uring_zcrx_offsets(0, 0, 0, 0),
                UInt32(0),
                UInt32(0),
            )
            var reg_ptr = Pointer(to=reg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _uring_pin_ptr(reg_ptr)
            var rc = io_uring_register(
                self.ring_fd,
                IORING_REGISTER_ZCRX_IFQ,
                reg_ptr.unsafe_bitcast[NoneType](),
                1,
            )
            _uring_pin_ptr(reg_ptr)
            _ = reg
            if rc < 0:
                return IoError.from_errno(errno_val())
            self._zcrx_registered = True
            return IoError.OK
        else:
            return IoError.NOT_SUPPORTED

    @inline(.never)
    def _process_control_cqe_slow(
        mut self, user_data: UInt64, res: Int32, flags: UInt32
    ) -> Bool:
        if is_cancel_cqe_user_data(user_data):
            self._cancel_cqes_ignored += 1
        elif user_data == URING_DOORBELL_USER_DATA:
            if (flags & IORING_CQE_F_MORE) == 0:
                self._doorbell_armed = False
            _drain_uring_eventfd(self.wakeup_efd)
            if res >= 0:
                self.doorbell_wake_events += 1
        return False

    @inline(.never)
    def _process_send_zc_cqe_slow(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        prev_state: OpStateCode,
        res: Int32,
        flags: UInt32,
        mut worker: WorkerHandle,
    ) -> Bool:
        if (flags & IORING_CQE_F_MORE) != 0 and (
            flags & IORING_CQE_F_NOTIF
        ) == 0:
            apply_send_zc_cqe(op, res, flags)
            return True
        var dispatch_res = res
        if (
            flags & IORING_CQE_F_NOTIF
        ) != 0 and prev_state == OpStateCode.WAIT_NOTIF:
            dispatch_res = op[].res
        run_or_defer(worker, op, dispatch_res, flags)
        if (prev_state != OpStateCode.DONE) and self._inflight_ops > 0:
            self._inflight_ops -= 1
        return True

    @inline(.always)
    def process_cqe(
        mut self,
        user_data: UInt64,
        res: Int32,
        flags: UInt32,
        mut worker: WorkerHandle,
    ) -> Bool:
        """Processes a single CQE enforcing `CANCEL_TAG_BIT`, `PBUF_RING_INC`, and `SEND_ZC`.

        Returns `True` if a user operation callback was dispatched, `False` if
        the CQE was an internal cancel/doorbell control completion.
        """
        if (
            (user_data & CANCEL_TAG_BIT) != 0
            or user_data == 0
            or user_data >= URING_CANCEL_ANY_USER_DATA
        ):
            return self._process_control_cqe_slow(user_data, res, flags)

        var op = MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(user_data)
        )

        var op_kind = op[].op_kind
        var is_bundle_op = (
            op_kind == OpKind.RECV_BUFFERED
            and (op[]._pad & _URING_OP_BUNDLE_FLAG) != 0
        )
        var dispatch_flags = flags
        if (flags & IORING_CQE_F_BUFFER) != 0:
            var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
            if res > 0:
                if not is_bundle_op:
                    var slice_off = self.pbuf_pool.on_cqe_buffer_offset(
                        bid, flags, res
                    )
                    dispatch_flags = self.pbuf_pool.record_cqe_slice_offset(
                        slice_off, flags
                    )
            else:
                self.pbuf_pool.on_cqe_buffer_empty(bid, flags)

        var prev_state = op[].state
        if multishot_needs_rearm(op_kind, prev_state, res, flags):
            self._multishot_rearms += 1
        if (flags & IORING_CQE_F_SOCK_NONEMPTY) != 0:
            self._sock_nonempty_hints += 1
            if cqe_sock_nonempty_needs_immediate_rearm(
                op_kind, prev_state, res, flags
            ):
                self._sock_nonempty_rearm_hints += 1

        if (flags & IORING_CQE_F_NOTIF) != 0 or (
            op_kind == OpKind.SEND_ZC and (flags & IORING_CQE_F_MORE) != 0
        ):
            return self._process_send_zc_cqe_slow(
                op, prev_state, res, dispatch_flags, worker
            )

        var is_multi_active = (
            op_kind == OpKind.ACCEPT or op_kind == OpKind.RECV_BUFFERED
        ) and (flags & IORING_CQE_F_MORE) != 0

        var dispatch_res = res
        if op_kind == OpKind.POLL:
            var op_addr = Int(op)
            for i in range(len(self._proc_waiters)):
                if self._proc_waiters[i].op_addr == op_addr:
                    var pfd = self._proc_waiters[i].pidfd
                    if pfd >= 0:
                        _ = close(pfd)
                    var last = len(self._proc_waiters) - 1
                    if i != last:
                        self._proc_waiters[i] = self._proc_waiters[last].copy()
                    _ = self._proc_waiters.pop()
                    break
            if res >= 0:
                dispatch_res = 0

        if is_bundle_op and (flags & IORING_CQE_F_MORE) == 0:
            op[]._pad &= ~_URING_OP_BUNDLE_FLAG

        run_or_defer(worker, op, dispatch_res, dispatch_flags)

        # Decrement inflight count only when operation fully terminates (never
        # dereferencing `op` after `run_or_defer` in case callback freed `op`).
        if (
            not is_multi_active
            and (prev_state != OpStateCode.DONE)
            and self._inflight_ops > 0
        ):
            self._inflight_ops -= 1

        return True

    def _harvest_cq_only(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        """Zero-syscall userspace CQ ring drain."""
        if max_events <= 0:
            return 0
        comptime if CompilationTarget.is_linux():
            guard case .some(cq_ref) = self._cq_ring_ptr else:
                return 0
            var cq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(cq_ref)
            )

            var cqe_stride = self._cqe_stride
            var cq_mask = self._cq_mask
            var cqes_base = UInt(Int(cq_ptr)) + UInt(self._cq_cqes_off)
            var batch = Array[io_uring_cqe, _URING_HARVEST_BATCH_CAP](
                fill=io_uring_cqe()
            )
            var batch_ptr = batch.unsafe_ptr()
            var total = 0

            while total < max_events:
                var head = self._atomic_u32(cq_ptr, self._cq_head_off)[].load[
                    ordering=Ordering.relaxed
                ]()
                var tail = self._atomic_u32(cq_ptr, self._cq_tail_off)[].load[
                    ordering=Ordering.acquire
                ]()
                if head == tail:
                    break

                var rem = max_events - total
                var chunk_cap = (
                    rem if rem
                    < _URING_HARVEST_BATCH_CAP else _URING_HARVEST_BATCH_CAP
                )
                var n = 0
                while head != tail and n < chunk_cap:
                    var idx = head & cq_mask
                    var cqe_addr = Int(cqes_base + UInt(idx) * cqe_stride)
                    batch_ptr[unsafe_offset=n] = MutPointer[
                        io_uring_cqe, MutUnsafeUntrackedOrigin
                    ](unsafe_from_address=cqe_addr)[]
                    head += 1
                    n += 1

                # Advance cq_head BEFORE invoking any user callback (re-entrancy safe).
                self._atomic_u32(cq_ptr, self._cq_head_off)[].store[
                    ordering=Ordering.release
                ](head)

                for i in range(n):
                    var cqe = batch_ptr[unsafe_offset=i]
                    _ = self.process_cqe(
                        cqe.user_data, cqe.res, cqe.flags, worker
                    )
                total += n
                if n < chunk_cap:
                    break
            _uring_pin_ptr(
                Pointer(to=batch).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return total
        else:
            return 0

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        self.ensure_shard_initialized()
        if max_events <= 0:
            return 0
        var fb_done = self._drain_fallback_completions(max_events, worker)
        if fb_done >= max_events:
            return fb_done
        comptime if CompilationTarget.is_linux():
            # Fast path: drain ready userspace CQEs with zero syscalls.
            var total = self._harvest_cq_only(max_events - fb_done, worker)
            if total > 0:
                return fb_done + total

            # If CQ is empty, enter the kernel only when deferred task_work / CQ
            # overflow needs draining or pending SQEs exist on a busy non-parking tick.
            if case .some(sq_ref) = self._sq_ring_ptr:
                var sq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(sq_ref)
                )
                var sq_flags = self._atomic_u32(
                    sq_ptr, self._sq_flags_off
                )[].load[ordering=Ordering.acquire]()
                var needs_taskrun = (
                    sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)
                ) != 0
                var to_submit = self._sq_unsubmitted
                if (needs_taskrun or to_submit > 0) and self.ring_fd >= 0:
                    if to_submit > 0:
                        self._atomic_u32(sq_ptr, self._sq_tail_off)[].store[
                            ordering=Ordering.release
                        ](self._local_sq_tail)
                        self._sq_unsubmitted = 0
                    var need_enter = (
                        needs_taskrun
                        or not self.plan.use_sqpoll
                        or (sq_flags & IORING_SQ_NEED_WAKEUP) != 0
                    )
                    if need_enter:
                        var enter_fd = (
                            self.registered_ring_idx if self.registered_ring_idx
                            >= 0 else self.ring_fd
                        )
                        var enter_flags: UInt32 = IORING_ENTER_GETEVENTS
                        if self.registered_ring_idx >= 0:
                            enter_flags |= IORING_ENTER_REGISTERED_RING
                        if (
                            self.plan.use_sqpoll
                            and (sq_flags & IORING_SQ_NEED_WAKEUP) != 0
                        ):
                            enter_flags |= IORING_ENTER_SQ_WAKEUP
                        _ = io_uring_enter(
                            enter_fd, to_submit, 0, enter_flags, None, 0
                        )
                        self.io_uring_enter_syscalls += 1
                    return fb_done + self._harvest_cq_only(
                        max_events - fb_done, worker
                    )
            return fb_done
        else:
            return fb_done

    def _poll_and_wait_impl(
        mut self,
        timeout_ns: Optional[UInt64],
        mut worker: WorkerHandle,
        arm_doorbell: Bool,
    ) -> Int:
        self.ensure_shard_initialized()
        var fb_pre = self._drain_fallback_completions(256, worker)
        if fb_pre > 0:
            return fb_pre
        # Check userspace CQ ring first with ZERO syscalls so pending SQEs stay
        # available for the fused submit+wait `io_uring_enter` below.
        var harvested = self._harvest_cq_only(256, worker)
        if harvested > 0:
            return harvested

        comptime if CompilationTarget.is_linux():
            if self.ring_fd < 0:
                return 0

            var is_nonblocking = False
            if case .some(tmo_ns) = timeout_ns:
                if tmo_ns == UInt64(0):
                    is_nonblocking = True

            var local_park = (
                not self._fallback_doorbell_bound
                and self._fallback_pool.is_started()
                and not is_nonblocking
            )
            if local_park:
                self._fallback_local_park.store[ordering=.release](PARK_PARKED)
                fence[ordering=.sequential]()
                if self._fallback_mpsc.has_pending_nonblocking():
                    self._fallback_local_park.store[ordering=.relaxed](
                        PARK_RUNNING
                    )
                    return self._drain_fallback_completions(256, worker)

            if (
                arm_doorbell or self._fallback_pool.is_started()
            ) and not is_nonblocking:
                self._ensure_doorbell_armed()

            # Fuse pending SQE submission + GETEVENTS wait into a single `io_uring_enter`.
            var to_submit = self._sq_unsubmitted
            var sq_flags: UInt32 = 0
            if case .some(sq_ref) = self._sq_ring_ptr:
                var sq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(sq_ref)
                )
                if to_submit > 0:
                    self._atomic_u32(sq_ptr, self._sq_tail_off)[].store[
                        ordering=Ordering.release
                    ](self._local_sq_tail)
                    self._sq_unsubmitted = 0
                sq_flags = self._atomic_u32(sq_ptr, self._sq_flags_off)[].load[
                    ordering=Ordering.acquire
                ]()

            if (
                is_nonblocking
                and to_submit == 0
                and (sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW))
                == 0
            ):
                return 0

            var enter_fd = (
                self.registered_ring_idx if self.registered_ring_idx
                >= 0 else self.ring_fd
            )
            var enter_flags: UInt32 = IORING_ENTER_GETEVENTS
            if self.registered_ring_idx >= 0:
                enter_flags |= IORING_ENTER_REGISTERED_RING
            if self.plan.use_sqpoll and (sq_flags & IORING_SQ_NEED_WAKEUP) != 0:
                enter_flags |= IORING_ENTER_SQ_WAKEUP

            if is_nonblocking:
                _ = io_uring_enter(enter_fd, to_submit, 0, enter_flags, None, 0)
                self.io_uring_enter_syscalls += 1
            elif case .some(tmo_ns) = timeout_ns:
                var ts = timespec_t(
                    Int64(tmo_ns // 1_000_000_000),
                    Int64(tmo_ns % 1_000_000_000),
                )
                var ts_ptr = Pointer(to=ts).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var arg = io_uring_getevents_arg(
                    UInt64(0),
                    UInt32(0),
                    UInt32(0),
                    UInt64(Int(ts_ptr)),
                )
                var arg_ptr = Pointer(to=arg).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                enter_flags |= IORING_ENTER_EXT_ARG
                _uring_pin_ptr(ts_ptr)
                _uring_pin_ptr(arg_ptr)
                _ = io_uring_enter(
                    enter_fd,
                    to_submit,
                    1,
                    enter_flags,
                    arg_ptr.unsafe_bitcast[NoneType](),
                    size_of[io_uring_getevents_arg](),
                )
                self.io_uring_enter_syscalls += 1
                _uring_pin_ptr(arg_ptr)
                _uring_pin_ptr(ts_ptr)
                _ = arg
                _ = ts
            else:
                _ = io_uring_enter(enter_fd, to_submit, 1, enter_flags, None, 0)
                self.io_uring_enter_syscalls += 1

            var done = self._harvest_cq_only(256, worker)
            if local_park:
                self._fallback_local_park.store[ordering=.relaxed](PARK_RUNNING)
            done += self._drain_fallback_completions(256 - done, worker)
            return done
        else:
            return 0

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        return self._poll_and_wait_impl(timeout_ns, worker, arm_doorbell=True)

    def _submit_cancel_any_and_drain(mut self) -> Int:
        """Submits `IORING_ASYNC_CANCEL_ANY` and drains remaining CQEs on teardown.

        During `shutdown_cleanup` / `__deinit__` (including unwind after an
        exception), stack-pinned user `IntrusiveOpHeader`s declared after the
        proactor may already be destroyed by LIFO teardown. Draining raw CQEs
        directly without dereferencing `user_data` avoids any teardown UAF.
        """
        comptime if CompilationTarget.is_linux():
            if self.ring_fd < 0:
                return 0
            if case .some(sqe) = self._acquire_sqe():
                sqe[].opcode = IORING_OP_ASYNC_CANCEL
                sqe[].op_flags = IORING_ASYNC_CANCEL_ANY
                sqe[].user_data = URING_CANCEL_ANY_USER_DATA
                _ = self.flush_sq()

            guard case .some(cq_ref) = self._cq_ring_ptr else:
                return 0
            var cq_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(cq_ref)
            )
            var cqe_stride = self._cqe_stride
            var cq_mask = self._cq_mask
            var cqes_base = UInt(Int(cq_ptr)) + UInt(self._cq_cqes_off)

            var drained = 0
            var rounds = 0
            while self._inflight_ops > 0 and rounds < 64:
                var head = self._atomic_u32(cq_ptr, self._cq_head_off)[].load[
                    ordering=Ordering.relaxed
                ]()
                var tail = self._atomic_u32(cq_ptr, self._cq_tail_off)[].load[
                    ordering=Ordering.acquire
                ]()
                var got = 0
                while head != tail:
                    var idx = head & cq_mask
                    var cqe_addr = Int(cqes_base + UInt(idx) * cqe_stride)
                    var cqe = MutPointer[
                        io_uring_cqe, MutUnsafeUntrackedOrigin
                    ](unsafe_from_address=cqe_addr)[]
                    head += 1
                    got += 1
                    var ud = cqe.user_data
                    if (
                        (ud & CANCEL_TAG_BIT) == 0
                        and ud != 0
                        and ud < URING_CANCEL_ANY_USER_DATA
                    ):
                        if (
                            cqe.flags & IORING_CQE_F_MORE
                        ) == 0 and self._inflight_ops > 0:
                            self._inflight_ops -= 1
                if got > 0:
                    self._atomic_u32(cq_ptr, self._cq_head_off)[].store[
                        ordering=Ordering.release
                    ](head)
                    drained += got
                    if self._inflight_ops <= 0:
                        break
                    continue

                rounds += 1
                var enter_fd = (
                    self.registered_ring_idx if self.registered_ring_idx
                    >= 0 else self.ring_fd
                )
                var enter_flags: UInt32 = (
                    IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG
                )
                if self.registered_ring_idx >= 0:
                    enter_flags |= IORING_ENTER_REGISTERED_RING
                var ts = timespec_t(Int64(0), Int64(1_000_000))
                var ts_ptr = Pointer(to=ts).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var arg = io_uring_getevents_arg(
                    UInt64(0),
                    UInt32(0),
                    UInt32(0),
                    UInt64(Int(ts_ptr)),
                )
                var arg_ptr = Pointer(to=arg).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _uring_pin_ptr(ts_ptr)
                _uring_pin_ptr(arg_ptr)
                var rc = io_uring_enter(
                    enter_fd,
                    0,
                    1,
                    enter_flags,
                    arg_ptr.unsafe_bitcast[NoneType](),
                    size_of[io_uring_getevents_arg](),
                )
                _uring_pin_ptr(arg_ptr)
                _uring_pin_ptr(ts_ptr)
                _ = arg
                _ = ts
                if rc < 0:
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.EXIST or err == IoError.BADF:
                        break
            return drained
        else:
            return 0


def verify_linux_uring_proactor_abi():
    """Compile-time layout assertions for extended `io_uring` UAPI structs."""
    comptime assert size_of[io_uring_rsrc_register]() == 32
    comptime assert align_of[io_uring_rsrc_register]() == 8
    comptime assert size_of[io_uring_rsrc_update]() == 16
    comptime assert align_of[io_uring_rsrc_update]() == 8
    comptime assert size_of[io_uring_rsrc_update2]() == 32
    comptime assert align_of[io_uring_rsrc_update2]() == 8
    comptime assert size_of[utsname_linux]() == 390
    comptime assert size_of[_BufSlotMeta]() == 16
