"""Linux 5.15-6.15+ `io_uring` UAPI structs, constants, and guarded syscall wrappers."""

from std.collections import Array
from std.ffi import c_int, c_long, c_uint, external_call
from std.memory import MutOpaquePointer, MutPointer, OpaquePointer
from std.sys import CompilationTarget, align_of, size_of


# ===-----------------------------------------------------------------------===#
# Linux io_uring syscall numbers (identical on x86_64 and aarch64)
# ===-----------------------------------------------------------------------===#

comptime __NR_io_uring_setup: c_long = 425
comptime __NR_io_uring_enter: c_long = 426
comptime __NR_io_uring_register: c_long = 427

# ===-----------------------------------------------------------------------===#
# Setup flags (5.15 - 6.15+)
# ===-----------------------------------------------------------------------===#

comptime IORING_SETUP_IOPOLL: UInt32 = 1 << 0
comptime IORING_SETUP_SQPOLL: UInt32 = 1 << 1
comptime IORING_SETUP_SQ_AFF: UInt32 = 1 << 2
comptime IORING_SETUP_CQSIZE: UInt32 = 1 << 3
comptime IORING_SETUP_CLAMP: UInt32 = 1 << 4
comptime IORING_SETUP_ATTACH_WQ: UInt32 = 1 << 5
comptime IORING_SETUP_R_DISABLED: UInt32 = 1 << 6
comptime IORING_SETUP_SUBMIT_ALL: UInt32 = 1 << 7
comptime IORING_SETUP_COOP_TASKRUN: UInt32 = 1 << 8
comptime IORING_SETUP_TASKRUN_FLAG: UInt32 = 1 << 9
comptime IORING_SETUP_SQE128: UInt32 = 1 << 10
comptime IORING_SETUP_CQE32: UInt32 = 1 << 11
comptime IORING_SETUP_SINGLE_ISSUER: UInt32 = 1 << 12
comptime IORING_SETUP_DEFER_TASKRUN: UInt32 = 1 << 13
comptime IORING_SETUP_NO_MMAP: UInt32 = 1 << 14
comptime IORING_SETUP_REGISTERED_FD_ONLY: UInt32 = 1 << 15
comptime IORING_SETUP_NO_SQARRAY: UInt32 = 1 << 16

# ===-----------------------------------------------------------------------===#
# Feature flags
# ===-----------------------------------------------------------------------===#

comptime IORING_FEAT_SINGLE_MMAP: UInt32 = 1 << 0
comptime IORING_FEAT_NODROP: UInt32 = 1 << 1
comptime IORING_FEAT_SUBMIT_STABLE: UInt32 = 1 << 2
comptime IORING_FEAT_RW_CUR_POS: UInt32 = 1 << 3
comptime IORING_FEAT_CUR_PERSONALITY: UInt32 = 1 << 4
comptime IORING_FEAT_FAST_POLL: UInt32 = 1 << 5
comptime IORING_FEAT_POLL_32BITS: UInt32 = 1 << 6
comptime IORING_FEAT_SQPOLL_NONFIXED: UInt32 = 1 << 7
comptime IORING_FEAT_EXT_ARG: UInt32 = 1 << 8
comptime IORING_FEAT_NATIVE_WORKERS: UInt32 = 1 << 9
comptime IORING_FEAT_RSRC_TAGS: UInt32 = 1 << 10
comptime IORING_FEAT_CQE_SKIP: UInt32 = 1 << 11
comptime IORING_FEAT_LINKED_FILE: UInt32 = 1 << 12
comptime IORING_FEAT_REG_REG_RING: UInt32 = 1 << 13
comptime IORING_FEAT_RECVSEND_BUNDLE: UInt32 = 1 << 14
comptime IORING_FEAT_MIN_TIMEOUT: UInt32 = 1 << 15

# ===-----------------------------------------------------------------------===#
# Opcodes (enum io_uring_op)
# ===-----------------------------------------------------------------------===#

comptime IORING_OP_NOP: UInt8 = 0
comptime IORING_OP_READV: UInt8 = 1
comptime IORING_OP_WRITEV: UInt8 = 2
comptime IORING_OP_FSYNC: UInt8 = 3
comptime IORING_OP_READ_FIXED: UInt8 = 4
comptime IORING_OP_WRITE_FIXED: UInt8 = 5
comptime IORING_OP_POLL_ADD: UInt8 = 6
comptime IORING_OP_POLL_REMOVE: UInt8 = 7
comptime IORING_OP_SYNC_FILE_RANGE: UInt8 = 8
comptime IORING_OP_SENDMSG: UInt8 = 9
comptime IORING_OP_RECVMSG: UInt8 = 10
comptime IORING_OP_TIMEOUT: UInt8 = 11
comptime IORING_OP_TIMEOUT_REMOVE: UInt8 = 12
comptime IORING_OP_ACCEPT: UInt8 = 13
comptime IORING_OP_ASYNC_CANCEL: UInt8 = 14
comptime IORING_OP_LINK_TIMEOUT: UInt8 = 15
comptime IORING_OP_CONNECT: UInt8 = 16
comptime IORING_OP_FALLOCATE: UInt8 = 17
comptime IORING_OP_OPENAT: UInt8 = 18
comptime IORING_OP_CLOSE: UInt8 = 19
comptime IORING_OP_FILES_UPDATE: UInt8 = 20
comptime IORING_OP_STATX: UInt8 = 21
comptime IORING_OP_READ: UInt8 = 22
comptime IORING_OP_WRITE: UInt8 = 23
comptime IORING_OP_FADVISE: UInt8 = 24
comptime IORING_OP_MADVISE: UInt8 = 25
comptime IORING_OP_SEND: UInt8 = 26
comptime IORING_OP_RECV: UInt8 = 27
comptime IORING_OP_OPENAT2: UInt8 = 28
comptime IORING_OP_EPOLL_CTL: UInt8 = 29
comptime IORING_OP_SPLICE: UInt8 = 30
comptime IORING_OP_PROVIDE_BUFFERS: UInt8 = 31
comptime IORING_OP_REMOVE_BUFFERS: UInt8 = 32
comptime IORING_OP_TEE: UInt8 = 33
comptime IORING_OP_SHUTDOWN: UInt8 = 34
comptime IORING_OP_RENAMEAT: UInt8 = 35
comptime IORING_OP_UNLINKAT: UInt8 = 36
comptime IORING_OP_MKDIRAT: UInt8 = 37
comptime IORING_OP_SYMLINKAT: UInt8 = 38
comptime IORING_OP_LINKAT: UInt8 = 39
comptime IORING_OP_MSG_RING: UInt8 = 40
comptime IORING_OP_SOCKET: UInt8 = 45
comptime IORING_OP_URING_CMD: UInt8 = 46
comptime IORING_OP_SEND_ZC: UInt8 = 47
comptime IORING_OP_SENDMSG_ZC: UInt8 = 48
comptime IORING_OP_READ_MULTISHOT: UInt8 = 49
comptime IORING_OP_FTRUNCATE: UInt8 = 55
comptime IORING_OP_BIND: UInt8 = 56
comptime IORING_OP_LISTEN: UInt8 = 57
comptime IORING_OP_LAST: UInt8 = 58

# ===-----------------------------------------------------------------------===#
# Linux filesystem path / statx ABI constants (for io_uring SQEs)
# ===-----------------------------------------------------------------------===#

comptime AT_FDCWD_LINUX: Int32 = -100
comptime AT_SYMLINK_NOFOLLOW_LINUX: Int32 = 0x100
comptime AT_REMOVEDIR_LINUX: Int32 = 0x200
comptime AT_STATX_SYNC_AS_STAT: Int32 = 0x0000

comptime STATX_TYPE: UInt32 = 0x0001
comptime STATX_MODE: UInt32 = 0x0002
comptime STATX_MTIME: UInt32 = 0x0040
comptime STATX_INO: UInt32 = 0x0100
comptime STATX_SIZE: UInt32 = 0x0200
comptime STATX_BASIC_STATS: UInt32 = 0x07FF

# ===-----------------------------------------------------------------------===#
# SQE / CQE / Enter / Register flags
# ===-----------------------------------------------------------------------===#

comptime IOSQE_FIXED_FILE: UInt8 = 1 << 0
comptime IOSQE_IO_DRAIN: UInt8 = 1 << 1
comptime IOSQE_IO_LINK: UInt8 = 1 << 2
comptime IOSQE_IO_HARDLINK: UInt8 = 1 << 3
comptime IOSQE_ASYNC: UInt8 = 1 << 4
comptime IOSQE_BUFFER_SELECT: UInt8 = 1 << 5
comptime IOSQE_CQE_SKIP_SUCCESS: UInt8 = 1 << 6

comptime IORING_CQE_F_BUFFER: UInt32 = 1 << 0
comptime IORING_CQE_F_MORE: UInt32 = 1 << 1
comptime IORING_CQE_F_SOCK_NONEMPTY: UInt32 = 1 << 2
comptime IORING_CQE_F_NOTIF: UInt32 = 1 << 3
comptime IORING_CQE_F_BUF_MORE: UInt32 = 1 << 4
comptime IORING_CQE_BUFFER_SHIFT: UInt32 = 16

comptime IORING_ENTER_GETEVENTS: UInt32 = 1 << 0
comptime IORING_ENTER_SQ_WAKEUP: UInt32 = 1 << 1
comptime IORING_ENTER_SQ_WAIT: UInt32 = 1 << 2
comptime IORING_ENTER_EXT_ARG: UInt32 = 1 << 3
comptime IORING_ENTER_REGISTERED_RING: UInt32 = 1 << 4

comptime IORING_REGISTER_BUFFERS: UInt32 = 0
comptime IORING_UNREGISTER_BUFFERS: UInt32 = 1
comptime IORING_REGISTER_FILES: UInt32 = 2
comptime IORING_UNREGISTER_FILES: UInt32 = 3
comptime IORING_REGISTER_EVENTFD: UInt32 = 4
comptime IORING_UNREGISTER_EVENTFD: UInt32 = 5
comptime IORING_REGISTER_FILES_UPDATE: UInt32 = 6
comptime IORING_REGISTER_EVENTFD_ASYNC: UInt32 = 7
comptime IORING_REGISTER_PROBE: UInt32 = 8
comptime IORING_REGISTER_ENABLE_RINGS: UInt32 = 12
comptime IORING_REGISTER_RING_FDS: UInt32 = 20
comptime IORING_UNREGISTER_RING_FDS: UInt32 = 21
comptime IORING_REGISTER_PBUF_RING: UInt32 = 22
comptime IORING_UNREGISTER_PBUF_RING: UInt32 = 23
comptime IORING_REGISTER_SYNC_CANCEL: UInt32 = 24
comptime IORING_REGISTER_NAPI: UInt32 = 27
comptime IORING_UNREGISTER_NAPI: UInt32 = 28
comptime IORING_REGISTER_ZCRX_IFQ: UInt32 = 32

comptime IOU_PBUF_RING_MMAP: UInt16 = 1
comptime IOU_PBUF_RING_INC: UInt16 = 2

comptime IORING_SQ_NEED_WAKEUP: UInt32 = 1 << 0
comptime IORING_SQ_CQ_OVERFLOW: UInt32 = 1 << 1
comptime IORING_SQ_TASKRUN: UInt32 = 1 << 2

comptime IORING_OFF_SQ_RING: Int64 = 0
comptime IORING_OFF_CQ_RING: Int64 = 0x8000000
comptime IORING_OFF_SQES: Int64 = 0x10000000
comptime IORING_OFF_PBUF_RING: Int64 = 0x80000000

comptime IORING_ACCEPT_MULTISHOT: UInt32 = 1 << 0
comptime IORING_RECV_MULTISHOT: UInt32 = 1 << 1
comptime IORING_SEND_ZC_REPORT_USAGE: UInt32 = 1 << 3
comptime IORING_RECVSEND_BUNDLE: UInt16 = 1 << 4
comptime IORING_FSYNC_DATASYNC: UInt32 = 1 << 0
comptime IORING_POLL_ADD_MULTI: UInt32 = 1 << 0
comptime IORING_POLLIN: UInt32 = 0x0001
comptime IORING_SOCK_NONBLOCK: UInt32 = 0x00800
comptime IORING_SOCK_CLOEXEC: UInt32 = 0x80000
comptime IORING_ASYNC_CANCEL_ALL: UInt32 = 1 << 0
comptime IORING_ASYNC_CANCEL_FD: UInt32 = 1 << 1
comptime IORING_ASYNC_CANCEL_ANY: UInt32 = 1 << 2
comptime IO_URING_OP_SUPPORTED: UInt16 = 1 << 0

comptime IORING_NAPI_REGISTER_OP_ADD: UInt8 = 0
comptime IORING_NAPI_REGISTER_OP_REMOVE: UInt8 = 1


# ===-----------------------------------------------------------------------===#
# UAPI Structs
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct io_uring_sqe(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_sqe` (64 bytes, align 8)."""

    var opcode: UInt8
    var flags: UInt8
    var ioprio: UInt16
    var fd: Int32
    var off: UInt64
    var addr: UInt64
    var len: UInt32
    var op_flags: UInt32
    var user_data: UInt64
    var buf_index: UInt16
    var personality: UInt16
    var splice_fd_in: Int32
    var addr3: UInt64
    var __pad2: UInt64

    def __init__(out self):
        self.opcode = 0
        self.flags = 0
        self.ioprio = 0
        self.fd = 0
        self.off = 0
        self.addr = 0
        self.len = 0
        self.op_flags = 0
        self.user_data = 0
        self.buf_index = 0
        self.personality = 0
        self.splice_fd_in = 0
        self.addr3 = 0
        self.__pad2 = 0


@fieldwise_init
struct io_uring_sqe128(Copyable, Defaultable, Movable):
    """Linux 128-byte SQE (`IORING_SETUP_SQE128`, 128 bytes, align 8)."""

    var sqe: io_uring_sqe
    var cmd: Array[UInt8, 64]

    def __init__(out self):
        self.sqe = io_uring_sqe()
        self.cmd = Array[UInt8, 64](fill=0)


@fieldwise_init
struct io_uring_cqe(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_cqe` (16 bytes, align 8)."""

    var user_data: UInt64
    var res: Int32
    var flags: UInt32

    def __init__(out self):
        self.user_data = 0
        self.res = 0
        self.flags = 0


@fieldwise_init
struct io_uring_cqe32(Copyable, Defaultable, Movable):
    """Linux 32-byte CQE (`IORING_SETUP_CQE32`, 32 bytes, align 8)."""

    var cqe: io_uring_cqe
    var big_cqe: Array[UInt64, 2]

    def __init__(out self):
        self.cqe = io_uring_cqe()
        self.big_cqe = Array[UInt64, 2](fill=0)


@fieldwise_init
struct io_sqring_offsets(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_sqring_offsets` (40 bytes, align 8)."""

    var head: UInt32
    var tail: UInt32
    var ring_mask: UInt32
    var ring_entries: UInt32
    var flags: UInt32
    var dropped: UInt32
    var array: UInt32
    var resv1: UInt32
    var user_addr: UInt64

    def __init__(out self):
        self.head = 0
        self.tail = 0
        self.ring_mask = 0
        self.ring_entries = 0
        self.flags = 0
        self.dropped = 0
        self.array = 0
        self.resv1 = 0
        self.user_addr = 0


@fieldwise_init
struct io_cqring_offsets(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_cqring_offsets` (40 bytes, align 8)."""

    var head: UInt32
    var tail: UInt32
    var ring_mask: UInt32
    var ring_entries: UInt32
    var overflow: UInt32
    var cqes: UInt32
    var flags: UInt32
    var resv1: UInt32
    var user_addr: UInt64

    def __init__(out self):
        self.head = 0
        self.tail = 0
        self.ring_mask = 0
        self.ring_entries = 0
        self.overflow = 0
        self.cqes = 0
        self.flags = 0
        self.resv1 = 0
        self.user_addr = 0


@fieldwise_init
struct io_uring_params(Copyable, Defaultable, Movable):
    """Linux `struct io_uring_params` (120 bytes, align 8)."""

    var sq_entries: UInt32
    var cq_entries: UInt32
    var flags: UInt32
    var sq_thread_cpu: UInt32
    var sq_thread_idle: UInt32
    var features: UInt32
    var wq_fd: UInt32
    var resv: Array[UInt32, 3]
    var sq_off: io_sqring_offsets
    var cq_off: io_cqring_offsets

    def __init__(out self):
        self.sq_entries = 0
        self.cq_entries = 0
        self.flags = 0
        self.sq_thread_cpu = 0
        self.sq_thread_idle = 0
        self.features = 0
        self.wq_fd = 0
        self.resv = Array[UInt32, 3](fill=0)
        self.sq_off = io_sqring_offsets()
        self.cq_off = io_cqring_offsets()


@fieldwise_init
struct io_uring_probe_op(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_probe_op` (8 bytes, align 4)."""

    var op: UInt8
    var resv: UInt8
    var flags: UInt16
    var resv2: UInt32

    def __init__(out self):
        self.op = 0
        self.resv = 0
        self.flags = 0
        self.resv2 = 0


@fieldwise_init
struct io_uring_probe(Copyable, Defaultable, Movable):
    """Linux `struct io_uring_probe` header (16 bytes, align 4) preceding `ops[]`.
    """

    var last_op: UInt8
    var ops_len: UInt8
    var resv: UInt16
    var resv2: Array[UInt32, 3]

    def __init__(out self):
        self.last_op = 0
        self.ops_len = 0
        self.resv = 0
        self.resv2 = Array[UInt32, 3](fill=0)


@fieldwise_init
struct io_uring_probe_64(Copyable, Defaultable, Movable):
    """Fixed-capacity `io_uring_probe` with 64 inline `io_uring_probe_op` entries.
    """

    var header: io_uring_probe
    var ops: Array[io_uring_probe_op, 64]

    def __init__(out self):
        self.header = io_uring_probe()
        self.ops = Array[io_uring_probe_op, 64](fill=io_uring_probe_op())


@fieldwise_init
struct io_uring_buf(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_buf` (16 bytes, align 8)."""

    var addr: UInt64
    var len: UInt32
    var bid: UInt16
    var resv: UInt16

    def __init__(out self):
        self.addr = 0
        self.len = 0
        self.bid = 0
        self.resv = 0


@fieldwise_init
struct io_uring_buf_ring(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_buf_ring` header overlay (16 bytes, align 8)."""

    var resv1: UInt64
    var resv2: UInt32
    var resv3: UInt16
    var tail: UInt16

    def __init__(out self):
        self.resv1 = 0
        self.resv2 = 0
        self.resv3 = 0
        self.tail = 0


@fieldwise_init
struct io_uring_buf_reg(Copyable, Defaultable, Movable):
    """Linux `struct io_uring_buf_reg` (40 bytes, align 8)."""

    var ring_addr: UInt64
    var ring_entries: UInt32
    var bgid: UInt16
    var flags: UInt16
    var resv: Array[UInt64, 3]

    def __init__(out self):
        self.ring_addr = 0
        self.ring_entries = 0
        self.bgid = 0
        self.flags = 0
        self.resv = Array[UInt64, 3](fill=0)


@fieldwise_init
struct io_uring_getevents_arg(Defaultable, TrivialRegisterPassable):
    """Linux `struct io_uring_getevents_arg` (24 bytes, align 8)."""

    var sigmask: UInt64
    var sigmask_sz: UInt32
    var min_wait_usec: UInt32
    var ts: UInt64

    def __init__(out self):
        self.sigmask = 0
        self.sigmask_sz = 0
        self.min_wait_usec = 0
        self.ts = 0


@fieldwise_init
struct io_uring_napi(Copyable, Defaultable, Movable):
    """Linux `struct io_uring_napi` (16 bytes, align 4)."""

    var busy_poll_to: UInt32
    var prefer_busy_poll: UInt8
    var _pad0: Array[UInt8, 3]
    var opcode: UInt8
    var _pad1: Array[UInt8, 3]
    var resv: UInt32

    def __init__(out self):
        self.busy_poll_to = 0
        self.prefer_busy_poll = 0
        self._pad0 = Array[UInt8, 3](fill=0)
        self.opcode = 0
        self._pad1 = Array[UInt8, 3](fill=0)
        self.resv = 0


@fieldwise_init
struct io_uring_zcrx_offsets(Defaultable, TrivialRegisterPassable):
    """Linux 6.15 `struct io_uring_zcrx_offsets` (16 bytes, align 4)."""

    var head: UInt32
    var tail: UInt32
    var rqes: UInt32
    var resv2: UInt32

    def __init__(out self):
        self.head = 0
        self.tail = 0
        self.rqes = 0
        self.resv2 = 0


@fieldwise_init
struct io_uring_zcrx_ifq_reg(Defaultable, TrivialRegisterPassable):
    """Linux 6.15 `struct io_uring_zcrx_ifq_reg` (56 bytes, align 8)."""

    var if_idx: UInt32
    var if_rxq: UInt32
    var rq_entries: UInt32
    var flags: UInt32
    var area_ptr: UInt64
    var region_ptr: UInt64
    var offsets: io_uring_zcrx_offsets
    var zcrx_id: UInt32
    var resv: UInt32

    def __init__(out self):
        self.if_idx = 0
        self.if_rxq = 0
        self.rq_entries = 0
        self.flags = 0
        self.area_ptr = 0
        self.region_ptr = 0
        self.offsets = io_uring_zcrx_offsets()
        self.zcrx_id = 0
        self.resv = 0


@fieldwise_init
struct statx_timestamp(Defaultable, TrivialRegisterPassable):
    """Linux `struct statx_timestamp` (16 bytes, align 8)."""

    var tv_sec: Int64
    var tv_nsec: UInt32
    var __reserved: Int32

    def __init__(out self):
        self.tv_sec = 0
        self.tv_nsec = 0
        self.__reserved = 0


@fieldwise_init
struct statx_t(Copyable, Defaultable, Movable):
    """Linux `<linux/stat.h>` `struct statx` (256 bytes, align 8)."""

    var stx_mask: UInt32
    var stx_blksize: UInt32
    var stx_attributes: UInt64
    var stx_nlink: UInt32
    var stx_uid: UInt32
    var stx_gid: UInt32
    var stx_mode: UInt16
    var __spare0: UInt16
    var stx_ino: UInt64
    var stx_size: UInt64
    var stx_blocks: UInt64
    var stx_attributes_mask: UInt64
    var stx_atime: statx_timestamp
    var stx_btime: statx_timestamp
    var stx_ctime: statx_timestamp
    var stx_mtime: statx_timestamp
    var stx_rdev_major: UInt32
    var stx_rdev_minor: UInt32
    var stx_dev_major: UInt32
    var stx_dev_minor: UInt32
    var stx_mnt_id: UInt64
    var stx_dio_mem_align: UInt32
    var stx_dio_offset_align: UInt32
    var stx_subvol: UInt64
    var stx_atomic_write_unit_min: UInt32
    var stx_atomic_write_unit_max: UInt32
    var stx_atomic_write_segments_max: UInt32
    var stx_dio_read_offset_align: UInt32
    var __spare3: Array[UInt64, 9]

    def __init__(out self):
        self.stx_mask = 0
        self.stx_blksize = 0
        self.stx_attributes = 0
        self.stx_nlink = 0
        self.stx_uid = 0
        self.stx_gid = 0
        self.stx_mode = 0
        self.__spare0 = 0
        self.stx_ino = 0
        self.stx_size = 0
        self.stx_blocks = 0
        self.stx_attributes_mask = 0
        self.stx_atime = statx_timestamp()
        self.stx_btime = statx_timestamp()
        self.stx_ctime = statx_timestamp()
        self.stx_mtime = statx_timestamp()
        self.stx_rdev_major = 0
        self.stx_rdev_minor = 0
        self.stx_dev_major = 0
        self.stx_dev_minor = 0
        self.stx_mnt_id = 0
        self.stx_dio_mem_align = 0
        self.stx_dio_offset_align = 0
        self.stx_subvol = 0
        self.stx_atomic_write_unit_min = 0
        self.stx_atomic_write_unit_max = 0
        self.stx_atomic_write_segments_max = 0
        self.stx_dio_read_offset_align = 0
        self.__spare3 = Array[UInt64, 9](fill=0)

    @inline(.always)
    def mode(self) -> UInt32:
        return UInt32(self.stx_mode)

    @inline(.always)
    def size(self) -> Int64:
        return Int64(self.stx_size)

    @inline(.always)
    def ino(self) -> UInt64:
        return self.stx_ino

    @inline(.always)
    def mtime_sec(self) -> Int64:
        return self.stx_mtime.tv_sec

    @inline(.always)
    def mtime_nsec(self) -> Int64:
        return Int64(self.stx_mtime.tv_nsec)


# ===-----------------------------------------------------------------------===#
# Guarded Linux io_uring syscalls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def io_uring_setup(
    entries: UInt32, params: MutPointer[io_uring_params, _]
) -> c_int:
    """Linux `io_uring_setup(entries, params)` syscall wrapper."""
    comptime if CompilationTarget.is_linux():
        return external_call["syscall", c_int, num_fixed_args=1](
            __NR_io_uring_setup, entries, params
        )
    else:
        return -1


@inline(.always)
def io_uring_enter(
    fd: c_int,
    to_submit: UInt32,
    min_complete: UInt32,
    flags: UInt32,
    arg: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    argsz: Int,
) -> c_int:
    """Linux `io_uring_enter` / `io_uring_enter2` syscall wrapper."""
    comptime if CompilationTarget.is_linux():
        return external_call["syscall", c_int, num_fixed_args=1](
            __NR_io_uring_enter, fd, to_submit, min_complete, flags, arg, argsz
        )
    else:
        return -1


@inline(.always)
def io_uring_register(
    fd: c_int,
    opcode: UInt32,
    arg: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    nr_args: UInt32,
) -> c_int:
    """Linux `io_uring_register(fd, opcode, arg, nr_args)` syscall wrapper."""
    comptime if CompilationTarget.is_linux():
        return external_call["syscall", c_int, num_fixed_args=1](
            __NR_io_uring_register, fd, opcode, arg, nr_args
        )
    else:
        return -1


def verify_linux_uring_abi():
    """Compile-time assertions verifying Linux `io_uring` UAPI struct sizes & alignments.
    """
    comptime assert size_of[io_uring_sqe]() == 64
    comptime assert align_of[io_uring_sqe]() == 8
    comptime assert size_of[io_uring_sqe128]() == 128
    comptime assert align_of[io_uring_sqe128]() == 8
    comptime assert size_of[io_uring_cqe]() == 16
    comptime assert align_of[io_uring_cqe]() == 8
    comptime assert size_of[io_uring_cqe32]() == 32
    comptime assert align_of[io_uring_cqe32]() == 8
    comptime assert size_of[io_sqring_offsets]() == 40
    comptime assert align_of[io_sqring_offsets]() == 8
    comptime assert size_of[io_cqring_offsets]() == 40
    comptime assert align_of[io_cqring_offsets]() == 8
    comptime assert size_of[io_uring_params]() == 120
    comptime assert align_of[io_uring_params]() == 8
    comptime assert size_of[io_uring_probe_op]() == 8
    comptime assert align_of[io_uring_probe_op]() == 4
    comptime assert size_of[io_uring_probe]() == 16
    comptime assert size_of[io_uring_buf]() == 16
    comptime assert align_of[io_uring_buf]() == 8
    comptime assert size_of[io_uring_buf_ring]() == 16
    comptime assert align_of[io_uring_buf_ring]() == 8
    comptime assert size_of[io_uring_buf_reg]() == 40
    comptime assert align_of[io_uring_buf_reg]() == 8
    comptime assert size_of[io_uring_getevents_arg]() == 24
    comptime assert align_of[io_uring_getevents_arg]() == 8
    comptime assert size_of[io_uring_napi]() == 16
    comptime assert align_of[io_uring_napi]() == 4
    comptime assert size_of[io_uring_zcrx_ifq_reg]() == 56
    comptime assert align_of[io_uring_zcrx_ifq_reg]() == 8
    comptime assert size_of[statx_timestamp]() == 16
    comptime assert align_of[statx_timestamp]() == 8
    comptime assert size_of[statx_t]() == 256
    comptime assert align_of[statx_t]() == 8
    comptime assert IORING_RECVSEND_BUNDLE == UInt16(16)
    comptime assert IORING_FEAT_RECVSEND_BUNDLE == UInt32(1 << 14)
    comptime assert IORING_CQE_F_SOCK_NONEMPTY == UInt32(1 << 2)
