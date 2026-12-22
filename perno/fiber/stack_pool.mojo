"""Layer 1 VirtualStack, multi-size-class StackPool, growable async-signal-safe
guard registry, sigaltstack save/restore, and ucontext_t crash handler.

Specifications:
  - Multi-size-class pooling: `64 KiB` (`FIBER_STACK_USABLE_BYTES`) and
    `256 KiB` (`FIBER_STACK_MEDIUM_BYTES`) both run on inline `@inline(.always)`
    acquire/release fast paths, alongside `1 MiB` (`FIBER_STACK_LARGE_BYTES`),
    with 16B-aligned `stack_top` and zero-`mmap` reuse across all three size
    classes.
  - Bottom guard page: `1 * os_page_size()` (`16 KiB` on Apple Silicon, `4 KiB`
    on Linux) protected via `mprotect(PROT_NONE)`.
  - Lock-free growable chunked `_GuardRegistry` cached in a static BSS atomic
    pointer (ZERO `KGEN_CompilerRT_GetGlobalOrNull` / `std::mutex` / `malloc`
    calls in signal context), with 3-state generation-tagged seqlock entries
    (`EMPTY -> WRITING -> READY`) scaling cleanly past 1,024 stacks.
  - `sigaltstack` (`SIGSTKSZ_BYTES`) saves and restores any previous altstack
    on teardown instead of clobbering nested altstacks with `SS_DISABLE`.
  - Async-signal-safe `SIGSEGV`/`SIGBUS` `SA_ONSTACK | SA_SIGINFO` fault
    handler decodes `ucontext_t` (`pc`, `sp`, `fp`, `lr`), prints a bounded
    `fp`-chain backtrace (`depth <= 32`) + guard bounds via `write(2, ...)`,
    then restores `SIG_DFL`, unblocks `sig`, and re-raises `kill(getpid(), sig)`
    so OS core dumps / CrashReporter / `systemd-coredump` remain intact.
  - Page reclamation via `madvise` (`MADV_FREE` on macOS, `MADV_DONTNEED` on Linux).
"""

from std.atomic import Atomic, fence
from std.collections import Array
from std.collections.string.string_span import _get_kgen_string
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.math import align_up
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import (
    CompilationTarget,
    align_of,
    get_defined_bool,
    get_defined_int,
    size_of,
)
from std.sys.compile import sanitize_address

from perno.core.error import IoError
from perno.sys.arch import DEFAULT_OS_PAGE_SIZE, cpu_relax, os_page_size
from perno.sys.posix import (
    MADV_DONTNEED,
    MADV_FREE,
    MAP_ANON,
    MAP_PRIVATE,
    PROT_NONE,
    PROT_READ,
    PROT_WRITE,
    SA_ONSTACK,
    SA_SIGINFO,
    SIGBUS,
    SIGSEGV,
    SIGSTKSZ_BYTES,
    SS_DISABLE,
    SS_ONSTACK,
    errno_val,
    getpid,
    madvise,
    mmap,
    mprotect,
    munmap,
    sigaction,
    sigaction_linux_t,
    sigaction_macos_t,
    sigaction_t,
    sigaltstack,
    sigset_linux_t,
    sigset_macos_t,
    sigset_t,
    stack_linux_t,
    stack_macos_t,
    stack_t,
)


comptime FIBER_STACK_USABLE_BYTES: Int = (
    262144 if (
        sanitize_address
        or get_defined_int["__SANITIZE_THREAD", 0]() != 0
        or get_defined_bool["PERNO_SANITIZE_THREAD", False]()
    ) else 65536
)
comptime FIBER_STACK_MEDIUM_BYTES: Int = 262144
comptime FIBER_STACK_LARGE_BYTES: Int = 1048576
comptime FIBER_GUARD_PAGE_COUNT: Int = 1
comptime MAX_TRACKED_STACK_GUARDS: Int = 1024
comptime DEFAULT_WARM_STACK_WATERMARK: Int = 16

# 14-byte key fits inside C++ std::string SSO (15B libstdc++ / 22B libc++).
comptime _GUARD_REGISTRY_KEY: StaticString = "perno_grd_reg2"
comptime _GUARD_CHUNK_SLOTS: Int = 256
comptime _GUARD_MAX_WALK_CHUNKS: Int = 4096

# 3-state handler installation state machine: UNINIT -> INSTALLING -> INSTALLED
comptime _HANDLER_UNINIT: UInt8 = 0
comptime _HANDLER_INSTALLING: UInt8 = 1
comptime _HANDLER_INSTALLED: UInt8 = 2

# 3-state + generation seqlock lower 2 bits on `_GuardEntry.seq`:
#   0 = EMPTY, 1 = WRITING, 2 = READY; unregister advances by +2 (next gen EMPTY)
comptime _GUARD_STATE_MASK: UInt64 = 3
comptime _GUARD_STATE_EMPTY: UInt64 = 0
comptime _GUARD_STATE_WRITING: UInt64 = 1
comptime _GUARD_STATE_READY: UInt64 = 2

comptime _SI_ADDR_OFFSET_BYTES: Int = (
    24 if CompilationTarget.is_macos() else 16
)
comptime _SIG_UNBLOCK: c_int = 2 if CompilationTarget.is_macos() else 1

# Platform `ucontext_t` register byte offsets:
# - macOS ARM64: ucontext_t.uc_mcontext (ptr) @ +48; mcontext64.__ss.{fp,lr,sp,pc}
#   at __es(16) + __x[29](232) = +248, +256, +264, +272.
# - Linux x86_64: ucontext_t.uc_mcontext.gregs @ +40; REG_RBP=10 (+120),
#   REG_RSP=15 (+160), REG_RIP=16 (+168).
# - Linux ARM64: ucontext_t.uc_mcontext @ +176 (16B-aligned after 128B sigset);
#   regs[29]=fp (+416), regs[30]=lr (+424), sp (+432), pc (+440).
comptime _DARWIN_UC_MCONTEXT_PTR_OFF: Int = 48
comptime _DARWIN_ARM64_MC_FP_OFF: Int = 248
comptime _DARWIN_ARM64_MC_LR_OFF: Int = 256
comptime _DARWIN_ARM64_MC_SP_OFF: Int = 264
comptime _DARWIN_ARM64_MC_PC_OFF: Int = 272

comptime _LINUX_X64_UC_RBP_OFF: Int = 120
comptime _LINUX_X64_UC_RSP_OFF: Int = 160
comptime _LINUX_X64_UC_RIP_OFF: Int = 168

comptime _LINUX_ARM64_UC_FP_OFF: Int = 416
comptime _LINUX_ARM64_UC_LR_OFF: Int = 424
comptime _LINUX_ARM64_UC_SP_OFF: Int = 432
comptime _LINUX_ARM64_UC_PC_OFF: Int = 440

comptime _ZERO_U64: UInt64 = 0


# ===-----------------------------------------------------------------------===#
# Lock-Free Static Pointer Cache & Growable Async-Signal-Safe Guard Registry
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _cached_guard_registry_slot() -> (
    MutPointer[Atomic[UInt], MutUnsafeUntrackedOrigin]
):
    """Process-wide static atomic pointer caching `_GuardRegistry*`.

    Marked `@inline(.never)` so all callers share one zero-initialized static
    slot. Signal handlers read ONLY this atomic pointer — never invoking
    async-signal-unsafe `KGEN_CompilerRT_GetGlobalOrNull`.
    """
    var raw = Pointer[UInt64, MutUnsafeUntrackedOrigin](
        kgen_pointer=__mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["_perno_guard_registry_ptr"](),
            count=Int(1).__mlir_index__(),
            _type=Pointer[
                UInt64, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=align_of[UInt64]().__mlir_index__(),
            initializer=_ZERO_U64,
        ]()
    )
    return raw.unsafe_bitcast[Atomic[UInt]]()


struct _GuardEntry(Defaultable, not Movable):
    """32-byte wait-free seqlock-published stack guard entry.

    State transitions on `seq`:
      - `EMPTY (seq & 3 == 0)` -> CAS `+1` -> `WRITING (seq & 3 == 1)`
      - write `guard_lo`, `guard_hi`, `stack_top` (relaxed atomics)
      - release-store `s + 2` -> `READY (seq & 3 == 2)`
      - unregister: release-store `s + 2` -> `EMPTY` with incremented generation
    """

    var seq: Atomic[UInt64]
    var guard_lo: Atomic[UInt]
    var guard_hi: Atomic[UInt]
    var stack_top: Atomic[UInt]

    def __init__(out self):
        self.seq = Atomic[UInt64](_GUARD_STATE_EMPTY)
        self.guard_lo = Atomic[UInt](UInt(0))
        self.guard_hi = Atomic[UInt](UInt(0))
        self.stack_top = Atomic[UInt](UInt(0))


struct _GuardChunk(Defaultable, not Movable):
    """Fixed-size slab chunk of `_GUARD_CHUNK_SLOTS` guard entries in a lock-free list.
    """

    var next: Atomic[UInt]
    var used_hint: Atomic[Int]
    var entries: Array[_GuardEntry, _GUARD_CHUNK_SLOTS]

    def __init__(out self):
        self.next = Atomic[UInt](UInt(0))
        self.used_hint = Atomic[Int](0)
        self.entries = Array[_GuardEntry, _GUARD_CHUNK_SLOTS]()
        for i in range(_GUARD_CHUNK_SLOTS):
            self.entries[i].seq = Atomic[UInt64](_GUARD_STATE_EMPTY)
            self.entries[i].guard_lo = Atomic[UInt](UInt(0))
            self.entries[i].guard_hi = Atomic[UInt](UInt(0))
            self.entries[i].stack_top = Atomic[UInt](UInt(0))


def _alloc_guard_chunk() -> (
    Optional[MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin]]
):
    """Allocates a zeroed `_GuardChunk` via anonymous `mmap` (or fallback alloc).
    """
    var sz = size_of[_GuardChunk]()
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var page_sz = os_page_size()
        if page_sz <= 0:
            page_sz = DEFAULT_OS_PAGE_SIZE
        var map_sz = align_up(sz, page_sz)
        var raw = mmap(
            None,
            map_sz,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
        if case .some(p) = raw:
            # Anonymous mmap pages are guaranteed zero-filled (seq=0/EMPTY, next=0).
            return p.unsafe_bitcast[_GuardChunk]()
        return None
    else:
        var a = alloc(Layout[_GuardChunk](length=1))
        var p = a.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

        def _mk_chunk() -> _GuardChunk:
            return _GuardChunk()

        p.unsafe_write(init_with=_mk_chunk)
        _ = a^.unsafe_leak()
        return p


def _free_guard_chunk(chunk: MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin]):
    var sz = size_of[_GuardChunk]()
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var page_sz = os_page_size()
        if page_sz <= 0:
            page_sz = DEFAULT_OS_PAGE_SIZE
        var map_sz = align_up(sz, page_sz)
        _ = munmap(chunk.unsafe_bitcast[NoneType](), map_sz)
    else:
        chunk.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=chunk,
                layout=Layout[_GuardChunk](length=1),
            )
        )


struct _GuardRegistry(Defaultable, not Movable):
    var head_chunk: _GuardChunk
    var handler_installed: Atomic[UInt8]
    var active_count: Atomic[Int]
    var chunk_count: Atomic[Int]

    def __init__(out self):
        self.head_chunk = _GuardChunk()
        self.handler_installed = Atomic[UInt8](_HANDLER_UNINIT)
        self.active_count = Atomic[Int](0)
        self.chunk_count = Atomic[Int](1)

    def register(
        mut self, guard_lo: UInt, guard_hi: UInt, stack_top: UInt
    ) -> Tuple[
        Optional[MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin]], Int
    ]:
        var cur = Pointer(to=self.head_chunk).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while True:
            if cur[].used_hint.load[ordering=.relaxed]() < _GUARD_CHUNK_SLOTS:
                for i in range(_GUARD_CHUNK_SLOTS):
                    var s = cur[].entries[i].seq.load[ordering=.relaxed]()
                    if (s & _GUARD_STATE_MASK) == _GUARD_STATE_EMPTY:
                        var expected = s
                        if (
                            cur[]
                            .entries[i]
                            .seq.compare_exchange[
                                success_ordering=.acquire_release,
                                failure_ordering=.relaxed,
                            ](expected, s + UInt64(1))
                        ):
                            cur[].entries[i].guard_lo.store[ordering=.relaxed](
                                guard_lo
                            )
                            cur[].entries[i].guard_hi.store[ordering=.relaxed](
                                guard_hi
                            )
                            cur[].entries[i].stack_top.store[ordering=.relaxed](
                                stack_top
                            )
                            cur[].entries[i].seq.store[ordering=.release](
                                s + UInt64(2)
                            )
                            _ = cur[].used_hint.fetch_add[ordering=.relaxed](1)
                            _ = self.active_count.fetch_add[ordering=.relaxed](
                                1
                            )
                            return (Optional(cur), i)

            var nxt_addr = cur[].next.load[ordering=.acquire]()
            if nxt_addr != 0:
                cur = MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(nxt_addr)
                )
                continue

            # Append a new lock-free chunk so guard tracking scales past 1,024 entries
            var new_opt = _alloc_guard_chunk()
            guard case .some(new_chunk) = new_opt else:
                return (None, -1)
            var new_addr = UInt(Int(new_chunk))
            var expected_zero = UInt(0)
            if cur[].next.compare_exchange[
                success_ordering=.acquire_release,
                failure_ordering=.acquire,
            ](expected_zero, new_addr):
                _ = self.chunk_count.fetch_add[ordering=.relaxed](1)
                cur = new_chunk
            else:
                _free_guard_chunk(new_chunk)
                cur = MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(expected_zero)
                )

    def unregister(
        mut self,
        chunk: MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin],
        slot: Int,
    ):
        if slot >= 0 and slot < _GUARD_CHUNK_SLOTS:
            var s = chunk[].entries[slot].seq.load[ordering=.relaxed]()
            if (s & _GUARD_STATE_MASK) == _GUARD_STATE_READY:
                # Advance READY (+2) -> next-generation EMPTY (0 mod 4)
                chunk[].entries[slot].seq.store[ordering=.release](
                    s + UInt64(2)
                )
                _ = chunk[].used_hint.fetch_sub[ordering=.relaxed](1)
                _ = self.active_count.fetch_sub[ordering=.relaxed](1)


def _init_guard_registry() -> (
    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
):
    var a = alloc(Layout[_GuardRegistry](length=1))
    var p = a.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    def _mk() -> _GuardRegistry:
        return _GuardRegistry()

    p.unsafe_write(init_with=_mk)
    _ = a^.unsafe_leak()
    _cached_guard_registry_slot()[].store[ordering=.release](UInt(Int(p)))
    return p.unsafe_bitcast[NoneType]()


def _destroy_guard_registry(
    ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
):
    _cached_guard_registry_slot()[].store[ordering=.release](UInt(0))
    if case .some(p) = ptr:
        var typed = p.unsafe_bitcast[_GuardRegistry]()
        var nxt_addr = typed[].head_chunk.next.load[ordering=.acquire]()
        while nxt_addr != 0:
            var c = MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(nxt_addr)
            )
            nxt_addr = c[].next.load[ordering=.acquire]()
            _free_guard_chunk(c)
        typed.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=typed,
                layout=Layout[_GuardRegistry](length=1),
            )
        )


@inline(.always)
def _get_cached_guard_registry() -> (
    Optional[MutPointer[_GuardRegistry, MutUnsafeUntrackedOrigin]]
):
    """Lock-free, async-signal-safe lookup of the cached `_GuardRegistry*`."""
    var addr = _cached_guard_registry_slot()[].load[ordering=.acquire]()
    if addr > UInt(1):
        return MutPointer[_GuardRegistry, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(addr)
        )
    return None


@inline(.never)
def _get_or_create_guard_registry_slow() -> (
    Optional[MutPointer[_GuardRegistry, MutUnsafeUntrackedOrigin]]
):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var slot = _cached_guard_registry_slot()
        while True:
            var cur = slot[].load[ordering=.acquire]()
            if cur > UInt(1):
                return MutPointer[_GuardRegistry, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(cur)
                )
            if cur == UInt(1):
                cpu_relax()
                continue
            var expected = UInt(0)
            if slot[].compare_exchange[
                success_ordering=.acquire_release,
                failure_ordering=.acquire,
            ](expected, UInt(1)):
                var key = _GUARD_REGISTRY_KEY
                var p = external_call[
                    "KGEN_CompilerRT_GetOrCreateGlobal",
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                ](key, _init_guard_registry, _destroy_guard_registry)
                if case .some(raw) = p:
                    var reg = raw.unsafe_bitcast[_GuardRegistry]()
                    slot[].store[ordering=.release](UInt(Int(reg)))
                    return reg
                slot[].store[ordering=.release](UInt(0))
                return None
    return None


@inline(.always)
def _get_or_create_guard_registry() -> (
    Optional[MutPointer[_GuardRegistry, MutUnsafeUntrackedOrigin]]
):
    var cached = _get_cached_guard_registry()
    if Bool(cached):
        return cached
    return _get_or_create_guard_registry_slow()


def guard_registry_active_count() -> Int:
    """Returns the number of currently registered stack guard pages."""
    if case .some(reg) = _get_cached_guard_registry():
        return reg[].active_count.load[ordering=.acquire]()
    return 0


def guard_registry_chunk_count() -> Int:
    """Returns the number of allocated lock-free chunks in the guard registry.
    """
    if case .some(reg) = _get_cached_guard_registry():
        return reg[].chunk_count.load[ordering=.acquire]()
    return 0


# ===-----------------------------------------------------------------------===#
# Async-Signal-Safe Formatting, ucontext_t Decoding & Signal Fault Handler
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _write_stderr_raw(buf: MutPointer[UInt8, _], count: Int):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        _ = external_call["write", c_ssize_t](
            c_int(2),
            buf.unsafe_bitcast[NoneType](),
            c_size_t(count),
        )


@inline(.always)
def _buf_append_str[
    N: Int
](mut buf: Array[UInt8, N], mut pos: Int, s: StaticString):
    var bytes = s.as_bytes()
    var limit = N - 2
    for i in range(len(bytes)):
        if pos >= limit:
            break
        buf[pos] = bytes[i]
        pos += 1


@inline(.always)
def _buf_append_hex[N: Int](mut buf: Array[UInt8, N], mut pos: Int, val: UInt):
    _buf_append_str(buf, pos, "0x")
    var limit = N - 2
    var started = False
    for shift_idx in range(16):
        var shift = UInt((15 - shift_idx) * 4)
        var nib = UInt8((val >> shift) & UInt(0xF))
        if nib != 0 or started or shift_idx == 15:
            started = True
            if pos >= limit:
                break
            buf[pos] = UInt8(48 + nib) if nib < 10 else UInt8(87 + nib)
            pos += 1


@inline(.always)
def _buf_append_int[N: Int](mut buf: Array[UInt8, N], mut pos: Int, val: Int):
    var limit = N - 2
    var v = val
    if v < 0:
        if pos < limit:
            buf[pos] = UInt8(45)
            pos += 1
        v = -v
    var digits = Array[UInt8, 24](fill=UInt8(0))
    var n = 0
    if v == 0:
        digits[0] = UInt8(48)
        n = 1
    else:
        while v > 0 and n < 24:
            digits[n] = UInt8(48 + (v % 10))
            v //= 10
            n += 1
    for i in range(n):
        if pos >= limit:
            break
        buf[pos] = digits[n - 1 - i]
        pos += 1


@inline(.always)
def _read_u64_at(
    base: MutOpaquePointer[MutUnsafeUntrackedOrigin], offset: Int
) -> UInt:
    var p = (
        base.unsafe_bitcast[UInt8]()
        .unsafe_offset(offset)
        .unsafe_bitcast[UInt64]()
    )
    return UInt(p[])


@inline(.always)
def _decode_ucontext_regs(
    uctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
) -> Tuple[UInt, UInt, UInt, UInt]:
    """Async-signal-safe extraction of `(pc, sp, fp, lr)` from `ucontext_t*`."""
    guard case .some(uc_ptr) = uctx else:
        return (UInt(0), UInt(0), UInt(0), UInt(0))

    comptime if CompilationTarget.is_macos() and CompilationTarget.is_arm():
        var mc_addr = _read_u64_at(uc_ptr, _DARWIN_UC_MCONTEXT_PTR_OFF)
        if mc_addr == 0 or (mc_addr & UInt(7)) != 0:
            return (UInt(0), UInt(0), UInt(0), UInt(0))
        var mc_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(mc_addr)
        )
        var fp = _read_u64_at(mc_ptr, _DARWIN_ARM64_MC_FP_OFF)
        var lr = _read_u64_at(mc_ptr, _DARWIN_ARM64_MC_LR_OFF)
        var sp = _read_u64_at(mc_ptr, _DARWIN_ARM64_MC_SP_OFF)
        var pc = _read_u64_at(mc_ptr, _DARWIN_ARM64_MC_PC_OFF)
        return (pc, sp, fp, lr)
    elif CompilationTarget.is_linux() and CompilationTarget.is_x86():
        var fp = _read_u64_at(uc_ptr, _LINUX_X64_UC_RBP_OFF)
        var sp = _read_u64_at(uc_ptr, _LINUX_X64_UC_RSP_OFF)
        var pc = _read_u64_at(uc_ptr, _LINUX_X64_UC_RIP_OFF)
        return (pc, sp, fp, UInt(0))
    elif CompilationTarget.is_linux() and CompilationTarget.is_arm():
        var fp = _read_u64_at(uc_ptr, _LINUX_ARM64_UC_FP_OFF)
        var lr = _read_u64_at(uc_ptr, _LINUX_ARM64_UC_LR_OFF)
        var sp = _read_u64_at(uc_ptr, _LINUX_ARM64_UC_SP_OFF)
        var pc = _read_u64_at(uc_ptr, _LINUX_ARM64_UC_PC_OFF)
        return (pc, sp, fp, lr)
    else:
        return (UInt(0), UInt(0), UInt(0), UInt(0))


def _restore_sig_dfl_and_reraise(sig: c_int):
    """Restores `SIG_DFL`, unblocks `sig`, and re-raises via `kill(getpid(), sig)`.

    Preserves native OS core dumps, macOS CrashReporter, and `systemd-coredump`.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        comptime if CompilationTarget.is_macos():
            var sa_dfl = sigaction_macos_t()
            sa_dfl.handler = UInt(0)  # SIG_DFL
            sa_dfl.sa_mask = sigset_macos_t()
            sa_dfl.sa_flags = c_int(0)
            var act_ptr = (
                Pointer(to=sa_dfl)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _ = sigaction(sig, Optional(act_ptr), None)
            _ = sa_dfl

            var sig_num = Int(sig)
            if sig_num >= 1 and sig_num <= 32:
                var mask = sigset_macos_t()
                mask.bits = UInt32(1) << UInt32(sig_num - 1)
                _ = external_call["sigprocmask", c_int](
                    _SIG_UNBLOCK,
                    Pointer(to=mask).unsafe_bitcast[NoneType](),
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]](),
                )
                _ = mask
        else:
            var sa_dfl = sigaction_linux_t()
            sa_dfl.handler = UInt(0)  # SIG_DFL
            sa_dfl.sa_mask = sigset_linux_t()
            sa_dfl.sa_flags = c_int(0)
            sa_dfl._pad = c_int(0)
            sa_dfl.sa_restorer = UInt(0)
            var act_ptr = (
                Pointer(to=sa_dfl)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _ = sigaction(sig, Optional(act_ptr), None)
            _ = sa_dfl

            var sig_num = Int(sig)
            if sig_num >= 1 and sig_num <= 64:
                var mask = sigset_linux_t()
                mask.val[0] = UInt64(1) << UInt64(sig_num - 1)
                _ = external_call["sigprocmask", c_int](
                    _SIG_UNBLOCK,
                    Pointer(to=mask).unsafe_bitcast[NoneType](),
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]](),
                )
                _ = mask

        _ = external_call["kill", c_int](getpid(), sig)
        # Unreachable safety fallback if kill() did not terminate immediately
        external_call["_exit", NoneType](c_int(128) + sig)


def _fiber_fault_handler(
    sig: c_int,
    info: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    uctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
):
    """Async-signal-safe `SA_SIGINFO | SA_ONSTACK` fault handler.

    Reads ONLY the lock-free cached `_GuardRegistry*` atomic pointer (zero
    CompilerRT mutex/malloc), decodes `ucontext_t` registers, emits a bounded
    `fp`-chain backtrace (`depth <= 32`) to stderr, then restores `SIG_DFL` and
    re-raises `kill(getpid(), sig)` to preserve OS core dumps.
    """
    var fault_addr: UInt = 0
    if case .some(info_ptr) = info:
        var addr_slot = (
            info_ptr.unsafe_bitcast[UInt8]()
            .unsafe_offset(_SI_ADDR_OFFSET_BYTES)
            .unsafe_bitcast[UInt]()
        )
        fault_addr = addr_slot[]

    var regs = _decode_ucontext_regs(uctx)
    var pc = regs[0]
    var sp = regs[1]
    var fp = regs[2]
    var lr = regs[3]

    var matched = False
    var matched_lo: UInt = 0
    var matched_hi: UInt = 0
    var matched_top: UInt = 0

    if case .some(reg) = _get_cached_guard_registry():
        var cur = Pointer(to=reg[].head_chunk).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var chunks_walked = 0
        while chunks_walked < _GUARD_MAX_WALK_CHUNKS:
            chunks_walked += 1
            for i in range(_GUARD_CHUNK_SLOTS):
                var s1 = cur[].entries[i].seq.load[ordering=.acquire]()
                if (s1 & _GUARD_STATE_MASK) == _GUARD_STATE_READY:
                    var lo = cur[].entries[i].guard_lo.load[ordering=.relaxed]()
                    var hi = cur[].entries[i].guard_hi.load[ordering=.relaxed]()
                    var top = (
                        cur[].entries[i].stack_top.load[ordering=.relaxed]()
                    )
                    fence[ordering=.acquire]()
                    var s2 = cur[].entries[i].seq.load[ordering=.acquire]()
                    if s2 == s1 and fault_addr >= lo and fault_addr < hi:
                        matched = True
                        matched_lo = lo
                        matched_hi = hi
                        matched_top = top
                        break
            if matched:
                break
            var nxt_addr = cur[].next.load[ordering=.acquire]()
            if nxt_addr == 0 or (nxt_addr & UInt(7)) != 0:
                break
            cur = MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(nxt_addr)
            )

    # Flush primary fault header FIRST so core diagnostics survive even a wild FP
    var hdr = Array[UInt8, 512](fill=UInt8(0))
    var pos = 0
    if matched:
        _buf_append_str(hdr, pos, "PERNO FIBER STACK OVERFLOW: sig=")
        _buf_append_int(hdr, pos, Int(sig))
        _buf_append_str(hdr, pos, " fault_addr=")
        _buf_append_hex(hdr, pos, fault_addr)
        _buf_append_str(hdr, pos, " guard=[")
        _buf_append_hex(hdr, pos, matched_lo)
        _buf_append_str(hdr, pos, ", ")
        _buf_append_hex(hdr, pos, matched_hi)
        _buf_append_str(hdr, pos, ") stack_top=")
        _buf_append_hex(hdr, pos, matched_top)
        _buf_append_str(hdr, pos, " pc=")
        _buf_append_hex(hdr, pos, pc)
        _buf_append_str(hdr, pos, " sp=")
        _buf_append_hex(hdr, pos, sp)
        _buf_append_str(hdr, pos, " fp=")
        _buf_append_hex(hdr, pos, fp)
        if lr != 0:
            _buf_append_str(hdr, pos, " lr=")
            _buf_append_hex(hdr, pos, lr)
        _buf_append_str(hdr, pos, "\n")
    else:
        _buf_append_str(hdr, pos, "PERNO FIBER FAULT: sig=")
        _buf_append_int(hdr, pos, Int(sig))
        _buf_append_str(hdr, pos, " fault_addr=")
        _buf_append_hex(hdr, pos, fault_addr)
        _buf_append_str(hdr, pos, " pc=")
        _buf_append_hex(hdr, pos, pc)
        _buf_append_str(hdr, pos, " sp=")
        _buf_append_hex(hdr, pos, sp)
        _buf_append_str(hdr, pos, " fp=")
        _buf_append_hex(hdr, pos, fp)
        if lr != 0:
            _buf_append_str(hdr, pos, " lr=")
            _buf_append_hex(hdr, pos, lr)
        _buf_append_str(hdr, pos, " (outside registered fiber guards)\n")

    _write_stderr_raw(hdr.unsafe_ptr(), pos)

    # Emit bounded async-signal-safe frame-pointer backtrace (depth <= 32)
    var bt = Array[UInt8, 1536](fill=UInt8(0))
    var bpos = 0
    _buf_append_str(bt, bpos, "PERNO BACKTRACE: #0 pc=")
    _buf_append_hex(bt, bpos, pc)
    _buf_append_str(bt, bpos, " fp=")
    _buf_append_hex(bt, bpos, fp)
    _buf_append_str(bt, bpos, "\n")

    var cur_fp = fp
    var min_fp: UInt = 0
    var max_fp: UInt = 0
    var can_walk = False
    if matched and matched_top > matched_hi + UInt(16):
        # Strictly stay within readable fiber stack pages [matched_hi, matched_top)
        min_fp = matched_hi
        max_fp = matched_top - UInt(16)
        can_walk = True
    elif not matched and sp >= UInt(4096):
        min_fp = sp
        max_fp = sp + UInt(1_048_576)
        can_walk = True

    if can_walk:
        for depth in range(1, 32):
            if cur_fp == 0 or (cur_fp & UInt(7)) != 0:
                break
            if cur_fp < min_fp or cur_fp > max_fp:
                break
            var frame_ptr = MutPointer[UInt, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(cur_fp)
            )
            var next_fp = frame_ptr[unsafe_offset=0]
            var ret_pc = frame_ptr[unsafe_offset=1]
            if ret_pc == 0:
                break
            _buf_append_str(bt, bpos, "  #")
            _buf_append_int(bt, bpos, depth)
            _buf_append_str(bt, bpos, " pc=")
            _buf_append_hex(bt, bpos, ret_pc)
            _buf_append_str(bt, bpos, " fp=")
            _buf_append_hex(bt, bpos, cur_fp)
            _buf_append_str(bt, bpos, "\n")
            if next_fp <= cur_fp:
                break
            cur_fp = next_fp

    _write_stderr_raw(bt.unsafe_ptr(), bpos)
    _restore_sig_dfl_and_reraise(sig)


# ===-----------------------------------------------------------------------===#
# Public `sigaltstack` & `sigaction` Installation Helpers
# ===-----------------------------------------------------------------------===#


def _install_thread_sigaltstack_saving_prev(
    mut prev_stack: stack_t,
) raises -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
    """Allocates and activates a `SIGSTKSZ_BYTES` alternate signal stack, saving `prev_stack`.
    """
    var alt_alloc = alloc(Layout[UInt8](length=SIGSTKSZ_BYTES))
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sp_ptr = (
            alt_alloc.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var old_ptr = (
            Pointer(to=prev_stack)
            .unsafe_bitcast[stack_t]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var rc: c_int
        comptime if CompilationTarget.is_macos():
            var st_m = stack_macos_t()
            st_m.ss_sp = sp_ptr
            st_m.ss_size = c_size_t(SIGSTKSZ_BYTES)
            st_m.ss_flags = c_int(0)
            rc = sigaltstack(
                Optional(
                    Pointer(to=st_m)
                    .unsafe_bitcast[stack_t]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                ),
                Optional(old_ptr),
            )
            _ = st_m
        else:
            var st_l = stack_linux_t()
            st_l.ss_sp = sp_ptr
            st_l.ss_flags = c_int(0)
            st_l.ss_size = c_size_t(SIGSTKSZ_BYTES)
            rc = sigaltstack(
                Optional(
                    Pointer(to=st_l)
                    .unsafe_bitcast[stack_t]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                ),
                Optional(old_ptr),
            )
            _ = st_l
        if rc != 0:
            var err = IoError.from_errno(errno_val())
            dealloc(alt_alloc^)
            raise err.to_error()
    return (
        alt_alloc^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _restore_thread_sigaltstack(mut prev_stack: stack_t, has_prev: Bool):
    """Restores a saved previous `sigaltstack` (or disables altstack if none).
    """
    comptime if CompilationTarget.is_macos():
        if has_prev:
            var prev_m = Pointer(to=prev_stack).unsafe_bitcast[stack_macos_t]()
            if (
                (prev_m[].ss_flags & SS_DISABLE) == 0
                and Bool(prev_m[].ss_sp)
                and Int(prev_m[].ss_size) > 0
            ):
                var restore = stack_macos_t()
                restore.ss_sp = prev_m[].ss_sp
                restore.ss_size = prev_m[].ss_size
                restore.ss_flags = prev_m[].ss_flags & ~SS_ONSTACK
                var rp = (
                    Pointer(to=restore)
                    .unsafe_bitcast[stack_t]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _ = sigaltstack(Optional(rp), None)
                _ = restore
                return
        var dm = stack_macos_t()
        dm.ss_flags = SS_DISABLE
        var dp = (
            Pointer(to=dm)
            .unsafe_bitcast[stack_t]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _ = sigaltstack(Optional(dp), None)
        _ = dm
    elif CompilationTarget.is_linux():
        if has_prev:
            var prev_l = Pointer(to=prev_stack).unsafe_bitcast[stack_linux_t]()
            if (
                (prev_l[].ss_flags & SS_DISABLE) == 0
                and Bool(prev_l[].ss_sp)
                and Int(prev_l[].ss_size) > 0
            ):
                var restore = stack_linux_t()
                restore.ss_sp = prev_l[].ss_sp
                restore.ss_flags = prev_l[].ss_flags & ~SS_ONSTACK
                restore.ss_size = prev_l[].ss_size
                var rp = (
                    Pointer(to=restore)
                    .unsafe_bitcast[stack_t]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _ = sigaltstack(Optional(rp), None)
                _ = restore
                return
        var dl = stack_linux_t()
        dl.ss_flags = SS_DISABLE
        var dp = (
            Pointer(to=dl)
            .unsafe_bitcast[stack_t]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _ = sigaltstack(Optional(dp), None)
        _ = dl


def setup_thread_sigaltstack() raises -> (
    MutPointer[UInt8, MutUnsafeUntrackedOrigin]
):
    """Allocates and activates a `SIGSTKSZ_BYTES` alternate signal stack on this thread.
    """
    var ignored_prev = stack_t()
    return _install_thread_sigaltstack_saving_prev(ignored_prev)


def install_fiber_signal_handler() raises:
    """Installs `SA_ONSTACK | SA_SIGINFO` handlers for `SIGSEGV` and `SIGBUS`.

    Uses a 3-state atomic handshake (`UNINIT -> INSTALLING -> INSTALLED`) so
    concurrent callers wait until `sigaction` actually succeeds and failures
    reset back to `UNINIT`. Populates the lock-free `_GuardRegistry*` cache
    BEFORE registering handlers.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var reg_opt = _get_or_create_guard_registry()
        if case .some(reg) = reg_opt:
            while True:
                var st = reg[].handler_installed.load[ordering=.acquire]()
                if st == _HANDLER_INSTALLED:
                    return
                if st == _HANDLER_INSTALLING:
                    cpu_relax()
                    continue
                var expected = _HANDLER_UNINIT
                if reg[].handler_installed.compare_exchange[
                    success_ordering=.acquire_release,
                    failure_ordering=.acquire,
                ](expected, _HANDLER_INSTALLING):
                    break

        var handler_fn = _fiber_fault_handler
        var handler_addr = Pointer(to=handler_fn).unsafe_bitcast[UInt]()[]

        var err_code: Int32 = 0
        comptime if CompilationTarget.is_macos():
            var sa_m = sigaction_macos_t()
            sa_m.handler = handler_addr
            sa_m.sa_mask = sigset_macos_t()
            sa_m.sa_flags = SA_ONSTACK | SA_SIGINFO
            var act_ptr = (
                Pointer(to=sa_m)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if sigaction(SIGSEGV, Optional(act_ptr), None) != 0:
                err_code = errno_val()
            elif sigaction(SIGBUS, Optional(act_ptr), None) != 0:
                err_code = errno_val()
            _ = sa_m
        else:
            var sa_l = sigaction_linux_t()
            sa_l.handler = handler_addr
            sa_l.sa_mask = sigset_linux_t()
            sa_l.sa_flags = SA_ONSTACK | SA_SIGINFO
            sa_l._pad = 0
            sa_l.sa_restorer = 0
            var act_ptr = (
                Pointer(to=sa_l)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if sigaction(SIGSEGV, Optional(act_ptr), None) != 0:
                err_code = errno_val()
            elif sigaction(SIGBUS, Optional(act_ptr), None) != 0:
                err_code = errno_val()
            _ = sa_l

        if err_code != 0:
            if case .some(reg) = reg_opt:
                reg[].handler_installed.store[ordering=.release](
                    _HANDLER_UNINIT
                )
            raise IoError.from_errno(err_code).to_error()

        if case .some(reg) = reg_opt:
            reg[].handler_installed.store[ordering=.release](_HANDLER_INSTALLED)


# ===-----------------------------------------------------------------------===#
# `VirtualStack` & Multi-Size-Class `StackPool`
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _normalize_pooled_stack_bytes(usable_bytes: Int) -> Int:
    """Rounds requested stack size up to a pooled class (64 KiB / 256 KiB / 1 MiB) or raw > 1 MiB.
    """
    if usable_bytes <= FIBER_STACK_USABLE_BYTES:
        return FIBER_STACK_USABLE_BYTES
    if usable_bytes <= FIBER_STACK_MEDIUM_BYTES:
        return FIBER_STACK_MEDIUM_BYTES
    if usable_bytes <= FIBER_STACK_LARGE_BYTES:
        return FIBER_STACK_LARGE_BYTES
    return usable_bytes


struct VirtualStack(Defaultable, Deinitable, not Movable):
    """Mmap-backed fiber stack with bottom `mprotect(PROT_NONE)` guard page."""

    var _base: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _total_bytes: Int
    var _guard_bytes: Int
    var _usable_bytes: Int
    var _reg_chunk: Optional[MutPointer[_GuardChunk, MutUnsafeUntrackedOrigin]]
    var _reg_slot: Int

    def __init__(out self):
        self._base = None
        self._total_bytes = 0
        self._guard_bytes = 0
        self._usable_bytes = 0
        self._reg_chunk = None
        self._reg_slot = -1

    def __init__(out self, usable_bytes: Int) raises:
        self._base = None
        self._total_bytes = 0
        self._guard_bytes = 0
        self._usable_bytes = 0
        self._reg_chunk = None
        self._reg_slot = -1
        self.init_mapped(usable_bytes)

    def init_mapped(
        mut self, usable_bytes: Int = FIBER_STACK_USABLE_BYTES
    ) raises:
        if Bool(self._base):
            return
        var page_sz = os_page_size()
        if page_sz <= 0:
            page_sz = DEFAULT_OS_PAGE_SIZE
        var guard_sz = page_sz * FIBER_GUARD_PAGE_COUNT
        var req = usable_bytes if usable_bytes > 0 else FIBER_STACK_USABLE_BYTES
        var usable_sz = align_up(req, page_sz)
        var total = guard_sz + usable_sz

        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var mapped = mmap(
                None,
                total,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
            guard case .some(base_ptr) = mapped else:
                raise IoError.from_errno(errno_val()).to_error()

            if mprotect(base_ptr, guard_sz, PROT_NONE) != 0:
                var err = IoError.from_errno(errno_val())
                _ = munmap(base_ptr, total)
                raise err.to_error()

            self._base = Optional(base_ptr)
            self._guard_bytes = guard_sz
            self._usable_bytes = usable_sz
            self._total_bytes = total
            var lo = UInt(Int(base_ptr))
            var hi = lo + UInt(guard_sz)
            var top = (lo + UInt(total)) & ~UInt(15)
            if case .some(reg) = _get_or_create_guard_registry():
                var loc = reg[].register(lo, hi, top)
                self._reg_chunk = loc[0]
                self._reg_slot = loc[1]
        else:
            var fallback = alloc(Layout[UInt8](length=total))
            self._base = Optional(
                fallback
                ^.unsafe_leak()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            self._guard_bytes = guard_sz
            self._usable_bytes = usable_sz
            self._total_bytes = total

    @inline(.always)
    def is_mapped(self) -> Bool:
        return Bool(self._base)

    @inline(.always)
    def is_guard_registered(self) -> Bool:
        return Bool(self._reg_chunk) and self._reg_slot >= 0

    @inline(.always)
    def guard_base(self) -> UInt:
        if case .some(b) = self._base:
            return UInt(Int(b))
        return 0

    @inline(.always)
    def guard_end(self) -> UInt:
        if case .some(b) = self._base:
            return UInt(Int(b)) + UInt(self._guard_bytes)
        return 0

    @inline(.always)
    def stack_bottom(self) -> UInt:
        return self.guard_end()

    @inline(.always)
    def stack_top(self) -> UInt:
        if case .some(b) = self._base:
            return (UInt(Int(b)) + UInt(self._total_bytes)) & ~UInt(15)
        return 0

    @inline(.always)
    def top_aligned_ptr[
        T: AnyType
    ](self) -> Tuple[MutPointer[T, MutUnsafeUntrackedOrigin], UInt]:
        """Returns `(aligned_ptr, aligned_addr)` for `T` at stack top without `unsafe_from_address`.
        """
        comptime cb_align = align_of[T]() if align_of[T]() >= 16 else 16
        comptime align_mask = ~UInt(cb_align - 1)
        if case .some(b) = self._base:
            var base_u8 = b.unsafe_bitcast[UInt8]()
            var base_addr = UInt(Int(base_u8))
            var raw_top = (base_addr + UInt(self._total_bytes)) & ~UInt(15)
            var cb_addr = (raw_top - UInt(size_of[T]())) & align_mask
            var ptr = base_u8.unsafe_offset(
                Int(cb_addr - base_addr)
            ).unsafe_bitcast[T]()
            return (ptr, cb_addr)
        return (
            MutPointer[T, MutUnsafeUntrackedOrigin].unsafe_dangling(),
            UInt(0),
        )

    @inline(.always)
    def usable_bytes(self) -> Int:
        return self._usable_bytes

    @inline(.always)
    def guard_bytes(self) -> Int:
        return self._guard_bytes

    @inline(.always)
    def reclaim_pages(mut self):
        """Releases physical backing pages back to the OS via `madvise`."""
        guard case .some(b) = self._base else:
            return
        comptime if CompilationTarget.is_macos():
            var usable_ptr = (
                b.unsafe_bitcast[UInt8]()
                .unsafe_offset(self._guard_bytes)
                .unsafe_bitcast[NoneType]()
            )
            _ = madvise(usable_ptr, self._usable_bytes, MADV_FREE)
        elif CompilationTarget.is_linux():
            var usable_ptr = (
                b.unsafe_bitcast[UInt8]()
                .unsafe_offset(self._guard_bytes)
                .unsafe_bitcast[NoneType]()
            )
            _ = madvise(usable_ptr, self._usable_bytes, MADV_DONTNEED)

    def __deinit__(deinit self):
        if case .some(chunk) = self._reg_chunk:
            if self._reg_slot >= 0:
                if case .some(reg) = _get_cached_guard_registry():
                    reg[].unregister(chunk, self._reg_slot)
        if case .some(b) = self._base:
            comptime if (
                CompilationTarget.is_macos() or CompilationTarget.is_linux()
            ):
                _ = munmap(b, self._total_bytes)
            else:
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=b.unsafe_bitcast[UInt8](),
                        layout=Layout[UInt8](length=self._total_bytes),
                    )
                )


def _destroy_virtual_stack(
    stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
):
    stack.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=stack,
            layout=Layout[VirtualStack](length=1),
        )
    )


@inline(.never)
def _stack_pool_acquire_slow(
    pool: MutPointer[_StackPoolState, MutUnsafeUntrackedOrigin],
    usable_bytes: Int,
) raises -> MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]:
    """Cold `StackPool.acquire` path (large class pop or fresh `mmap`)."""
    var target_bytes = _normalize_pooled_stack_bytes(usable_bytes)

    comptime if FIBER_STACK_USABLE_BYTES < FIBER_STACK_MEDIUM_BYTES:
        if target_bytes == FIBER_STACK_MEDIUM_BYTES:
            if pool[]._len_256k > 0:
                if case .some(buf) = pool[]._buf_256k:
                    pool[]._len_256k -= 1
                    return buf.unsafe_offset(pool[]._len_256k)[]
    if target_bytes == FIBER_STACK_LARGE_BYTES:
        if pool[]._len_1m > 0:
            if case .some(buf) = pool[]._buf_1m:
                pool[]._len_1m -= 1
                return buf.unsafe_offset(pool[]._len_1m)[]

    var st_alloc = alloc(Layout[VirtualStack](length=1))
    var st_ptr = st_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_uninit() -> VirtualStack:
        return VirtualStack()

    st_ptr.unsafe_write(init_with=_mk_uninit)
    try:
        st_ptr[].init_mapped(target_bytes)
    except e:
        st_ptr.unsafe_deinit_pointee()
        dealloc(st_alloc^)
        raise e^
    _ = st_alloc^.unsafe_leak()
    pool[]._total_allocated += 1
    return st_ptr


@inline(.never)
def _stack_pool_release_slow(
    pool: MutPointer[_StackPoolState, MutUnsafeUntrackedOrigin],
    stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
):
    """Cold `StackPool.release` path (multi-class cache, `madvise` reclamation, or `munmap`).
    """
    var usable = stack[].usable_bytes()
    if usable == FIBER_STACK_USABLE_BYTES:
        if pool[]._len < pool[]._max_cached:
            stack[].reclaim_pages()
            pool[]._total_reclaimed += 1
            pool[]._buf.unsafe_offset(pool[]._len)[] = stack
            pool[]._len += 1
            return
        _destroy_virtual_stack(stack)
        return

    if usable == FIBER_STACK_MEDIUM_BYTES:
        if pool[]._len_256k < pool[]._max_cached:
            var buf = pool[]._ensure_buf_256k()
            if pool[]._len_256k >= pool[]._warm_watermark_256k:
                stack[].reclaim_pages()
                pool[]._total_reclaimed += 1
            buf.unsafe_offset(pool[]._len_256k)[] = stack
            pool[]._len_256k += 1
            return
        _destroy_virtual_stack(stack)
        return

    if usable == FIBER_STACK_LARGE_BYTES:
        if pool[]._len_1m < pool[]._max_cached:
            var buf = pool[]._ensure_buf_1m()
            var wm = pool[]._warm_watermark if pool[]._warm_watermark < 4 else 4
            if pool[]._len_1m >= wm:
                stack[].reclaim_pages()
                pool[]._total_reclaimed += 1
            buf.unsafe_offset(pool[]._len_1m)[] = stack
            pool[]._len_1m += 1
            return
        _destroy_virtual_stack(stack)
        return

    _destroy_virtual_stack(stack)


struct _StackPoolState(Deinitable, not Movable):
    """Heap-pinned backing state for a multi-size-class `StackPool`.

    Separated from `StackPool` so `CoreShard` can lazily own one persistent
    `_StackPoolState` across repeated `FiberExecutor` / `Runtime.run_fiber`
    invocations without leaking or unmapping warm stacks between calls (Gap 1.5).
    """

    var _buf: MutPointer[
        MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        MutUnsafeUntrackedOrigin,
    ]
    var _len: Int
    var _max_cached: Int
    var _warm_watermark: Int
    var _warm_watermark_256k: Int
    var _buf_256k: Optional[
        MutPointer[
            MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
            MutUnsafeUntrackedOrigin,
        ]
    ]
    var _len_256k: Int
    var _buf_1m: Optional[
        MutPointer[
            MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
            MutUnsafeUntrackedOrigin,
        ]
    ]
    var _len_1m: Int
    var _total_allocated: Int
    var _total_reclaimed: Int
    var _alt_stack: Optional[MutPointer[UInt8, MutUnsafeUntrackedOrigin]]
    var _prev_alt_stack: stack_t
    var _has_prev_alt_stack: Bool

    def __init__(
        out self,
        max_cached: Int = 64,
        warm_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
        warm_watermark_256k: Int = -1,
    ):
        var cap = max_cached if max_cached > 0 else 1
        var mem = alloc(
            Layout[MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]](
                length=cap
            )
        )
        self._buf = mem.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = mem^.unsafe_leak()
        self._len = 0
        self._max_cached = cap
        var wm = warm_watermark if warm_watermark >= 0 else 0
        self._warm_watermark = (
            wm if wm <= self._max_cached else self._max_cached
        )
        var wm_256k = (
            self._warm_watermark if warm_watermark_256k
            < 0 else warm_watermark_256k
        )
        self._warm_watermark_256k = (
            wm_256k if wm_256k <= self._max_cached else self._max_cached
        )
        self._buf_256k = None
        self._len_256k = 0
        self._buf_1m = None
        self._len_1m = 0
        self._total_allocated = 0
        self._total_reclaimed = 0
        self._alt_stack = None
        self._prev_alt_stack = stack_t()
        self._has_prev_alt_stack = False

    def _ensure_buf_256k(
        mut self,
    ) -> MutPointer[
        MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        MutUnsafeUntrackedOrigin,
    ]:
        if case .some(b) = self._buf_256k:
            return b
        var mem = alloc(
            Layout[MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]](
                length=self._max_cached
            )
        )
        var ptr = mem.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = mem^.unsafe_leak()
        self._buf_256k = Optional(ptr)
        return ptr

    def _ensure_buf_1m(
        mut self,
    ) -> MutPointer[
        MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        MutUnsafeUntrackedOrigin,
    ]:
        if case .some(b) = self._buf_1m:
            return b
        var mem = alloc(
            Layout[MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]](
                length=self._max_cached
            )
        )
        var ptr = mem.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = mem^.unsafe_leak()
        self._buf_1m = Optional(ptr)
        return ptr

    @inline(.always)
    def cached_count(self) -> Int:
        return self._len + self._len_256k + self._len_1m

    @inline(.always)
    def cached_count_for_size(self, usable_bytes: Int) -> Int:
        var target = _normalize_pooled_stack_bytes(usable_bytes)
        if target == FIBER_STACK_USABLE_BYTES:
            return self._len
        if target == FIBER_STACK_MEDIUM_BYTES:
            return self._len_256k
        if target == FIBER_STACK_LARGE_BYTES:
            return self._len_1m
        return 0

    @inline(.always)
    def warm_watermark(self) -> Int:
        return self._warm_watermark

    @inline(.always)
    def warm_watermark_256k(self) -> Int:
        return self._warm_watermark_256k

    @inline(.always)
    def total_allocated(self) -> Int:
        return self._total_allocated

    @inline(.always)
    def total_reclaimed(self) -> Int:
        return self._total_reclaimed

    def ensure_sigaltstack_installed(mut self) raises:
        if not Bool(self._alt_stack):
            var prev = stack_t()
            var alt_ptr = _install_thread_sigaltstack_saving_prev(prev)
            self._alt_stack = Optional(alt_ptr)
            self._prev_alt_stack = prev^
            self._has_prev_alt_stack = True
        install_fiber_signal_handler()

    @inline(.always)
    def acquire(
        mut self, usable_bytes: Int = FIBER_STACK_USABLE_BYTES
    ) raises -> MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]:
        if usable_bytes <= FIBER_STACK_USABLE_BYTES:
            if self._len > 0:
                self._len -= 1
                return self._buf.unsafe_offset(self._len)[]
        else:
            comptime if FIBER_STACK_USABLE_BYTES < FIBER_STACK_MEDIUM_BYTES:
                if (
                    usable_bytes <= FIBER_STACK_MEDIUM_BYTES
                    and self._len_256k > 0
                ):
                    if case .some(buf) = self._buf_256k:
                        self._len_256k -= 1
                        return buf.unsafe_offset(self._len_256k)[]
        return _stack_pool_acquire_slow(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            usable_bytes,
        )

    @inline(.always)
    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
    ):
        var usable = stack[].usable_bytes()
        if usable == FIBER_STACK_USABLE_BYTES:
            if self._len < self._warm_watermark:
                self._buf.unsafe_offset(self._len)[] = stack
                self._len += 1
                return
        else:
            comptime if FIBER_STACK_USABLE_BYTES < FIBER_STACK_MEDIUM_BYTES:
                if (
                    usable == FIBER_STACK_MEDIUM_BYTES
                    and self._len_256k < self._warm_watermark_256k
                ):
                    if case .some(buf) = self._buf_256k:
                        buf.unsafe_offset(self._len_256k)[] = stack
                        self._len_256k += 1
                        return
        _stack_pool_release_slow(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            stack,
        )

    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        reclaim: Bool,
    ):
        if reclaim:
            stack[].reclaim_pages()
            self._total_reclaimed += 1
        var usable = stack[].usable_bytes()
        if usable == FIBER_STACK_USABLE_BYTES and self._len < self._max_cached:
            self._buf.unsafe_offset(self._len)[] = stack
            self._len += 1
        elif (
            usable == FIBER_STACK_MEDIUM_BYTES
            and self._len_256k < self._max_cached
        ):
            var buf = self._ensure_buf_256k()
            buf.unsafe_offset(self._len_256k)[] = stack
            self._len_256k += 1
        elif (
            usable == FIBER_STACK_LARGE_BYTES
            and self._len_1m < self._max_cached
        ):
            var buf = self._ensure_buf_1m()
            buf.unsafe_offset(self._len_1m)[] = stack
            self._len_1m += 1
        else:
            _destroy_virtual_stack(stack)

    def reclaim_excess(mut self):
        for i in range(self._warm_watermark, self._len):
            self._buf.unsafe_offset(i)[][].reclaim_pages()
            self._total_reclaimed += 1
        if case .some(buf_m) = self._buf_256k:
            for i in range(self._warm_watermark_256k, self._len_256k):
                buf_m.unsafe_offset(i)[][].reclaim_pages()
                self._total_reclaimed += 1
        if case .some(buf_l) = self._buf_1m:
            var wm_l = self._warm_watermark if self._warm_watermark < 4 else 4
            for i in range(wm_l, self._len_1m):
                buf_l.unsafe_offset(i)[][].reclaim_pages()
                self._total_reclaimed += 1

    def __deinit__(deinit self):
        for i in range(self._len):
            _destroy_virtual_stack(self._buf.unsafe_offset(i)[])
        dealloc(
            Allocation(
                unsafe_owned_ptr=self._buf,
                layout=Layout[
                    MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]
                ](length=self._max_cached),
            )
        )
        if case .some(buf_m) = self._buf_256k:
            for i in range(self._len_256k):
                _destroy_virtual_stack(buf_m.unsafe_offset(i)[])
            dealloc(
                Allocation(
                    unsafe_owned_ptr=buf_m,
                    layout=Layout[
                        MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]
                    ](length=self._max_cached),
                )
            )
        if case .some(buf_l) = self._buf_1m:
            for i in range(self._len_1m):
                _destroy_virtual_stack(buf_l.unsafe_offset(i)[])
            dealloc(
                Allocation(
                    unsafe_owned_ptr=buf_l,
                    layout=Layout[
                        MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]
                    ](length=self._max_cached),
                )
            )
        if case .some(alt_ptr) = self._alt_stack:
            _restore_thread_sigaltstack(
                self._prev_alt_stack, self._has_prev_alt_stack
            )
            dealloc(
                Allocation(
                    unsafe_owned_ptr=alt_ptr,
                    layout=Layout[UInt8](length=SIGSTKSZ_BYTES),
                )
            )


struct StackPool(Deinitable, not Movable):
    """Per-shard multi-size-class pool of guard-protected `VirtualStack`s.

    Pools three size classes (`64 KiB`, `256 KiB`, `1 MiB`) with inline hot
    paths for both `64 KiB` and `256 KiB` stacks, configurable 256 KiB warm
    watermark (`warm_watermark_256k`), and lazy array allocation for
    medium/large classes. Supports both standalone owned pools and borrowed
    shard-persistent pools (`borrow_raw`).
    """

    var _state: MutPointer[_StackPoolState, MutUnsafeUntrackedOrigin]
    var _owned: Bool

    def __init__(
        out self,
        max_cached: Int = 64,
        warm_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
        warm_watermark_256k: Int = -1,
    ):
        var st = Self.alloc_raw_state(
            max_cached, warm_watermark, warm_watermark_256k
        )
        self._state = st.unsafe_bitcast[_StackPoolState]()
        self._owned = True

    def __init__(
        out self, *, borrowed_state: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ):
        self._state = borrowed_state.unsafe_bitcast[_StackPoolState]()
        self._owned = False

    @staticmethod
    def alloc_raw_state(
        max_cached: Int = 64,
        warm_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
        warm_watermark_256k: Int = -1,
    ) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        """Allocates a heap-pinned `_StackPoolState` for shard-persistent storage.
        """
        var st_alloc = alloc(Layout[_StackPoolState](length=1))
        var st_ptr = st_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk_state() {
            imm max_cached, imm warm_watermark, imm warm_watermark_256k
        } -> _StackPoolState:
            return _StackPoolState(
                max_cached, warm_watermark, warm_watermark_256k
            )

        st_ptr.unsafe_write(init_with=_mk_state)
        _ = st_alloc^.unsafe_leak()
        return st_ptr.unsafe_bitcast[NoneType]()

    @staticmethod
    def destroy_raw_state(
        raw_state: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Destroys and frees a `_StackPoolState` created via `alloc_raw_state`.
        """
        var st_ptr = raw_state.unsafe_bitcast[_StackPoolState]()
        st_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=st_ptr,
                layout=Layout[_StackPoolState](length=1),
            )
        )

    @staticmethod
    @inline(.always)
    def borrow_raw(
        raw_state: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) -> StackPool:
        """Creates a non-owning `StackPool` handle borrowing `raw_state`."""
        return StackPool(borrowed_state=raw_state)

    @inline(.always)
    def cached_count(self) -> Int:
        return self._state[].cached_count()

    @inline(.always)
    def cached_count_for_size(self, usable_bytes: Int) -> Int:
        return self._state[].cached_count_for_size(usable_bytes)

    @inline(.always)
    def warm_watermark(self) -> Int:
        return self._state[].warm_watermark()

    @inline(.always)
    def warm_watermark_256k(self) -> Int:
        return self._state[].warm_watermark_256k()

    @inline(.always)
    def total_allocated(self) -> Int:
        return self._state[].total_allocated()

    @inline(.always)
    def total_reclaimed(self) -> Int:
        return self._state[].total_reclaimed()

    def ensure_sigaltstack_installed(mut self) raises:
        """Installs thread `sigaltstack` (saving any prior altstack) and guard fault handler.
        """
        self._state[].ensure_sigaltstack_installed()

    @inline(.always)
    def acquire(
        mut self, usable_bytes: Int = FIBER_STACK_USABLE_BYTES
    ) raises -> MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]:
        return self._state[].acquire(usable_bytes)

    @inline(.always)
    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
    ):
        """Returns `stack` to the pool, invoking `madvise` lazily ONLY when
        the free cache exceeds `_warm_watermark` (zero syscalls on hot reuse).
        """
        self._state[].release(stack)

    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        reclaim: Bool,
    ):
        """Returns `stack` to the pool with explicit `madvise` reclamation control.
        """
        self._state[].release(stack, reclaim)

    def reclaim_excess(mut self):
        """Reclaims OS backing pages for cached stacks above warm watermarks."""
        self._state[].reclaim_excess()

    def __deinit__(deinit self):
        if self._owned:
            Self.destroy_raw_state(self._state.unsafe_bitcast[NoneType]())
