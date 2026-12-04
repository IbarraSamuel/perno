"""Layer 1 VirtualStack, StackPool, guard pages, sigaltstack handler, and madvise reclamation.

Specifications:
  - Usable stack: `64 KiB` (`FIBER_STACK_USABLE_BYTES = 65536`), 16B-aligned `stack_top`.
  - Bottom guard page: `1 * os_page_size()` (`16 KiB` on Apple Silicon, `4 KiB` on Linux)
    protected via `mprotect(PROT_NONE)`.
  - `sigaltstack` (`SIGSTKSZ_BYTES`: `131072` on macOS, `32768` on Linux) + `SIGSEGV`/`SIGBUS`
    `SA_ONSTACK | SA_SIGINFO` handler emitting deterministic overflow diagnostics
    (`fault_addr` vs fiber guard & stack bounds) via async-signal-safe `write(2, ...)`
    before `_exit(139)`.
  - Page reclamation via `madvise` (`MADV_FREE` on macOS, `MADV_DONTNEED` on Linux).
"""

from std.atomic import Atomic
from std.collections import Array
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
from std.sys import CompilationTarget

from perno.core.error import IoError
from perno.sys.arch import os_page_size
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
    errno_val,
    madvise,
    mmap,
    mprotect,
    munmap,
    sigaction,
    sigaction_linux_t,
    sigaction_macos_t,
    sigaction_t,
    sigaltstack,
    sigset_t,
    stack_linux_t,
    stack_macos_t,
    stack_t,
)


comptime FIBER_STACK_USABLE_BYTES: Int = 65536
comptime FIBER_GUARD_PAGE_COUNT: Int = 1
comptime MAX_TRACKED_STACK_GUARDS: Int = 1024
comptime DEFAULT_WARM_STACK_WATERMARK: Int = 16

comptime _GUARD_REGISTRY_KEY: StaticString = "perno_fiber_guard_registry_v1"

comptime _SI_ADDR_OFFSET_BYTES: Int = (
    24 if CompilationTarget.is_macos() else 16
)


# ===-----------------------------------------------------------------------===#
# Async-Signal-Safe Guard Registry & Signal Formatting Helpers
# ===-----------------------------------------------------------------------===#


struct _GuardEntry(Defaultable, not Movable):
    var guard_lo: Atomic[UInt]
    var guard_hi: Atomic[UInt]
    var stack_top: Atomic[UInt]

    def __init__(out self):
        self.guard_lo = Atomic[UInt](UInt(0))
        self.guard_hi = Atomic[UInt](UInt(0))
        self.stack_top = Atomic[UInt](UInt(0))


struct _GuardRegistry(Defaultable, not Movable):
    var entries: Array[_GuardEntry, MAX_TRACKED_STACK_GUARDS]
    var handler_installed: Atomic[UInt8]

    def __init__(out self):
        self.entries = Array[_GuardEntry, MAX_TRACKED_STACK_GUARDS]()
        for i in range(MAX_TRACKED_STACK_GUARDS):
            self.entries[i].guard_lo = Atomic[UInt](UInt(0))
            self.entries[i].guard_hi = Atomic[UInt](UInt(0))
            self.entries[i].stack_top = Atomic[UInt](UInt(0))
        self.handler_installed = Atomic[UInt8](UInt8(0))

    def register(
        mut self, guard_lo: UInt, guard_hi: UInt, stack_top: UInt
    ) -> Int:
        for i in range(MAX_TRACKED_STACK_GUARDS):
            var expected = UInt(0)
            if self.entries[i].guard_lo.compare_exchange[
                success_ordering=.acquire_release,
                failure_ordering=.relaxed,
            ](expected, guard_lo):
                self.entries[i].guard_hi.store[ordering=.release](guard_hi)
                self.entries[i].stack_top.store[ordering=.release](stack_top)
                return i
        return -1

    def unregister(mut self, slot: Int):
        if slot >= 0 and slot < MAX_TRACKED_STACK_GUARDS:
            self.entries[slot].guard_hi.store[ordering=.relaxed](UInt(0))
            self.entries[slot].stack_top.store[ordering=.relaxed](UInt(0))
            self.entries[slot].guard_lo.store[ordering=.release](UInt(0))


def _init_guard_registry() -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
    var a = alloc(Layout[_GuardRegistry](length=1))
    var p = a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def _mk() -> _GuardRegistry:
        return _GuardRegistry()

    p.unsafe_write(init_with=_mk)
    _ = a^.unsafe_leak()
    return p.unsafe_bitcast[NoneType]()


def _destroy_guard_registry(
    ptr: Optional[MutOpaquePointer[MutUntrackedOrigin]],
):
    if case .some(p) = ptr:
        var typed = p.unsafe_bitcast[_GuardRegistry]()
        typed.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=typed,
                layout=Layout[_GuardRegistry](length=1),
            )
        )


@inline(.always)
def _get_or_create_guard_registry() -> (
    Optional[MutPointer[_GuardRegistry, MutUntrackedOrigin]]
):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var key = _GUARD_REGISTRY_KEY
        var p = external_call[
            "KGEN_CompilerRT_GetOrCreateGlobal",
            Optional[MutOpaquePointer[MutUntrackedOrigin]],
        ](key, _init_guard_registry, _destroy_guard_registry)
        if case .some(raw) = p:
            return raw.unsafe_bitcast[_GuardRegistry]()
    return None


@inline(.always)
def _get_guard_registry_or_null() -> (
    Optional[MutPointer[_GuardRegistry, MutUntrackedOrigin]]
):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var key = _GUARD_REGISTRY_KEY
        var span = key.as_bytes()
        var p = external_call[
            "KGEN_CompilerRT_GetGlobalOrNull",
            Optional[MutOpaquePointer[MutUntrackedOrigin]],
        ](span.unsafe_ptr(), len(span))
        if case .some(raw) = p:
            return raw.unsafe_bitcast[_GuardRegistry]()
    return None


@inline(.always)
def _write_stderr_raw(buf: MutPointer[UInt8, _], count: Int):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        _ = external_call["write", c_ssize_t](
            c_int(2),
            buf.unsafe_bitcast[NoneType](),
            c_size_t(count),
        )


@inline(.always)
def _buf_append_str(mut buf: Array[UInt8, 512], mut pos: Int, s: StaticString):
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        if pos >= 510:
            break
        buf[pos] = bytes[i]
        pos += 1


@inline(.always)
def _buf_append_hex(mut buf: Array[UInt8, 512], mut pos: Int, val: UInt):
    _buf_append_str(buf, pos, "0x")
    var started = False
    for shift_idx in range(16):
        var shift = UInt((15 - shift_idx) * 4)
        var nib = UInt8((val >> shift) & UInt(0xF))
        if nib != 0 or started or shift_idx == 15:
            started = True
            if pos >= 510:
                break
            buf[pos] = UInt8(48 + nib) if nib < 10 else UInt8(87 + nib)
            pos += 1


@inline(.always)
def _buf_append_int(mut buf: Array[UInt8, 512], mut pos: Int, val: Int):
    var v = val
    if v < 0:
        if pos < 510:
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
        if pos >= 510:
            break
        buf[pos] = digits[n - 1 - i]
        pos += 1


def _fiber_fault_handler(
    sig: c_int,
    info: Optional[MutOpaquePointer[MutUntrackedOrigin]],
    uctx: Optional[MutOpaquePointer[MutUntrackedOrigin]],
):
    """Async-signal-safe `SA_SIGINFO | SA_ONSTACK` fault handler for stack guard pages.
    """
    var fault_addr: UInt = 0
    if case .some(info_ptr) = info:
        var addr_slot = (
            info_ptr.unsafe_bitcast[UInt8]()
            .unsafe_offset(_SI_ADDR_OFFSET_BYTES)
            .unsafe_bitcast[UInt]()
        )
        fault_addr = addr_slot[]

    var matched = False
    var matched_lo: UInt = 0
    var matched_hi: UInt = 0
    var matched_top: UInt = 0

    if case .some(reg) = _get_guard_registry_or_null():
        for i in range(MAX_TRACKED_STACK_GUARDS):
            var lo = reg[].entries[i].guard_lo.load[ordering=.acquire]()
            if lo != 0:
                var hi = reg[].entries[i].guard_hi.load[ordering=.acquire]()
                var top = reg[].entries[i].stack_top.load[ordering=.acquire]()
                if fault_addr >= lo and fault_addr < hi:
                    matched = True
                    matched_lo = lo
                    matched_hi = hi
                    matched_top = top
                    break

    var msg = Array[UInt8, 512](fill=UInt8(0))
    var pos = 0
    if matched:
        _buf_append_str(msg, pos, "PERNO FIBER STACK OVERFLOW: sig=")
        _buf_append_int(msg, pos, Int(sig))
        _buf_append_str(msg, pos, " fault_addr=")
        _buf_append_hex(msg, pos, fault_addr)
        _buf_append_str(msg, pos, " guard=[")
        _buf_append_hex(msg, pos, matched_lo)
        _buf_append_str(msg, pos, ", ")
        _buf_append_hex(msg, pos, matched_hi)
        _buf_append_str(msg, pos, ") stack_top=")
        _buf_append_hex(msg, pos, matched_top)
        _buf_append_str(msg, pos, "\n")
    else:
        _buf_append_str(msg, pos, "PERNO FIBER FAULT: sig=")
        _buf_append_int(msg, pos, Int(sig))
        _buf_append_str(msg, pos, " fault_addr=")
        _buf_append_hex(msg, pos, fault_addr)
        _buf_append_str(msg, pos, " (outside registered fiber guards)\n")

    _write_stderr_raw(msg.unsafe_ptr(), pos)
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        external_call["_exit", NoneType](c_int(139))


# ===-----------------------------------------------------------------------===#
# Public `sigaltstack` & `sigaction` Installation Helpers
# ===-----------------------------------------------------------------------===#


def setup_thread_sigaltstack() raises -> MutPointer[UInt8, MutUntrackedOrigin]:
    """Allocates and activates a `SIGSTKSZ_BYTES` alternate signal stack on this thread.
    """
    var alt_alloc = alloc(Layout[UInt8](length=SIGSTKSZ_BYTES))
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sp_ptr = (
            alt_alloc.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                ),
                None,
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                ),
                None,
            )
            _ = st_l
        if rc != 0:
            var err = IoError.from_errno(errno_val())
            dealloc(alt_alloc^)
            raise err.to_error()
    return alt_alloc^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()


def install_fiber_signal_handler() raises:
    """Installs `SA_ONSTACK | SA_SIGINFO` handlers for `SIGSEGV` and `SIGBUS`.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        if case .some(reg) = _get_or_create_guard_registry():
            var expected = UInt8(0)
            if not reg[].handler_installed.compare_exchange[
                success_ordering=.acquire_release,
                failure_ordering=.acquire,
            ](expected, UInt8(1)):
                return

        var handler_fn = _fiber_fault_handler
        var handler_addr = Pointer(to=handler_fn).unsafe_bitcast[UInt]()[]

        comptime if CompilationTarget.is_macos():
            var sa_m = sigaction_macos_t()
            sa_m.handler = handler_addr
            sa_m.sa_mask = sigset_t()
            sa_m.sa_flags = SA_ONSTACK | SA_SIGINFO
            var act_ptr = (
                Pointer(to=sa_m)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            if sigaction(SIGSEGV, Optional(act_ptr), None) != 0:
                raise IoError.from_errno(errno_val()).to_error()
            if sigaction(SIGBUS, Optional(act_ptr), None) != 0:
                raise IoError.from_errno(errno_val()).to_error()
            _ = sa_m
        else:
            var sa_l = sigaction_linux_t()
            sa_l.handler = handler_addr
            sa_l.sa_mask = sigset_t()
            sa_l.sa_flags = SA_ONSTACK | SA_SIGINFO
            sa_l._pad = 0
            sa_l.sa_restorer = 0
            var act_ptr = (
                Pointer(to=sa_l)
                .unsafe_bitcast[sigaction_t]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            if sigaction(SIGSEGV, Optional(act_ptr), None) != 0:
                raise IoError.from_errno(errno_val()).to_error()
            if sigaction(SIGBUS, Optional(act_ptr), None) != 0:
                raise IoError.from_errno(errno_val()).to_error()
            _ = sa_l


# ===-----------------------------------------------------------------------===#
# `VirtualStack` & `StackPool`
# ===-----------------------------------------------------------------------===#


struct VirtualStack(Defaultable, Deinitable, not Movable):
    """64 KiB mmap-backed fiber stack with bottom `mprotect(PROT_NONE)` guard page.
    """

    var _base: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _total_bytes: Int
    var _guard_bytes: Int
    var _usable_bytes: Int
    var _reg_slot: Int

    def __init__(out self):
        self._base = None
        self._total_bytes = 0
        self._guard_bytes = 0
        self._usable_bytes = 0
        self._reg_slot = -1

    def __init__(out self, usable_bytes: Int) raises:
        self._base = None
        self._total_bytes = 0
        self._guard_bytes = 0
        self._usable_bytes = 0
        self._reg_slot = -1
        self.init_mapped(usable_bytes)

    def init_mapped(
        mut self, usable_bytes: Int = FIBER_STACK_USABLE_BYTES
    ) raises:
        if Bool(self._base):
            return
        var page_sz = os_page_size()
        if page_sz <= 0:
            page_sz = 16384 if CompilationTarget.is_apple_silicon() else 4096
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
                self._reg_slot = reg[].register(lo, hi, top)
        else:
            var fallback = alloc(Layout[UInt8](length=total))
            self._base = Optional(
                fallback
                ^.unsafe_leak()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            self._guard_bytes = guard_sz
            self._usable_bytes = usable_sz
            self._total_bytes = total

    @inline(.always)
    def is_mapped(self) -> Bool:
        return Bool(self._base)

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
        if self._reg_slot >= 0:
            if case .some(reg) = _get_guard_registry_or_null():
                reg[].unregister(self._reg_slot)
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


@inline(.never)
def _stack_pool_acquire_slow(
    pool: MutPointer[StackPool, MutUntrackedOrigin],
    usable_bytes: Int,
) raises -> MutPointer[VirtualStack, MutUntrackedOrigin]:
    """Cold `StackPool.acquire` path (allocates + `mmap`s a fresh `VirtualStack`).
    """
    var st_alloc = alloc(Layout[VirtualStack](length=1))
    var st_ptr = st_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def _mk_uninit() -> VirtualStack:
        return VirtualStack()

    st_ptr.unsafe_write(init_with=_mk_uninit)
    try:
        st_ptr[].init_mapped(usable_bytes)
    except e:
        st_ptr.unsafe_deinit_pointee()
        dealloc(st_alloc^)
        raise e^
    _ = st_alloc^.unsafe_leak()
    pool[]._total_allocated += 1
    return st_ptr


@inline(.never)
def _stack_pool_release_slow(
    pool: MutPointer[StackPool, MutUntrackedOrigin],
    stack: MutPointer[VirtualStack, MutUntrackedOrigin],
):
    """Cold `StackPool.release` path (`madvise` reclamation or `munmap` eviction).
    """
    if (
        stack[].usable_bytes() == FIBER_STACK_USABLE_BYTES
        and pool[]._len < pool[]._max_cached
    ):
        stack[].reclaim_pages()
        pool[]._total_reclaimed += 1
        pool[]._buf.unsafe_offset(pool[]._len)[] = stack
        pool[]._len += 1
    else:
        stack.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=stack,
                layout=Layout[VirtualStack](length=1),
            )
        )


struct StackPool(Deinitable, not Movable):
    """Per-shard pool of guard-protected 64 KiB `VirtualStack` instances."""

    var _buf: MutPointer[
        MutPointer[VirtualStack, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    var _len: Int
    var _max_cached: Int
    var _warm_watermark: Int
    var _total_allocated: Int
    var _total_reclaimed: Int
    var _alt_stack: Optional[MutPointer[UInt8, MutUntrackedOrigin]]

    def __init__(
        out self,
        max_cached: Int = 64,
        warm_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
    ):
        var cap = max_cached if max_cached > 0 else 1
        var mem = alloc(
            Layout[MutPointer[VirtualStack, MutUntrackedOrigin]](length=cap)
        )
        self._buf = mem.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        _ = mem^.unsafe_leak()
        self._len = 0
        self._max_cached = cap
        var wm = warm_watermark if warm_watermark >= 0 else 0
        self._warm_watermark = (
            wm if wm <= self._max_cached else self._max_cached
        )
        self._total_allocated = 0
        self._total_reclaimed = 0
        self._alt_stack = None

    @inline(.always)
    def cached_count(self) -> Int:
        return self._len

    @inline(.always)
    def warm_watermark(self) -> Int:
        return self._warm_watermark

    @inline(.always)
    def total_allocated(self) -> Int:
        return self._total_allocated

    @inline(.always)
    def total_reclaimed(self) -> Int:
        return self._total_reclaimed

    def ensure_sigaltstack_installed(mut self) raises:
        """Installs thread `sigaltstack` and process `SIGSEGV`/`SIGBUS` guard handler.
        """
        if not Bool(self._alt_stack):
            self._alt_stack = Optional(setup_thread_sigaltstack())
        install_fiber_signal_handler()

    @inline(.always)
    def acquire(
        mut self, usable_bytes: Int = FIBER_STACK_USABLE_BYTES
    ) raises -> MutPointer[VirtualStack, MutUntrackedOrigin]:
        if self._len > 0 and usable_bytes == FIBER_STACK_USABLE_BYTES:
            self._len -= 1
            return self._buf.unsafe_offset(self._len)[]
        return _stack_pool_acquire_slow(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            usable_bytes,
        )

    @inline(.always)
    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUntrackedOrigin],
    ):
        """Returns `stack` to the pool, invoking `madvise` lazily ONLY when
        the free cache exceeds `_warm_watermark` (zero syscalls on hot reuse).
        """
        if (
            self._len < self._warm_watermark
            and stack[].usable_bytes() == FIBER_STACK_USABLE_BYTES
        ):
            self._buf.unsafe_offset(self._len)[] = stack
            self._len += 1
            return
        _stack_pool_release_slow(
            Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](),
            stack,
        )

    def release(
        mut self,
        stack: MutPointer[VirtualStack, MutUntrackedOrigin],
        reclaim: Bool,
    ):
        """Returns `stack` to the pool with explicit `madvise` reclamation control.
        """
        if reclaim:
            stack[].reclaim_pages()
            self._total_reclaimed += 1
        if (
            stack[].usable_bytes() == FIBER_STACK_USABLE_BYTES
            and self._len < self._max_cached
        ):
            self._buf.unsafe_offset(self._len)[] = stack
            self._len += 1
        else:
            stack.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=stack,
                    layout=Layout[VirtualStack](length=1),
                )
            )

    def reclaim_excess(mut self):
        """Reclaims OS backing pages for cached stacks above `_warm_watermark`.
        """
        var n = self._len
        for i in range(self._warm_watermark, n):
            self._buf.unsafe_offset(i)[][].reclaim_pages()
            self._total_reclaimed += 1

    def __deinit__(deinit self):
        for i in range(self._len):
            var st = self._buf.unsafe_offset(i)[]
            st.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=st,
                    layout=Layout[VirtualStack](length=1),
                )
            )
        dealloc(
            Allocation(
                unsafe_owned_ptr=self._buf,
                layout=Layout[MutPointer[VirtualStack, MutUntrackedOrigin]](
                    length=self._max_cached
                ),
            )
        )
        if case .some(alt_ptr) = self._alt_stack:
            comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
                comptime if CompilationTarget.is_macos():
                    var dm = stack_macos_t()
                    dm.ss_flags = SS_DISABLE
                    var dp = (
                        Pointer(to=dm)
                        .unsafe_bitcast[stack_t]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    )
                    _ = sigaltstack(Optional(dp), None)
                    _ = dm
                else:
                    var dl = stack_linux_t()
                    dl.ss_flags = SS_DISABLE
                    var dp = (
                        Pointer(to=dl)
                        .unsafe_bitcast[stack_t]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    )
                    _ = sigaltstack(Optional(dp), None)
                    _ = dl
            dealloc(
                Allocation(
                    unsafe_owned_ptr=alt_ptr,
                    layout=Layout[UInt8](length=SIGSTKSZ_BYTES),
                )
            )
