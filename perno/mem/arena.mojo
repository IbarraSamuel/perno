"""2 MiB-aligned `HugeArena` and non-blocking `CancelQuarantine` (zero import of `core/linear`)."""

from std.math import align_up
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import CompilationTarget

from perno.core.header import IntrusiveOpHeader, OpStateCode
from perno.sys.arch import os_page_size
from perno.sys.linux_uring import IORING_CQE_F_MORE
from perno.sys.posix import (
    MADV_DONTNEED,
    MADV_FREE,
    MADV_HUGEPAGE,
    MAP_ANONYMOUS,
    MAP_PRIVATE,
    PROT_READ,
    PROT_WRITE,
    madvise,
    mmap,
    munmap,
)


comptime HUGE_CHUNK_SIZE: Int = 2 * 1024 * 1024  # 2 MiB
comptime SEGMENT_64K_SIZE: Int = 65536  # 64 KiB


@fieldwise_init
struct ArenaChunk(Copyable, Movable):
    """Owned virtual memory region mapped by `HugeArena`."""

    var base: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var size: Int


struct HugeArena(Defaultable, Deinitable, not Movable):
    """Virtual-memory arena allocating 2 MiB-aligned chunks (`MADV_HUGEPAGE` on Linux).
    """

    var _chunks: List[ArenaChunk]
    var _cur_base: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _cur_offset: Int
    var _cur_size: Int

    def __init__(out self):
        self._chunks = List[ArenaChunk]()
        self._cur_base = None
        self._cur_offset = 0
        self._cur_size = 0

    def alloc_aligned_chunk(
        mut self, size: Int = HUGE_CHUNK_SIZE, align: Int = HUGE_CHUNK_SIZE
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Maps a `size`-byte region strictly aligned to `align` (power of 2 >= page size).
        """
        if size <= 0 or align <= 0 or (align & (align - 1)) != 0:
            return None
        var page = os_page_size()
        var eff_align = align if align >= page else page
        var eff_size = align_up(size, page)
        var total = eff_size + eff_align

        var raw_opt = mmap(
            None,
            total,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
        guard case .some(raw_ptr) = raw_opt else:
            return None

        var raw_addr = UInt(Int(raw_ptr))
        var align_mask = UInt(eff_align - 1)
        var aligned_addr = (raw_addr + align_mask) & ~align_mask
        var head_trim = Int(aligned_addr - raw_addr)
        var tail_addr = aligned_addr + UInt(eff_size)
        var end_addr = raw_addr + UInt(total)
        var tail_trim = Int(end_addr - tail_addr)

        if head_trim > 0:
            _ = munmap(raw_ptr, head_trim)
        if tail_trim > 0:
            _ = munmap(
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(tail_addr)
                ),
                tail_trim,
            )

        var aligned_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(aligned_addr)
        )
        comptime if CompilationTarget.is_linux():
            _ = madvise(aligned_ptr, eff_size, MADV_HUGEPAGE)

        self._chunks.append(ArenaChunk(aligned_ptr, eff_size))
        return aligned_ptr

    def alloc_segment_64k(
        mut self,
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Carves a strictly 64 KiB-aligned 64 KiB segment from 2 MiB arena chunks.
        """
        if (
            not Bool(self._cur_base)
            or self._cur_offset + SEGMENT_64K_SIZE > self._cur_size
        ):
            var chunk_opt = self.alloc_aligned_chunk(
                HUGE_CHUNK_SIZE, HUGE_CHUNK_SIZE
            )
            guard case .some(chunk_ptr) = chunk_opt else:
                return None
            self._cur_base = chunk_ptr
            self._cur_offset = 0
            self._cur_size = HUGE_CHUNK_SIZE

        if case .some(base_ptr) = self._cur_base:
            var seg_addr = UInt(Int(base_ptr)) + UInt(self._cur_offset)
            self._cur_offset += SEGMENT_64K_SIZE
            return MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(seg_addr)
            )
        return None

    @inline(.always)
    def chunk_count(self) -> Int:
        return len(self._chunks)

    @inline(.always)
    def chunk_base_at(
        self, idx: Int
    ) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return self._chunks[idx].base

    @inline(.always)
    def chunk_size_at(self, idx: Int) -> Int:
        return self._chunks[idx].size

    @inline(.always)
    def total_mapped_bytes(self) -> Int:
        var total = 0
        for i in range(len(self._chunks)):
            total += self._chunks[i].size
        return total

    @inline(.never)
    @staticmethod
    def advise_pages_free(
        addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int
    ) -> Bool:
        """Cold-path advisory release of physical pages back to the OS."""
        if length <= 0:
            return False
        comptime if CompilationTarget.is_macos():
            return madvise(addr, length, MADV_FREE) == 0
        elif CompilationTarget.is_linux():
            return madvise(addr, length, MADV_DONTNEED) == 0
        else:
            return False

    @inline(.never)
    def release_chunk(
        mut self, base: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ) -> Bool:
        """Cold-path `munmap` of a completely empty arena chunk."""
        var target = UInt(Int(base))
        for i in range(len(self._chunks)):
            if UInt(Int(self._chunks[i].base)) == target:
                var chunk_base = self._chunks[i].base
                var chunk_size = self._chunks[i].size
                var last = len(self._chunks) - 1
                if i != last:
                    self._chunks[i] = self._chunks[last].copy()
                _ = self._chunks.pop()
                if case .some(cur_ptr) = self._cur_base:
                    if UInt(Int(cur_ptr)) == target:
                        self._cur_base = None
                        self._cur_offset = 0
                        self._cur_size = 0
                _ = munmap(chunk_base, chunk_size)
                return True
        return False

    def __deinit__(deinit self):
        for i in range(len(self._chunks)):
            _ = munmap(self._chunks[i].base, self._chunks[i].size)


comptime CleanupFn = def(
    MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
) thin -> None


@fieldwise_init
struct QuarantineEntry(Copyable, Movable):
    """Quarantined slab-allocated operation pointer and cleanup callback."""

    var header: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var cleanup_fn: CleanupFn
    var cleanup_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]


struct CancelQuarantine(Defaultable, Deinitable, not Movable):
    """Holds abandoned in-flight slab operations until kernel completions drain.
    """

    var _entries: List[QuarantineEntry]
    var _reaped_total: Int

    def __init__(out self):
        self._entries = List[QuarantineEntry]()
        self._reaped_total = 0

    @inline(.always)
    def len(self) -> Int:
        return len(self._entries)

    @inline(.always)
    def is_empty(self) -> Bool:
        return len(self._entries) == 0

    @inline(.always)
    def reaped_total(self) -> Int:
        return self._reaped_total

    def push(
        mut self,
        header: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        cleanup_fn: CleanupFn,
        cleanup_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Takes ownership of a slab-allocated `IntrusiveOpHeader` without moving it.
        """
        self._entries.append(QuarantineEntry(header, cleanup_fn, cleanup_ctx))

    def reap(mut self) -> Int:
        """Reclaims all quarantined operations whose state is `DONE`."""
        var reaped = 0
        var i = len(self._entries) - 1
        while i >= 0:
            var hdr = self._entries[i].header
            if (
                hdr[].state == OpStateCode.DONE
                and (hdr[].flags & IORING_CQE_F_MORE) == 0
            ):
                var fn_cb = self._entries[i].cleanup_fn
                var ctx = self._entries[i].cleanup_ctx
                var last_idx = len(self._entries) - 1
                if i != last_idx:
                    self._entries[i] = self._entries[last_idx].copy()
                _ = self._entries.pop()
                fn_cb(hdr, ctx)
                reaped += 1
                self._reaped_total += 1
            i -= 1
        return reaped

    def __deinit__(deinit self):
        var i = len(self._entries) - 1
        while i >= 0:
            var hdr = self._entries[i].header
            if (
                hdr[].state == OpStateCode.DONE
                and (hdr[].flags & IORING_CQE_F_MORE) == 0
            ):
                self._entries[i].cleanup_fn(hdr, self._entries[i].cleanup_ctx)
            i -= 1
