"""64 KiB-aligned per-shard `SlabAllocator` with wait-free `VyukovMpscQueue` remote frees."""

from std.collections import Array, List
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import align_of, size_of
from std.sys.defines import get_defined_bool

from perno.mem.arena import HugeArena, SEGMENT_64K_SIZE
from perno.sync.mpsc import PopResult, VyukovMpscNode, VyukovMpscQueue
from perno.sys.arch import os_page_size


comptime SLAB_NUM_CLASSES: Int = 7
comptime SLAB_MIN_BYTES: Int = 64
comptime SLAB_MAX_BYTES: Int = 4096
comptime SLAB_SEGMENT_MASK: UInt = ~UInt(SEGMENT_64K_SIZE - 1)
comptime DEFAULT_SLAB_STATS: Bool = get_defined_bool[
    "PERNO_SLAB_STATS", False
]()
comptime ENABLE_SLAB_STATS: Bool = DEFAULT_SLAB_STATS


@inline(.always)
def size_class_for_bytes(bytes: Int) -> Int:
    """Returns size class index `0..6` for `bytes`, or `-1` if `> 4096`."""
    if bytes <= 64:
        return 0
    if bytes <= 128:
        return 1
    if bytes <= 256:
        return 2
    if bytes <= 512:
        return 3
    if bytes <= 1024:
        return 4
    if bytes <= 2048:
        return 5
    if bytes <= 4096:
        return 6
    return -1


@inline(.always)
def class_block_size(cls: Int) -> Int:
    """Returns block byte size (`64..4096`) for class index `0..6`."""
    return 64 << cls


@align(128)
struct SegmentHeader:
    """128-byte header placed at offset 0 of every 64 KiB-aligned slab segment.

    Any block pointer `p` within the segment recovers its `SegmentHeader` in
    one bitmask instruction: `MutPointer[SegmentHeader, ...](unsafe_from_address=Int(UInt(Int(p)) & SLAB_SEGMENT_MASK))`.

    Layout splits immutable remote-read fields into bytes `[0, 64)` and
    owner-mutated fields into bytes `[64, 128)` to eliminate 64B cache-line
    false sharing on Linux x86_64/ARM64 while preserving exact 128B ABI size.
    """

    # Bytes [0, 64): immutable after segment init (read by remote free paths).
    var owner_shard_id: UInt16
    var size_class: UInt8
    var _pad0: UInt8
    var block_size: UInt32
    var capacity: UInt32
    var _start_off: UInt32
    var owner_remote_queue: MutPointer[
        VyukovMpscQueue, MutUnsafeUntrackedOrigin
    ]
    var owner_hot_free: Optional[
        MutPointer[
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
            MutUnsafeUntrackedOrigin,
        ]
    ]
    var _line0_pad: Array[UInt64, 4]

    # Bytes [64, 128): owner-shard-private mutable state.
    var local_free: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var next_class_seg: Optional[
        MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
    ]
    var next_all_seg: Optional[
        MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
    ]
    var free_count: UInt32
    var bump_off: UInt32
    var bump_end: UInt32
    var _tmp_free: UInt32
    var _advised: UInt8
    var _reclaim_mark: UInt8

    def __init__(
        out self,
        owner_shard_id: UInt16,
        size_class: UInt8,
        block_size: UInt32,
        capacity: UInt32,
        owner_remote_queue: MutPointer[
            VyukovMpscQueue, MutUnsafeUntrackedOrigin
        ],
        owner_hot_free: Optional[
            MutPointer[
                Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                MutUnsafeUntrackedOrigin,
            ]
        ] = None,
        start_off: UInt32 = 128,
    ):
        self.owner_shard_id = owner_shard_id
        self.size_class = size_class
        self._pad0 = 0
        self.block_size = block_size
        self.capacity = capacity
        self._start_off = start_off
        self.owner_remote_queue = owner_remote_queue
        self.owner_hot_free = owner_hot_free
        self._line0_pad = Array[UInt64, 4](fill=UInt64(0))
        self.local_free = None
        self.next_class_seg = None
        self.next_all_seg = None
        self.free_count = capacity
        self.bump_off = start_off
        self.bump_end = start_off + capacity * block_size
        self._tmp_free = 0
        self._advised = 0
        self._reclaim_mark = 0

    @inline(.always)
    def has_available(self) -> Bool:
        return Bool(self.local_free) or self.bump_off < self.bump_end

    def count_free(self) -> UInt32:
        """O(n) cold diagnostic returning exact free blocks currently owned by this segment (`0..capacity`).
        """
        var count: UInt32 = 0
        if self.bump_off < self.bump_end and self.block_size > 0:
            count += (self.bump_end - self.bump_off) // self.block_size
        var cur = self.local_free
        while case .some(blk) = cur:
            count += 1
            var next_slot = MutPointer[
                Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                MutUnsafeUntrackedOrigin,
            ](unsafe_from_address=Int(blk))
            cur = next_slot[]
        if case .some(hot_head_ptr) = self.owner_hot_free:
            var self_addr = UInt(Int(Pointer(to=self)))
            var hcur = hot_head_ptr[]
            while case .some(hblk) = hcur:
                if (UInt(Int(hblk)) & SLAB_SEGMENT_MASK) == self_addr:
                    count += 1
                var next_slot = MutPointer[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ](unsafe_from_address=Int(hblk))
                hcur = next_slot[]
        return count


struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS](
    Defaultable, Deinitable, not Movable
):
    """Per-shard zero-lock local slab allocator with single MPSC remote-free queue.
    """

    # Pack hot shard-local metadata (2-hop `_hot_free` + shard_id) into the
    # leading cache line before `_class_heads`, `arena`, and `remote_free_queue`.
    var shard_id: UInt16
    var _hot_free: Array[
        Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]], SLAB_NUM_CLASSES
    ]
    var _class_heads: Array[
        Optional[MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]],
        SLAB_NUM_CLASSES,
    ]
    var _local_allocs: Int
    var _local_frees: Int
    var _all_segments_head: Optional[
        MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
    ]
    var _segment_count: Int
    var _remote_frees: Int
    var _remote_reclaimed: Int
    var _heap_overflow_allocs: Int
    var _heap_overflow_frees: Int
    var arena: HugeArena
    var remote_free_queue: VyukovMpscQueue

    def __init__(out self):
        self.shard_id = 0
        self._hot_free = Array[
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._class_heads = Array[
            Optional[MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._local_allocs = 0
        self._local_frees = 0
        self._all_segments_head = None
        self._segment_count = 0
        self._remote_frees = 0
        self._remote_reclaimed = 0
        self._heap_overflow_allocs = 0
        self._heap_overflow_frees = 0
        self.arena = HugeArena()
        self.remote_free_queue = VyukovMpscQueue()

    def __init__(out self, shard_id: UInt16):
        self.shard_id = shard_id
        self._hot_free = Array[
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._class_heads = Array[
            Optional[MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._local_allocs = 0
        self._local_frees = 0
        self._all_segments_head = None
        self._segment_count = 0
        self._remote_frees = 0
        self._remote_reclaimed = 0
        self._heap_overflow_allocs = 0
        self._heap_overflow_frees = 0
        self.arena = HugeArena()
        self.remote_free_queue = VyukovMpscQueue()

    @inline(.always)
    @staticmethod
    def segment_for_ptr(
        ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) -> MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]:
        var seg_addr = UInt(Int(ptr)) & SLAB_SEGMENT_MASK
        return MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(seg_addr)
        )

    @inline(.always)
    def segment_count(self) -> Int:
        return self._segment_count

    @inline(.always)
    def local_allocs(self) -> Int:
        return self._local_allocs

    @inline(.always)
    def local_frees(self) -> Int:
        return self._local_frees

    @inline(.always)
    def remote_frees(self) -> Int:
        return self._remote_frees

    @inline(.always)
    def remote_reclaimed(self) -> Int:
        return self._remote_reclaimed

    @inline(.always)
    def heap_overflow_allocs(self) -> Int:
        return self._heap_overflow_allocs

    @inline(.always)
    def heap_overflow_frees(self) -> Int:
        return self._heap_overflow_frees

    @inline(.never)
    def _grow_class(
        mut self, cls: Int
    ) -> Optional[MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]]:
        var seg_opt = self.arena.alloc_segment_64k()
        guard case .some(seg_raw) = seg_opt else:
            return None

        var block_sz = class_block_size(cls)
        var start_off = 128 if block_sz <= 128 else block_sz
        var cap = (SEGMENT_64K_SIZE - start_off) // block_sz
        var seg_hdr = seg_raw.unsafe_bitcast[SegmentHeader]()
        var queue_ptr = Pointer(to=self.remote_free_queue).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hot_ptr = (
            self._hot_free.unsafe_ptr()
            .unsafe_offset(cls)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        # Lazy bump cursor: do not touch all 64 KiB upfront; blocks are carved
        # page-by-page on demand in `_refill_hot_from_segment`.
        seg_hdr.unsafe_write(
            SegmentHeader(
                self.shard_id,
                UInt8(cls),
                UInt32(block_sz),
                UInt32(cap),
                queue_ptr,
                Optional(hot_ptr),
                UInt32(start_off),
            )
        )

        seg_hdr[].next_class_seg = self._class_heads[cls]
        self._class_heads[cls] = seg_hdr
        seg_hdr[].next_all_seg = self._all_segments_head
        self._all_segments_head = seg_hdr
        self._segment_count += 1
        return seg_hdr

    @inline(.always)
    def _refill_hot_from_segment(
        mut self,
        cls: Int,
        seg: MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin],
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Refills `_hot_free[cls]` from `seg[].local_free` or lazy bump cursor and returns 1 block.
        """
        var head_opt = seg[].local_free
        if case .some(blk) = head_opt:
            var blk_ptr = blk
            var next_slot = MutPointer[
                Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                MutUnsafeUntrackedOrigin,
            ](unsafe_from_address=Int(blk_ptr))
            seg[].local_free = None
            self._hot_free.unsafe_ptr().unsafe_offset(cls)[] = next_slot[]
            comptime if Self.STATS:
                seg[].free_count -= 1
                self._local_allocs += 1
            return blk_ptr

        var boff = Int(seg[].bump_off)
        var bend = Int(seg[].bump_end)
        if boff < bend:
            var block_sz = Int(seg[].block_size)
            var avail = (bend - boff) // block_sz
            # Carve ~16 KiB (1 Apple Silicon page / 4 Linux pages) at a time so
            # cold segments avoid faulting unused tail pages while keeping
            # Burst64 warm in `_hot_free[cls]`.
            var batch = 16384 // block_sz
            if batch < 16:
                batch = 16
            if batch > 256:
                batch = 256
            if batch > avail:
                batch = avail

            var base_addr = UInt(Int(seg))
            seg[].bump_off = UInt32(boff + batch * block_sz)
            seg[]._advised = 0

            var head_link: Optional[
                MutOpaquePointer[MutUnsafeUntrackedOrigin]
            ] = None
            var idx = batch - 1
            while idx >= 1:
                var blk_addr = base_addr + UInt(boff + idx * block_sz)
                var next_slot = MutPointer[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ](unsafe_from_address=Int(blk_addr))
                next_slot[] = head_link
                head_link = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(blk_addr)
                )
                idx -= 1

            self._hot_free.unsafe_ptr().unsafe_offset(cls)[] = head_link
            var first_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(base_addr + UInt(boff))
            )
            comptime if Self.STATS:
                seg[].free_count -= 1
                self._local_allocs += 1
            return first_ptr

        return None

    @inline(.always)
    def _push_to_segment(
        mut self,
        seg: MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin],
        ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        var next_slot = ptr.unsafe_bitcast[
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
        ]()
        next_slot[] = seg[].local_free
        seg[].local_free = ptr
        comptime if Self.STATS:
            seg[].free_count += 1
            self._local_frees += 1

    @inline(.never)
    def _alloc_class_slow(
        mut self, cls: Int
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        if cls < 0 or cls >= SLAB_NUM_CLASSES:
            return None

        # Walk segments in this class and refill `_hot_free[cls]` in O(1).
        var cur = self._class_heads[cls]
        while True:
            if case .some(seg_ptr) = cur:
                if seg_ptr[].has_available():
                    return self._refill_hot_from_segment(cls, seg_ptr)
                cur = seg_ptr[].next_class_seg
            else:
                break

        # Reclaim remote frees and retry class scan.
        if self.reclaim_remote_frees() > 0:
            cur = self._class_heads[cls]
            while True:
                if case .some(seg_ptr) = cur:
                    if seg_ptr[].has_available():
                        return self._refill_hot_from_segment(cls, seg_ptr)
                    cur = seg_ptr[].next_class_seg
                else:
                    break

        # Multi-segment growth: carve a fresh 64 KiB segment from HugeArena.
        var new_seg_opt = self._grow_class(cls)
        if case .some(new_seg) = new_seg_opt:
            return self._refill_hot_from_segment(cls, new_seg)
        return None

    @inline(.always)
    def alloc_class(
        mut self, cls: Int
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Allocates a block from size class `0..6` (`64..4096` B) via 2-hop `_hot_free[cls]`.
        """
        if cls >= 0 and cls < SLAB_NUM_CLASSES:
            var slot = self._hot_free.unsafe_ptr().unsafe_offset(cls)
            if case .some(blk) = slot[]:
                var blk_ptr = blk
                var next_slot = blk_ptr.unsafe_bitcast[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
                ]()
                slot[] = next_slot[]
                comptime if Self.STATS:
                    Self.segment_for_ptr(blk_ptr)[].free_count -= 1
                    self._local_allocs += 1
                return blk_ptr
        return self._alloc_class_slow(cls)

    @inline(.always)
    def alloc_bytes(
        mut self, bytes: Int
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Allocates at least `bytes` (`<= 4096`) from the local slab."""
        var cls = size_class_for_bytes(bytes)
        if cls < 0:
            return None
        return self.alloc_class(cls)

    @inline(.never)
    def _alloc_heap_overflow(
        mut self, bytes: Int
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        if bytes <= 0:
            return None
        var raw = alloc(
            Layout[UInt8, alignment=.of_bytes[64]()](length=bytes)
        ).unsafe_leak()
        self._heap_overflow_allocs += 1
        return raw.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.never)
    def _free_heap_overflow(
        mut self, ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin], bytes: Int
    ):
        if bytes <= 0:
            return
        dealloc(
            Allocation[UInt8, alignment=.of_bytes[64]()](
                unsafe_owned_ptr=ptr.unsafe_bitcast[UInt8](),
                layout=Layout[UInt8, alignment=.of_bytes[64]()](length=bytes),
            )
        )
        self._heap_overflow_frees += 1

    @inline(.always)
    def alloc_bytes_or_heap(
        mut self, bytes: Int
    ) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
        """Allocates `bytes` from the local slab (`<= 4096 B`) or cold 64B-aligned heap overflow (`> 4096 B`).
        """
        if bytes <= SLAB_MAX_BYTES:
            return self.alloc_bytes(bytes)
        return self._alloc_heap_overflow(bytes)

    @inline(.always)
    def free_bytes_or_heap(
        mut self, ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin], bytes: Int
    ):
        """Frees a pointer allocated via `alloc_bytes_or_heap(bytes)`."""
        if bytes <= SLAB_MAX_BYTES:
            self.free_class(size_class_for_bytes(bytes), ptr)
            return
        self._free_heap_overflow(ptr, bytes)

    @inline(.always)
    def alloc[
        T: AnyType
    ](mut self) -> Optional[MutPointer[T, MutUnsafeUntrackedOrigin]]:
        """Allocates a slab block sized for `T` (`size_of[T]() <= 4096`)."""
        var ptr_opt = self.alloc_bytes(size_of[T]())
        if case .some(p) = ptr_opt:
            return p.unsafe_bitcast[T]()
        return None

    @inline(.always)
    def alloc_or_heap[
        T: AnyType
    ](mut self) -> Optional[MutPointer[T, MutUnsafeUntrackedOrigin]]:
        """Allocates `T` from the local slab if `size_of[T]() <= 4096`, else heap overflow.
        """
        comptime if size_of[T]() <= SLAB_MAX_BYTES:
            return self.alloc[T]()
        else:
            var raw = alloc(Layout[T](length=1)).unsafe_leak()
            self._heap_overflow_allocs += 1
            return raw.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    @inline(.always)
    def free_or_heap[
        T: AnyType
    ](mut self, ptr: MutPointer[T, MutUnsafeUntrackedOrigin]):
        """Frees `ptr` allocated via `alloc_or_heap[T]()`."""
        comptime if size_of[T]() <= SLAB_MAX_BYTES:
            self.free_typed[T](ptr)
        else:
            dealloc(
                Allocation(
                    unsafe_owned_ptr=ptr,
                    layout=Layout[T](length=1),
                )
            )
            self._heap_overflow_frees += 1

    @staticmethod
    def free_remote_raw(ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        """Returns a slab block to its owner shard's remote-free MPSC queue without a local slab handle.

        Uses the 64 KiB `SegmentHeader` mask to locate `owner_remote_queue`,
        safe from any thread or destructor (e.g., `CoreMpscChannel.__deinit__`).
        """
        var seg = Self.segment_for_ptr(ptr)
        var node = ptr.unsafe_bitcast[VyukovMpscNode]()
        node[].reset()
        seg[].owner_remote_queue[].push(node)

    @inline(.never)
    def _free_remote(
        mut self,
        seg: MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin],
        ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        # Overlay VyukovMpscNode at offset 0 of >=64B block
        var node = ptr.unsafe_bitcast[VyukovMpscNode]()
        node[].reset()
        seg[].owner_remote_queue[].push(node)
        self._remote_frees += 1

    @inline(.always)
    def free_class(
        mut self, cls: Int, ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ):
        """Fast known-class free pushing directly to `_hot_free[cls]` (zero `size_class` load).
        """
        var seg = Self.segment_for_ptr(ptr)
        if Int(seg[].owner_remote_queue) == Int(
            Pointer(to=self.remote_free_queue)
        ):
            if cls >= 0 and cls < SLAB_NUM_CLASSES:
                var slot = self._hot_free.unsafe_ptr().unsafe_offset(cls)
                var next_slot = ptr.unsafe_bitcast[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
                ]()
                next_slot[] = slot[]
                slot[] = ptr
                comptime if Self.STATS:
                    seg[].free_count += 1
                    self._local_frees += 1
            else:
                self._push_to_segment(seg, ptr)
        else:
            self._free_remote(seg, ptr)

    @inline(.always)
    def free_typed[
        T: AnyType
    ](mut self, ptr: MutPointer[T, MutUnsafeUntrackedOrigin]):
        """Fast typed free resolving size class at compile time (zero `size_class` load).
        """
        comptime cls = size_class_for_bytes(size_of[T]())
        comptime assert cls >= 0, (
            "SlabAllocator.free_typed[T]: size_of[T]() exceeds SLAB_MAX_BYTES"
            " (4096)"
        )
        self.free_class(cls, ptr.unsafe_bitcast[NoneType]())

    @inline(.always)
    def free(mut self, ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        """Frees `ptr` locally if owned by this shard, else pushes wait-free to owner MPSC.
        """
        var seg = Self.segment_for_ptr(ptr)
        if Int(seg[].owner_remote_queue) == Int(
            Pointer(to=self.remote_free_queue)
        ):
            self._push_to_segment(seg, ptr)
        else:
            self._free_remote(seg, ptr)

    @inline(.always)
    def reclaim_remote_frees(mut self, budget: Int = 0) -> Int:
        """Drains this shard's single remote-free MPSC queue back into local freelists.

        Args:
            budget: Maximum items to drain (`<= 0` drains until empty).
        """
        if not self.remote_free_queue.has_pending_nonblocking():
            return 0
        return self._reclaim_remote_frees_slow(budget)

    @inline(.never)
    def _reclaim_remote_frees_slow(mut self, budget: Int) -> Int:
        var count = 0
        while budget <= 0 or count < budget:
            match self.remote_free_queue.try_pop():
                case .item(node_ptr):
                    var blk = node_ptr.unsafe_bitcast[NoneType]()
                    var seg = Self.segment_for_ptr(blk)
                    var next_slot = blk.unsafe_bitcast[
                        Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
                    ]()
                    next_slot[] = seg[].local_free
                    seg[].local_free = blk
                    comptime if Self.STATS:
                        seg[].free_count += 1
                    count += 1
                    self._remote_reclaimed += 1
                case .empty():
                    break
                case .retry_later():
                    # Avoid spinning on producer publication window
                    break
        return count

    @inline(.never)
    def reclaim_empty_segments(mut self, keep_one_chunk: Bool = False) -> Int:
        """Strictly cold-path reclamation of empty 64 KiB segments and 2 MiB chunks.

        Works identically for both `SlabAllocator[False]` (computing exact free
        counts in one O(free) sweep without touching the hot fast path) and
        `StatsSlabAllocator`. Completely empty 2 MiB `HugeArena` chunks are
        unmapped cleanly via `munmap` (avoiding Linux THP splitting); empty
        64 KiB segments inside partially live chunks have their blocks detached
        from `_hot_free[cls]`, bump cursor reset, and tail pages advised back to
        the OS via `MADV_FREE` (macOS) / `MADV_DONTNEED` (Linux).

        Args:
            keep_one_chunk: If `True`, keeps at least one arena chunk mapped
                (advising its empty segments' tail pages instead of unmapping).

        Returns:
            Number of empty 64 KiB segments reclaimed (unmapped or page-advised).
        """
        if self._segment_count == 0:
            return 0

        # 1. Drain all remote frees so cross-shard freed blocks are visible.
        _ = self.reclaim_remote_frees(0)

        # 2. Compute exact free count per segment in O(segments + free_blocks).
        var seg_cur = self._all_segments_head
        while case .some(seg) = seg_cur:
            seg[]._reclaim_mark = 0
            comptime if Self.STATS:
                seg[]._tmp_free = seg[].free_count
            else:
                var free_n: UInt32 = 0
                if seg[].bump_off < seg[].bump_end and seg[].block_size > 0:
                    free_n += (
                        seg[].bump_end - seg[].bump_off
                    ) // seg[].block_size
                var lcur = seg[].local_free
                while case .some(lblk) = lcur:
                    free_n += 1
                    var nslot = MutPointer[
                        Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                        MutUnsafeUntrackedOrigin,
                    ](unsafe_from_address=Int(lblk))
                    lcur = nslot[]
                seg[]._tmp_free = free_n
            seg_cur = seg[].next_all_seg

        comptime if not Self.STATS:
            for cls in range(SLAB_NUM_CLASSES):
                var hcur = self._hot_free.unsafe_ptr().unsafe_offset(cls)[]
                while case .some(hblk) = hcur:
                    Self.segment_for_ptr(hblk)[]._tmp_free += 1
                    var nslot = MutPointer[
                        Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                        MutUnsafeUntrackedOrigin,
                    ](unsafe_from_address=Int(hblk))
                    hcur = nslot[]

        var any_empty = False
        seg_cur = self._all_segments_head
        while case .some(seg) = seg_cur:
            if seg[]._tmp_free == seg[].capacity:
                seg[]._reclaim_mark = 1
                any_empty = True
            seg_cur = seg[].next_all_seg

        if not any_empty:
            return 0

        # 3. Identify 2 MiB chunks whose carved segments are ALL empty.
        var n_chunks = self.arena.chunk_count()
        var chunks_to_unmap = List[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        var remaining_chunks = n_chunks
        for ci in range(n_chunks):
            var cbase = self.arena.chunk_base_at(ci)
            var csize = self.arena.chunk_size_at(ci)
            var c_lo = UInt(Int(cbase))
            var c_hi = c_lo + UInt(csize)
            var total_in_chunk = 0
            var empty_in_chunk = 0
            seg_cur = self._all_segments_head
            while case .some(seg) = seg_cur:
                var s_addr = UInt(Int(seg))
                if s_addr >= c_lo and s_addr < c_hi:
                    total_in_chunk += 1
                    if seg[]._reclaim_mark == 1:
                        empty_in_chunk += 1
                seg_cur = seg[].next_all_seg
            if total_in_chunk > 0 and empty_in_chunk == total_in_chunk:
                if keep_one_chunk and remaining_chunks <= 1:
                    continue
                chunks_to_unmap.append(cbase)
                remaining_chunks -= 1
                seg_cur = self._all_segments_head
                while case .some(seg) = seg_cur:
                    var s_addr = UInt(Int(seg))
                    if s_addr >= c_lo and s_addr < c_hi:
                        seg[]._reclaim_mark = 2
                    seg_cur = seg[].next_all_seg

        # 4. Detach all blocks belonging to marked empty segments from `_hot_free[cls]`.
        for cls in range(SLAB_NUM_CLASSES):
            var slot_ptr = self._hot_free.unsafe_ptr().unsafe_offset(cls)
            var new_head: Optional[
                MutOpaquePointer[MutUnsafeUntrackedOrigin]
            ] = None
            var new_tail: Optional[
                MutOpaquePointer[MutUnsafeUntrackedOrigin]
            ] = None
            var hcur = slot_ptr[]
            while case .some(hblk) = hcur:
                var nslot = MutPointer[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ](unsafe_from_address=Int(hblk))
                var hnext = nslot[]
                if Self.segment_for_ptr(hblk)[]._reclaim_mark == 0:
                    nslot[] = None
                    if case .some(tail_blk) = new_tail:
                        var tslot = MutPointer[
                            Optional[
                                MutOpaquePointer[MutUnsafeUntrackedOrigin]
                            ],
                            MutUnsafeUntrackedOrigin,
                        ](unsafe_from_address=Int(tail_blk))
                        tslot[] = hblk
                    else:
                        new_head = hblk
                    new_tail = hblk
                hcur = hnext
            slot_ptr[] = new_head

        var reclaimed = 0

        # 5. Unlink segments in fully-empty chunks and unmap those chunks.
        if len(chunks_to_unmap) > 0:
            for cls in range(SLAB_NUM_CLASSES):
                var chead: Optional[
                    MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
                ] = None
                var ctail: Optional[
                    MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
                ] = None
                var cur = self._class_heads[cls]
                while case .some(seg) = cur:
                    var nxt = seg[].next_class_seg
                    if seg[]._reclaim_mark != 2:
                        seg[].next_class_seg = None
                        if case .some(tp) = ctail:
                            tp[].next_class_seg = seg
                        else:
                            chead = seg
                        ctail = seg
                    cur = nxt
                self._class_heads[cls] = chead

            var ahead: Optional[
                MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
            ] = None
            var atail: Optional[
                MutPointer[SegmentHeader, MutUnsafeUntrackedOrigin]
            ] = None
            seg_cur = self._all_segments_head
            while case .some(seg) = seg_cur:
                var nxt = seg[].next_all_seg
                if seg[]._reclaim_mark == 2:
                    self._segment_count -= 1
                    reclaimed += 1
                else:
                    seg[].next_all_seg = None
                    if case .some(tp) = atail:
                        tp[].next_all_seg = seg
                    else:
                        ahead = seg
                    atail = seg
                seg_cur = nxt
            self._all_segments_head = ahead

            for i in range(len(chunks_to_unmap)):
                _ = self.arena.release_chunk(chunks_to_unmap[i])

        # 6. Reset remaining empty 64 KiB segments in partially-live chunks and
        #    advise tail pages [seg_base + os_page_size, 64 KiB) back to the OS
        #    without touching page 0 (which hosts SegmentHeader).
        var page = os_page_size()
        seg_cur = self._all_segments_head
        while case .some(seg) = seg_cur:
            if seg[]._reclaim_mark == 1:
                seg[].local_free = None
                seg[].bump_off = seg[]._start_off
                if seg[]._advised == 0:
                    if SEGMENT_64K_SIZE > page:
                        var tail_ptr = MutOpaquePointer[
                            MutUnsafeUntrackedOrigin
                        ](unsafe_from_address=Int(UInt(Int(seg)) + UInt(page)))
                        _ = HugeArena.advise_pages_free(
                            tail_ptr, SEGMENT_64K_SIZE - page
                        )
                    seg[]._advised = 1
                    reclaimed += 1
                seg[]._reclaim_mark = 0
            seg_cur = seg[].next_all_seg

        return reclaimed

    def __deinit__(deinit self):
        # HugeArena.__deinit__ unmaps all 2 MiB chunks backing every 64 KiB segment.
        pass


comptime StatsSlabAllocator = SlabAllocator[STATS=True]


def verify_slab_abi():
    """Compile-time assertions verifying 128B `SegmentHeader` & 64 KiB mask invariants.
    """
    comptime assert size_of[SegmentHeader]() == 128
    comptime assert align_of[SegmentHeader]() == 128
    comptime assert SEGMENT_64K_SIZE == 65536
