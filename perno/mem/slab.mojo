"""64 KiB-aligned per-shard `SlabAllocator` with wait-free `VyukovMpscQueue` remote frees."""

from std.collections import Array
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import align_of, size_of
from std.sys.defines import get_defined_bool

from perno.mem.arena import HugeArena, SEGMENT_64K_SIZE
from perno.sync.mpsc import PopResult, VyukovMpscNode, VyukovMpscQueue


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
    """

    var owner_shard_id: UInt16
    var size_class: UInt8
    var _pad0: UInt8
    var block_size: UInt32
    var local_free: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var owner_remote_queue: MutPointer[VyukovMpscQueue, MutUntrackedOrigin]
    var next_class_seg: Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]]
    var next_all_seg: Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]]
    var capacity: UInt32
    var free_count: UInt32
    var owner_hot_free: Optional[
        MutPointer[
            Optional[MutOpaquePointer[MutUntrackedOrigin]], MutUntrackedOrigin
        ]
    ]

    def __init__(
        out self,
        owner_shard_id: UInt16,
        size_class: UInt8,
        block_size: UInt32,
        capacity: UInt32,
        owner_remote_queue: MutPointer[VyukovMpscQueue, MutUntrackedOrigin],
        owner_hot_free: Optional[
            MutPointer[
                Optional[MutOpaquePointer[MutUntrackedOrigin]],
                MutUntrackedOrigin,
            ]
        ] = None,
    ):
        self.owner_shard_id = owner_shard_id
        self.size_class = size_class
        self._pad0 = 0
        self.block_size = block_size
        self.local_free = None
        self.owner_remote_queue = owner_remote_queue
        self.next_class_seg = None
        self.next_all_seg = None
        self.capacity = capacity
        self.free_count = capacity
        self.owner_hot_free = owner_hot_free

    def count_free(self) -> UInt32:
        """O(n) cold diagnostic returning exact free blocks currently owned by this segment (`0..capacity`).
        """
        var count: UInt32 = 0
        var cur = self.local_free
        while case .some(blk) = cur:
            count += 1
            var next_slot = MutPointer[
                Optional[MutOpaquePointer[MutUntrackedOrigin]],
                MutUntrackedOrigin,
            ](unsafe_from_address=Int(blk))
            cur = next_slot[]
        if case .some(hot_head_ptr) = self.owner_hot_free:
            var self_addr = UInt(Int(Pointer(to=self)))
            var hcur = hot_head_ptr[]
            while case .some(hblk) = hcur:
                if (UInt(Int(hblk)) & SLAB_SEGMENT_MASK) == self_addr:
                    count += 1
                var next_slot = MutPointer[
                    Optional[MutOpaquePointer[MutUntrackedOrigin]],
                    MutUntrackedOrigin,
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
        Optional[MutOpaquePointer[MutUntrackedOrigin]], SLAB_NUM_CLASSES
    ]
    var _class_heads: Array[
        Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]],
        SLAB_NUM_CLASSES,
    ]
    var _local_allocs: Int
    var _local_frees: Int
    var _all_segments_head: Optional[
        MutPointer[SegmentHeader, MutUntrackedOrigin]
    ]
    var _segment_count: Int
    var _remote_frees: Int
    var _remote_reclaimed: Int
    var arena: HugeArena
    var remote_free_queue: VyukovMpscQueue

    def __init__(out self):
        self.shard_id = 0
        self._hot_free = Array[
            Optional[MutOpaquePointer[MutUntrackedOrigin]], SLAB_NUM_CLASSES
        ](fill=None)
        self._class_heads = Array[
            Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._local_allocs = 0
        self._local_frees = 0
        self._all_segments_head = None
        self._segment_count = 0
        self._remote_frees = 0
        self._remote_reclaimed = 0
        self.arena = HugeArena()
        self.remote_free_queue = VyukovMpscQueue()

    def __init__(out self, shard_id: UInt16):
        self.shard_id = shard_id
        self._hot_free = Array[
            Optional[MutOpaquePointer[MutUntrackedOrigin]], SLAB_NUM_CLASSES
        ](fill=None)
        self._class_heads = Array[
            Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]],
            SLAB_NUM_CLASSES,
        ](fill=None)
        self._local_allocs = 0
        self._local_frees = 0
        self._all_segments_head = None
        self._segment_count = 0
        self._remote_frees = 0
        self._remote_reclaimed = 0
        self.arena = HugeArena()
        self.remote_free_queue = VyukovMpscQueue()

    @inline(.always)
    @staticmethod
    def segment_for_ptr(
        ptr: MutOpaquePointer[MutUntrackedOrigin],
    ) -> MutPointer[SegmentHeader, MutUntrackedOrigin]:
        var seg_addr = UInt(Int(ptr)) & SLAB_SEGMENT_MASK
        return MutPointer[SegmentHeader, MutUntrackedOrigin](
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

    @inline(.never)
    def _grow_class(
        mut self, cls: Int
    ) -> Optional[MutPointer[SegmentHeader, MutUntrackedOrigin]]:
        var seg_opt = self.arena.alloc_segment_64k()
        guard case .some(seg_raw) = seg_opt else:
            return None

        var block_sz = class_block_size(cls)
        var start_off = 128 if block_sz <= 128 else block_sz
        var cap = (SEGMENT_64K_SIZE - start_off) // block_sz
        var seg_hdr = seg_raw.unsafe_bitcast[SegmentHeader]()
        var queue_ptr = Pointer(to=self.remote_free_queue).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hot_ptr = (
            self._hot_free.unsafe_ptr()
            .unsafe_offset(cls)
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        seg_hdr.unsafe_write(
            SegmentHeader(
                self.shard_id,
                UInt8(cls),
                UInt32(block_sz),
                UInt32(cap),
                queue_ptr,
                Optional(hot_ptr),
            )
        )

        # Build local freelist backwards so first block pops first in cache order.
        var base_addr = UInt(Int(seg_raw))
        var head_link: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None
        var idx = cap - 1
        while idx >= 0:
            var blk_addr = base_addr + UInt(start_off + idx * block_sz)
            var next_slot = MutPointer[
                Optional[MutOpaquePointer[MutUntrackedOrigin]],
                MutUntrackedOrigin,
            ](unsafe_from_address=Int(blk_addr))
            next_slot[] = head_link
            head_link = MutOpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=Int(blk_addr)
            )
            idx -= 1

        seg_hdr[].local_free = head_link
        seg_hdr[].next_class_seg = self._class_heads[cls]
        self._class_heads[cls] = seg_hdr
        seg_hdr[].next_all_seg = self._all_segments_head
        self._all_segments_head = seg_hdr
        self._segment_count += 1
        return seg_hdr

    @inline(.always)
    def _refill_hot_from_segment(
        mut self, cls: Int, seg: MutPointer[SegmentHeader, MutUntrackedOrigin]
    ) -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
        """Moves `seg[].local_free` into `_hot_free[cls]` in O(1) and pops the head block.
        """
        var head_opt = seg[].local_free
        if case .some(blk) = head_opt:
            var blk_ptr = blk
            var next_slot = MutPointer[
                Optional[MutOpaquePointer[MutUntrackedOrigin]],
                MutUntrackedOrigin,
            ](unsafe_from_address=Int(blk_ptr))
            seg[].local_free = None
            self._hot_free.unsafe_ptr().unsafe_offset(cls)[] = next_slot[]
            comptime if Self.STATS:
                seg[].free_count -= 1
                self._local_allocs += 1
            return blk_ptr
        return None

    @inline(.always)
    def _push_to_segment(
        mut self,
        seg: MutPointer[SegmentHeader, MutUntrackedOrigin],
        ptr: MutOpaquePointer[MutUntrackedOrigin],
    ):
        var next_slot = MutPointer[
            Optional[MutOpaquePointer[MutUntrackedOrigin]],
            MutUntrackedOrigin,
        ](unsafe_from_address=Int(ptr))
        next_slot[] = seg[].local_free
        seg[].local_free = ptr
        comptime if Self.STATS:
            seg[].free_count += 1
            self._local_frees += 1

    @inline(.never)
    def _alloc_class_slow(
        mut self, cls: Int
    ) -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
        if cls < 0 or cls >= SLAB_NUM_CLASSES:
            return None

        # Walk segments in this class and refill `_hot_free[cls]` in O(1).
        var cur = self._class_heads[cls]
        while True:
            if case .some(seg_ptr) = cur:
                if Bool(seg_ptr[].local_free):
                    return self._refill_hot_from_segment(cls, seg_ptr)
                cur = seg_ptr[].next_class_seg
            else:
                break

        # Reclaim remote frees and retry class scan.
        if self.reclaim_remote_frees() > 0:
            cur = self._class_heads[cls]
            while True:
                if case .some(seg_ptr) = cur:
                    if Bool(seg_ptr[].local_free):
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
    ) -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
        """Allocates a block from size class `0..6` (`64..4096` B) via 2-hop `_hot_free[cls]`.
        """
        if cls >= 0 and cls < SLAB_NUM_CLASSES:
            var slot = self._hot_free.unsafe_ptr().unsafe_offset(cls)
            if case .some(blk) = slot[]:
                var blk_ptr = blk
                var next_slot = MutPointer[
                    Optional[MutOpaquePointer[MutUntrackedOrigin]],
                    MutUntrackedOrigin,
                ](unsafe_from_address=Int(blk_ptr))
                slot[] = next_slot[]
                comptime if Self.STATS:
                    Self.segment_for_ptr(blk_ptr)[].free_count -= 1
                    self._local_allocs += 1
                return blk_ptr
        return self._alloc_class_slow(cls)

    @inline(.always)
    def alloc_bytes(
        mut self, bytes: Int
    ) -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
        """Allocates at least `bytes` (`<= 4096`) from the local slab."""
        var cls = size_class_for_bytes(bytes)
        if cls < 0:
            return None
        return self.alloc_class(cls)

    @inline(.always)
    def alloc[
        T: AnyType
    ](mut self) -> Optional[MutPointer[T, MutUntrackedOrigin]]:
        """Allocates a slab block sized for `T` (`size_of[T]() <= 4096`)."""
        var ptr_opt = self.alloc_bytes(size_of[T]())
        if case .some(p) = ptr_opt:
            return p.unsafe_bitcast[T]()
        return None

    @staticmethod
    def free_remote_raw(ptr: MutOpaquePointer[MutUntrackedOrigin]):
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
        seg: MutPointer[SegmentHeader, MutUntrackedOrigin],
        ptr: MutOpaquePointer[MutUntrackedOrigin],
    ):
        # Overlay VyukovMpscNode at offset 0 of >=64B block
        var node = ptr.unsafe_bitcast[VyukovMpscNode]()
        node[].reset()
        seg[].owner_remote_queue[].push(node)
        self._remote_frees += 1

    @inline(.always)
    def free_class(
        mut self, cls: Int, ptr: MutOpaquePointer[MutUntrackedOrigin]
    ):
        """Fast known-class free pushing directly to `_hot_free[cls]` (zero `size_class` load).
        """
        var seg = Self.segment_for_ptr(ptr)
        if seg[].owner_shard_id == self.shard_id:
            if cls >= 0 and cls < SLAB_NUM_CLASSES:
                var slot = self._hot_free.unsafe_ptr().unsafe_offset(cls)
                var next_slot = MutPointer[
                    Optional[MutOpaquePointer[MutUntrackedOrigin]],
                    MutUntrackedOrigin,
                ](unsafe_from_address=Int(ptr))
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
    ](mut self, ptr: MutPointer[T, MutUntrackedOrigin]):
        """Fast typed free resolving size class at compile time (zero `size_class` load).
        """
        comptime cls = size_class_for_bytes(size_of[T]())
        comptime assert cls >= 0, (
            "SlabAllocator.free_typed[T]: size_of[T]() exceeds SLAB_MAX_BYTES"
            " (4096)"
        )
        self.free_class(cls, ptr.unsafe_bitcast[NoneType]())

    @inline(.always)
    def free(mut self, ptr: MutOpaquePointer[MutUntrackedOrigin]):
        """Frees `ptr` locally if owned by this shard, else pushes wait-free to owner MPSC.
        """
        var seg = Self.segment_for_ptr(ptr)
        if seg[].owner_shard_id == self.shard_id:
            self._push_to_segment(seg, ptr)
        else:
            self._free_remote(seg, ptr)

    @inline(.never)
    def reclaim_remote_frees(mut self) -> Int:
        """Drains this shard's single remote-free MPSC queue back into local freelists.
        """
        var count = 0
        while True:
            match self.remote_free_queue.try_pop():
                case .item(node_ptr):
                    var blk = node_ptr.unsafe_bitcast[NoneType]()
                    var seg = Self.segment_for_ptr(blk)
                    var next_slot = MutPointer[
                        Optional[MutOpaquePointer[MutUntrackedOrigin]],
                        MutUntrackedOrigin,
                    ](unsafe_from_address=Int(blk))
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
