"""Shard-local, non-atomic, explicitly `!Send` reference-counted pointer (`LocalRc[T]`).

Designed exclusively for thread-per-core P-shard execution:
- Zero atomic instructions (`refcount += 1` / `refcount -= 1` are plain scalar
  integer operations with zero cache-line bouncing or bus locks).
- Explicitly `!Send` and `!Sync`: cannot be transferred or shared across shard
  threads, preventing accidental cross-thread data races on shard-local state.
- Satisfies `Copyable & Deinitable & Movable` so shard-local `Service` instances
  (for example HTTP/2 multiplexed stream handlers) can clone shared per-shard
  state (`ResponseScratchPool`, stream trackers, caches) at O(1) cost with zero
  heap allocations after initial construction.
"""

from std.memory import Allocation, Layout, MutPointer, Pointer, alloc, dealloc


struct _LocalRcBox[T: Movable & Deinitable](not Movable):
    """Heap-pinned control block storing a non-atomic strong count and payload.
    """

    var refcount: Int
    var value: Self.T

    def __init__(out self, var value: Self.T):
        self.refcount = 1
        self.value = value^


struct LocalRc[T: Movable & Deinitable](Copyable, Deinitable, Movable):
    """Non-atomic, explicitly `!Send` / `!Sync` shard-local reference-counted pointer.
    """

    var _ptr: MutPointer[_LocalRcBox[Self.T], MutUnsafeUntrackedOrigin]

    def __init__(out self, var value: Self.T):
        """Allocates a new control block on the heap with `strong_count() == 1`.
        """
        var allocation = alloc(Layout[_LocalRcBox[Self.T]].single())
        var ptr = allocation^.unsafe_leak()
        Pointer(to=ptr[].refcount).unsafe_write(1)
        Pointer(to=ptr[].value).unsafe_write(value^)
        self._ptr = ptr

    @inline(.always)
    def __init__(out self, *, copy: Self):
        """Clones the handle by incrementing the non-atomic strong count."""
        copy._ptr[].refcount += 1
        self._ptr = copy._ptr

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        """Transfers ownership without touching the strong count."""
        self._ptr = move._ptr

    @inline(.always)
    def __deinit__(deinit self):
        """Decrements the strong count and destroys/deallocates at zero."""
        var p = self._ptr
        p[].refcount -= 1
        if p[].refcount == 0:
            Pointer(to=p[].value).unsafe_deinit_pointee()
            dealloc(
                Allocation[_LocalRcBox[Self.T]](
                    unsafe_owned_ptr=p,
                    layout=Layout[_LocalRcBox[Self.T]].single(),
                )
            )

    @inline(.always)
    def get(ref self) -> ref[self] Self.T:
        """Returns a reference to the pointee tied to `self`'s origin."""
        return self._ptr[].value

    @inline(.always)
    def as_mut_ptr(mut self) -> MutPointer[Self.T, MutUnsafeUntrackedOrigin]:
        """Returns an untracked mutable pointer to the shard-local inner value.

        Caller is responsible for avoiding aliased mutable references on the
        same shard when `strong_count() > 1`.
        """
        return Pointer(to=self._ptr[].value).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.always)
    def get_mut_ptr(mut self) -> MutPointer[Self.T, MutUnsafeUntrackedOrigin]:
        """Alias for `as_mut_ptr()`."""
        return self.as_mut_ptr()

    @inline(.always)
    def strong_count(self) -> Int:
        """Returns the current non-atomic strong reference count (`>= 1`)."""
        return self._ptr[].refcount

    @inline(.always)
    def is_unique(self) -> Bool:
        """Returns `True` iff this handle is the sole owner (`strong_count() == 1`).
        """
        return self._ptr[].refcount == 1

    @inline(.always)
    def ptr_eq(self, other: Self) -> Bool:
        """Returns `True` iff `self` and `other` point to the same allocation.
        """
        return self._ptr == other._ptr

    @inline(.always)
    def try_unwrap(deinit self) -> Optional[Self.T]:
        """Moves out the inner value and frees the box iff `strong_count() == 1`.

        If other strong handles exist (`strong_count() > 1`), decrements the
        reference count for this consumed handle and returns `None`.
        """
        var p = self._ptr
        if p[].refcount == 1:
            var val = Pointer(to=p[].value).unsafe_take_pointee()
            dealloc(
                Allocation[_LocalRcBox[Self.T]](
                    unsafe_owned_ptr=p,
                    layout=Layout[_LocalRcBox[Self.T]].single(),
                )
            )
            return Optional(val^)
        p[].refcount -= 1
        return None
