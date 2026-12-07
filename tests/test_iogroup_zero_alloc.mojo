"""Wave 1B Regression Suite (`P1-M5`, Gap 3.2):
Verifies all 6 `IoGroup.spawn` overloads allocate `_GroupTaskBox*` via
`CoreShard.slab` (`alloc_spy == 0` in steady state under `PERNO_REQUIRE_ALLOC_SPY=1`),
preserving concurrency caps, fail-fast, `wait_one`, and oversized (> 4096 B) /
non-shard heap fallback.
"""

from std.collections import Array
from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.os import getenv
from std.sys import inlined_assembly
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from perno.core.error import IoError
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.traits import Io, IoGroup, ProactorIo
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimProactor
from perno.sched.worker import CoreShard
from tests.support.alloc_spy_guard import assert_alloc_spy_required


struct _ThreadAllocSpy(Deinitable, not Movable):
    var active: Bool
    var _thread_spy: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self) raises:
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var preload_set = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not require_spy and not preload_set:
            self.active = False
            self._thread_spy = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        assert_alloc_spy_required(spy_active)
        self.active = spy_active
        self._thread_spy = thread_spy
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = (
                self._dl.value()
                .get_function[NoneType](
                    "perno_alloc_spy_thread_reset"
                ) if self._thread_spy else self._dl.value()
                .get_function[NoneType]("perno_alloc_spy_reset")
            )
            f()

    def count(self) raises -> UInt64:
        if not self.active:
            return UInt64(0)
        var f = (
            self._dl.value()
            .get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if self._thread_spy else self._dl.value()
            .get_function[UInt64]("perno_alloc_spy_count")
        )
        return f()


struct _SmallArg(Movable):
    var val: Int

    def __init__(out self, val: Int):
        self.val = val


struct _LargeArg(Movable):
    """Exceeds SLAB_MAX_BYTES (4096) to verify clean OS heap fallback."""

    var payload: Array[UInt8, 4200]
    var tag: Int

    def __init__(out self, tag: Int):
        self.payload = Array[UInt8, 4200](fill=UInt8(tag & 0xFF))
        self.tag = tag


def _run_all_6_overloads[I: Io](mut io: I) raises:
    var sum = 0
    var sum_ptr = Pointer(to=sum).unsafe_origin_cast[MutUntrackedOrigin]()
    var grp = IoGroup.for_io(io)

    # 1. spawn(io, arg^, raises IoError)
    def _fn_arg_ioerr(
        mut cio: I, var a: _SmallArg
    ) raises IoError {var sum_ptr}:
        cio.yield_now()
        sum_ptr[] += a.val

    grp.spawn(io, _SmallArg(1), _fn_arg_ioerr)

    # 2. spawn(io, arg^, raises Error)
    def _fn_arg_err(mut cio: I, var a: _SmallArg) raises {var sum_ptr}:
        cio.yield_now()
        sum_ptr[] += a.val

    grp.spawn(io, _SmallArg(2), _fn_arg_err)

    # 3. spawn(io, arg^, infallible)
    def _fn_arg_inf(mut cio: I, var a: _SmallArg) {var sum_ptr}:
        sum_ptr[] += a.val

    grp.spawn(io, _SmallArg(3), _fn_arg_inf)

    # 4. spawn(io, raises IoError)
    def _fn_ioerr(mut cio: I) raises IoError {var sum_ptr}:
        cio.yield_now()
        sum_ptr[] += 4

    grp.spawn(io, _fn_ioerr)

    # 5. spawn(io, raises Error)
    def _fn_err(mut cio: I) raises {var sum_ptr}:
        cio.yield_now()
        sum_ptr[] += 5

    grp.spawn(io, _fn_err)

    # 6. spawn(io, infallible)
    def _fn_inf(mut cio: I) {var sum_ptr}:
        sum_ptr[] += 6

    grp.spawn(io, _fn_inf)

    grp^.wait_all_raising(io)
    _ = sum_ptr
    assert_equal(sum, 1 + 2 + 3 + 4 + 5 + 6)


def test_iogroup_all_6_overloads_fiber_io_zero_alloc() raises:
    """Gap 3.2: All 6 `IoGroup.spawn` overloads on shard-backed `FiberIo` run
    with `alloc_spy == 0` in steady state."""
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUntrackedOrigin]()

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(
        mut io: FiberIo[DefaultProactor],
    ) raises {var spy_ptr}:
        # Warmup: populates shard StackPool and shard SlabAllocator segments
        for _ in range(2):
            _run_all_6_overloads(io)

        if spy_ptr[].active:
            spy_ptr[].reset()

        for _ in range(32):
            _run_all_6_overloads(io)

        if spy_ptr[].active:
            assert_equal(
                spy_ptr[].count(),
                UInt64(0),
                "all 6 IoGroup.spawn overloads on FiberIo must hit 0 allocs",
            )

    exec.run_fiber(_body)
    assert_true(shard.slab.segment_count() >= 1)
    _ = exec^
    _ = shard^
    _ = spy^


def test_iogroup_all_6_overloads_proactor_io_zero_alloc() raises:
    """Gap 3.2: All 6 `IoGroup.spawn` overloads on shard-backed `ProactorIo`
    run with `alloc_spy == 0` in steady state."""
    var spy = _ThreadAllocSpy()

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var io = ProactorIo(shard)

    # Warmup
    for _ in range(2):
        _run_all_6_overloads(io)

    if spy.active:
        spy.reset()

    for _ in range(32):
        _run_all_6_overloads(io)

    if spy.active:
        assert_equal(
            spy.count(),
            UInt64(0),
            "all 6 IoGroup.spawn overloads on ProactorIo must hit 0 allocs",
        )

    assert_true(shard.slab.segment_count() >= 1)
    _ = io^
    _ = shard^
    _ = spy^


def test_iogroup_oversized_heap_fallback_and_non_shard_io() raises:
    """Gap 3.2: Captures > 4096 B and non-shard `ProactorIo(sim)` fall back cleanly
    to OS heap without corrupting `SlabAllocator` or leaking."""
    # 1. Oversized > 4096 B arg on shard-backed FiberIo
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _oversized_body(mut io: FiberIo[SimProactor]) raises:
        var grp = IoGroup.for_io(io)
        var got_tag = 0
        var gp = Pointer(to=got_tag).unsafe_origin_cast[MutUntrackedOrigin]()

        def _big_task(
            mut cio: FiberIo[SimProactor], var a: _LargeArg
        ) raises {var gp}:
            cio.yield_now()
            gp[] = a.tag + Int(a.payload[4199])

        grp.spawn(io, _LargeArg(77), _big_task)
        grp^.wait_all_raising(io)
        _ = gp
        assert_equal(got_tag, 154)

    exec.run_fiber(_oversized_body)

    # 2. Non-shard ProactorIo(SimProactor)
    var sim = SimProactor(seed=UInt64(42))
    var sim_io = ProactorIo(sim)
    _run_all_6_overloads(sim_io)

    # 3. Concurrency cap & wait_one & fail-fast error propagation preserved
    def _cap_and_err(mut io: FiberIo[SimProactor]) raises:
        var grp = IoGroup.with_max_concurrency(io, 2)
        var acc = 0
        var ap = Pointer(to=acc).unsafe_origin_cast[MutUntrackedOrigin]()
        for i in range(6):

            def _step(
                mut cio: FiberIo[SimProactor], var a: _SmallArg
            ) raises IoError {var ap}:
                cio.yield_now()
                ap[] += a.val

            grp.spawn(io, _SmallArg(i + 1), _step)
        assert_true(grp.wait_one(io))
        grp^.wait_all(io)
        _ = ap
        assert_equal(acc, 21)

        var err_grp = IoGroup.for_io(io)

        def _fail(mut cio: FiberIo[SimProactor]) raises IoError:
            raise IoError.TIMED_OUT

        err_grp.spawn(io, _fail)
        with assert_raises():
            err_grp^.wait_all(io)

    exec.run_fiber(_cap_and_err)
    _ = sim_io^
    _ = sim^
    _ = exec^
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
