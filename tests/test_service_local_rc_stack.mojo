"""Unit tests for `perno.mem.local_rc`, canonical `perno.service`, and `StackPool` 256 KiB fast-path."""

from std.builtin.rebind import rebind_var
from std.collections import List
from std.ffi import OwnedDLHandle
from std.memory import MutPointer, Pointer
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.error import IoError
from perno.core.stop import StopSource, StopToken
from perno.core.traits import LinearCancelable, Send, SendInt, Sync
from perno.fiber.stack_pool import (
    DEFAULT_WARM_STACK_WATERMARK,
    FIBER_STACK_LARGE_BYTES,
    FIBER_STACK_MEDIUM_BYTES,
    FIBER_STACK_USABLE_BYTES,
    StackPool,
    VirtualStack,
)
from perno.io.traits import EagerIo, Io
from perno.mem.local_rc import LocalRc
from perno.service import (
    IdentityLayer,
    Layer,
    LayeredMakeService,
    MakeService,
    MapErrorLayer,
    MapErrorService,
    MapRequestLayer,
    MapRequestService,
    MapResponseLayer,
    MapResponseService,
    ObserveLayer,
    ObserveService,
    PureService,
    Service,
    ServiceBuilder,
    SharedMakeService,
    StackLayer,
    StopCheckLayer,
    StopCheckService,
    TryService,
    layer_make_service,
    map_error,
    map_request,
    map_response,
    observe,
    service_fn,
    shared_make_service,
    stop_check,
    try_service_fn,
)
from tests.support.alloc_spy_guard import assert_alloc_spy_required


# ===-----------------------------------------------------------------------===#
# 1. LocalRc[T] Tests
# ===-----------------------------------------------------------------------===#


struct _DropCounter(Deinitable, Movable):
    var val: Int
    var drops: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self, val: Int, drops: MutPointer[Int, MutUntrackedOrigin]
    ):
        self.val = val
        self.drops = drops

    def __init__(out self, *, deinit move: Self):
        self.val = move.val
        self.drops = move.drops

    def __deinit__(deinit self):
        self.drops[] += 1


struct _ZeroSizedPayload(Deinitable, Movable):
    def __init__(out self):
        pass


def test_local_rc_lifecycle_mutation_and_try_unwrap() raises:
    var drops = 0
    var dp = Pointer(to=drops).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Basic creation, clone, move, ptr_eq, mutation through as_mut_ptr / get_mut_ptr
    var rc1 = LocalRc(_DropCounter(10, dp))
    assert_equal(rc1.strong_count(), 1)
    assert_true(rc1.is_unique())
    assert_equal(rc1.get().val, 10)

    var rc2 = rc1.copy()
    var rc3 = rc2.copy()
    assert_equal(rc1.strong_count(), 3)
    assert_equal(rc2.strong_count(), 3)
    assert_equal(rc3.strong_count(), 3)
    assert_false(rc1.is_unique())
    assert_true(rc1.ptr_eq(rc2))
    assert_true(rc2.ptr_eq(rc3))

    var other_drops = 0
    var odp = Pointer(to=other_drops).unsafe_origin_cast[MutUntrackedOrigin]()
    var other = LocalRc(_DropCounter(99, odp))
    assert_false(rc1.ptr_eq(other))
    _ = other^
    assert_equal(other_drops, 1)

    rc2.as_mut_ptr()[].val = 25
    assert_equal(rc1.get().val, 25)
    assert_equal(rc3.get().val, 25)

    rc1.get_mut_ptr()[].val += 17
    assert_equal(rc2.get().val, 42)

    # Move must not touch strong_count or drop payload
    var rc4 = rc3^
    assert_equal(rc1.strong_count(), 3)
    assert_equal(drops, 0)

    # Drop rc4 -> count drops to 2, payload still alive
    _ = rc4^
    assert_equal(rc1.strong_count(), 2)
    assert_equal(drops, 0)

    # try_unwrap while shared -> returns None, decrements refcount to 1, no drop
    var fail_unwrap = rc2^.try_unwrap()
    assert_false(Bool(fail_unwrap))
    assert_equal(rc1.strong_count(), 1)
    assert_true(rc1.is_unique())
    assert_equal(drops, 0)

    # try_unwrap while unique -> moves value out and frees box; drop happens when Optional dies
    var ok_unwrap = rc1^.try_unwrap()
    assert_true(Bool(ok_unwrap))
    if case .some(ref inner) = ok_unwrap:
        assert_equal(inner.val, 42)
    assert_equal(drops, 0)
    _ = ok_unwrap^
    assert_equal(drops, 1)

    # 2. Normal destruction on last handle drop
    var drops2 = 0
    var dp2 = Pointer(to=drops2).unsafe_origin_cast[MutUntrackedOrigin]()
    var a = LocalRc(_DropCounter(7, dp2))
    var b = a.copy()
    assert_equal(a.strong_count(), 2)
    _ = a^
    assert_equal(b.strong_count(), 1)
    assert_equal(drops2, 0)
    _ = b^
    assert_equal(drops2, 1)

    # 3. Zero-sized payload round-trip
    var z1 = LocalRc(_ZeroSizedPayload())
    var z2 = z1.copy()
    assert_equal(z1.strong_count(), 2)
    assert_false(Bool(z2^.try_unwrap()))
    assert_equal(z1.strong_count(), 1)
    var z_out = z1^.try_unwrap()
    assert_true(Bool(z_out))


def test_local_rc_trait_bounds_not_send_not_sync() raises:
    assert_true(conforms_to(LocalRc[Int], Copyable))
    assert_true(conforms_to(LocalRc[Int], Deinitable))
    assert_true(conforms_to(LocalRc[Int], Movable))
    assert_false(conforms_to(LocalRc[Int], Send))
    assert_false(conforms_to(LocalRc[Int], Sync))
    assert_false(conforms_to(LocalRc[SendInt], Send))
    assert_false(conforms_to(LocalRc[SendInt], Sync))


# ===-----------------------------------------------------------------------===#
# 2. Canonical `perno.service` Tests
# ===-----------------------------------------------------------------------===#


struct _SendCopyIntService(Copyable, Deinitable, Movable, Send, Service, Sync):
    comptime Request = Int
    comptime Response = Int
    comptime Error = IoError

    var scale: Int
    var call_count: Int

    def __init__(out self, scale: Int = 2):
        self.scale = scale
        self.call_count = 0

    def call[
        I: Io
    ](mut self, mut io: I, var req: Int, tok: StopToken) raises IoError -> Int:
        _ = io
        if tok.stop_requested():
            raise IoError.STOPPED
        self.call_count += 1
        return req * self.scale


struct _NonCopyService(Deinitable, Movable, Send, Service, Sync):
    comptime Request = Int
    comptime Response = Int
    comptime Error = IoError

    var bias: Int

    def __init__(out self, bias: Int):
        self.bias = bias

    def call[
        I: Io
    ](mut self, mut io: I, var req: Int, tok: StopToken) raises IoError -> Int:
        _ = io
        _ = tok
        return req + self.bias


struct _NonSendCopyLayer(Copyable, Deinitable, Layer, Movable):
    comptime Wrapped[S: Service] = S
    var _tag: LocalRc[Int]

    def __init__(out self, tag: Int):
        self._tag = LocalRc(tag)

    def layer[S: Service](deinit self, var inner: S) -> S:
        return inner^


struct _NonCopyLayer(Deinitable, Layer, Movable, Send, Sync):
    comptime Wrapped[S: Service] = S
    var tag: Int

    def __init__(out self, tag: Int):
        self.tag = tag

    def layer[S: Service](deinit self, var inner: S) -> S:
        return inner^


struct _SendOnlyLayer(Copyable, Deinitable, Layer, Movable, Send):
    """`Copyable + Send` but explicitly `!Sync` layer."""

    comptime Wrapped[S: Service] = S
    var tag: Int

    def __init__(out self, tag: Int):
        self.tag = tag

    def layer[S: Service](deinit self, var inner: S) -> S:
        return inner^


struct _NonCopyMakeService(Deinitable, MakeService, Movable, Send, Sync):
    comptime Svc = _SendCopyIntService

    var scale: Int

    def __init__(out self, scale: Int):
        self.scale = scale

    def make_service(mut self, shard_idx: Int) raises -> _SendCopyIntService:
        return _SendCopyIntService(self.scale + shard_idx)


struct _ShardTagService[S: Service](
    Copyable where conforms_to(S, Copyable),
    Deinitable where conforms_to(S, Deinitable),
    Movable,
    Service,
):
    """Shard-local (`!Send`) service holding `LocalRc[Int]` call counter + `shard_idx`.
    """

    comptime Request = Self.S.Request
    comptime Response = Int
    comptime Error = Self.S.Error

    var _inner: Self.S
    var _shard_idx: Int
    var _factor: Int
    var _local_hits: LocalRc[Int]

    def __init__(out self, var inner: Self.S, shard_idx: Int, factor: Int):
        comptime assert Self.S.Response == Int
        self._inner = inner^
        self._shard_idx = shard_idx
        self._factor = factor
        self._local_hits = LocalRc(0)

    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.S.Request, tok: StopToken
    ) raises Self.S.Error -> Int:
        comptime assert Self.S.Response == Int
        self._local_hits.as_mut_ptr()[] += 1
        var r = self._inner.call(io, req^, tok)
        return rebind_var[Int](r^) + self._shard_idx * self._factor

    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct _ShardTagLayer(Copyable, Deinitable, Layer, Movable, Send, Sync):
    comptime Wrapped[S: Service] = _ShardTagService[S]

    var factor: Int
    var default_shard: Int

    def __init__(out self, factor: Int, default_shard: Int = 0):
        self.factor = factor
        self.default_shard = default_shard

    def layer[S: Service](deinit self, var inner: S) -> _ShardTagService[S]:
        return _ShardTagService[S](inner^, self.default_shard, self.factor)

    def layer_for_shard[
        S: Service
    ](deinit self, var inner: S, shard_idx: Int) -> _ShardTagService[S]:
        return _ShardTagService[S](inner^, shard_idx, self.factor)

    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](
        mut self,
        mut io: I,
        mut svc: _ShardTagService[M.Svc],
        mut inner_make: M,
    ):
        inner_make.on_shard_shutdown(io, svc._inner)


struct _LinearReq(
    not Deinitable else "_LinearReq must be consumed or canceled",
    LinearCancelable,
    Movable,
):
    var val: Int
    var cancels: MutPointer[Int, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        val: Int,
        cancels: MutPointer[Int, MutUnsafeUntrackedOrigin],
    ):
        self.val = val
        self.cancels = cancels

    def __init__(out self, *, deinit move: Self):
        self.val = move.val
        self.cancels = move.cancels

    def consume(deinit self) -> Int:
        return self.val

    def release_on_cancel(deinit self):
        self.cancels[] += 1


def _linear_req_double(var req: _LinearReq) -> Int:
    return req^.consume() * 2


struct _ShutdownLog(Deinitable, Movable):
    var shard_idx: Int
    var calls: Int
    var shutdowns: Int
    var saw_simulated: Bool

    def __init__(out self, shard_idx: Int):
        self.shard_idx = shard_idx
        self.calls = 0
        self.shutdowns = 0
        self.saw_simulated = False


struct _TrackedShardService(Copyable, Deinitable, Movable, Service):
    """`!Send` per-shard service implementing `on_shard_shutdown[I: Io]`."""

    comptime Request = Int
    comptime Response = Int
    comptime Error = IoError

    var _log: LocalRc[_ShutdownLog]

    def __init__(out self, var log: LocalRc[_ShutdownLog]):
        self._log = log^

    def call[
        I: Io
    ](mut self, mut io: I, var req: Int, tok: StopToken) raises IoError -> Int:
        _ = io
        if tok.stop_requested():
            raise IoError.STOPPED
        self._log.as_mut_ptr()[].calls += 1
        return req + self._log.get().shard_idx

    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._log.as_mut_ptr()[].shutdowns += 1
        self._log.as_mut_ptr()[].saw_simulated = io.io_is_simulated()


struct _TrackedMakeService(
    Copyable, Deinitable, MakeService, Movable, Send, Sync
):
    comptime Svc = _TrackedShardService

    var _last_shutdown_ptr: MutPointer[Int, MutUntrackedOrigin]
    var _custom_shutdown_hook: Bool

    def __init__(
        out self,
        last_shutdown_ptr: MutPointer[Int, MutUntrackedOrigin],
        custom_shutdown_hook: Bool = False,
    ):
        self._last_shutdown_ptr = last_shutdown_ptr
        self._custom_shutdown_hook = custom_shutdown_hook

    def make_service(mut self, shard_idx: Int) raises -> _TrackedShardService:
        return _TrackedShardService(LocalRc(_ShutdownLog(shard_idx)))

    def on_shard_shutdown[
        I: Io
    ](mut self, mut io: I, mut svc: _TrackedShardService):
        if self._custom_shutdown_hook:
            self._last_shutdown_ptr[] = svc._log.get().shard_idx + 1000
        svc.on_shard_shutdown(io)


def _fn_add3(var x: Int) -> Int:
    return x + 3


def _fn_mul2(var x: Int) -> Int:
    return x * 2


def _fn_err_id(var e: IoError) -> IoError:
    return e


def _fn_try_echo(var x: Int, tok: StopToken) raises IoError -> Int:
    if tok.stop_requested():
        raise IoError.STOPPED
    return x + 1


def _fn_obs_noop(x: Int):
    _ = x


def test_service_conditional_conformances() raises:
    # 1. IdentityLayer & StopCheckLayer are Copyable, Deinitable, Send, Sync
    assert_true(conforms_to(IdentityLayer, Copyable))
    assert_true(conforms_to(IdentityLayer, Deinitable))
    assert_true(conforms_to(IdentityLayer, Send))
    assert_true(conforms_to(IdentityLayer, Sync))
    assert_true(conforms_to(StopCheckLayer, Copyable))
    assert_true(conforms_to(StopCheckLayer, Deinitable))
    assert_true(conforms_to(StopCheckLayer, Send))
    assert_true(conforms_to(StopCheckLayer, Sync))

    # 2. StackLayer propagates Copyable, Deinitable, Send, Sync conditionally
    comptime FullStack = StackLayer[IdentityLayer, StopCheckLayer]
    assert_true(conforms_to(FullStack, Copyable))
    assert_true(conforms_to(FullStack, Deinitable))
    assert_true(conforms_to(FullStack, Send))
    assert_true(conforms_to(FullStack, Sync))

    comptime NonSendStack = StackLayer[IdentityLayer, _NonSendCopyLayer]
    assert_true(conforms_to(NonSendStack, Copyable))
    assert_true(conforms_to(NonSendStack, Deinitable))
    assert_false(conforms_to(NonSendStack, Send))
    assert_false(conforms_to(NonSendStack, Sync))

    comptime NonCopyStack = StackLayer[IdentityLayer, _NonCopyLayer]
    assert_false(conforms_to(NonCopyStack, Copyable))
    assert_true(conforms_to(NonCopyStack, Deinitable))
    assert_true(conforms_to(NonCopyStack, Send))
    assert_true(conforms_to(NonCopyStack, Sync))

    # 3. ServiceBuilder conditional conformances & copy / into_layer / service_for_shard
    var sb = ServiceBuilder().layer(_ShardTagLayer(10)).layer(stop_check())
    assert_true(conforms_to(type_of(sb), Copyable))
    assert_true(conforms_to(type_of(sb), Deinitable))
    assert_true(conforms_to(type_of(sb), Send))
    assert_true(conforms_to(type_of(sb), Sync))
    var sb_copy = sb.copy()
    var io = EagerIo()
    var built_s = sb_copy^.service_for_shard(_SendCopyIntService(2), 5)
    # 4 * 2 + 5 * 10 = 58
    assert_equal(built_s.call(io, 4, StopToken()), 58)
    var extracted_layer = sb^.into_layer()
    var built_s2 = extracted_layer^.layer_for_shard(_SendCopyIntService(2), 3)
    # 4 * 2 + 3 * 10 = 38
    assert_equal(built_s2.call(io, 4, StopToken()), 38)

    var sb_ns = ServiceBuilder().layer(_NonSendCopyLayer(1))
    assert_true(conforms_to(type_of(sb_ns), Copyable))
    assert_false(conforms_to(type_of(sb_ns), Send))
    assert_false(conforms_to(type_of(sb_ns), Sync))
    var sb_ns_svc = sb_ns^.service(_SendCopyIntService(2))
    assert_equal(sb_ns_svc.call(io, 3, StopToken()), 6)

    var sb_nc = ServiceBuilder().layer(_NonCopyLayer(1))
    assert_false(conforms_to(type_of(sb_nc), Copyable))
    assert_true(conforms_to(type_of(sb_nc), Send))
    assert_true(conforms_to(type_of(sb_nc), Sync))
    var sb_nc_svc = sb_nc^.service(_SendCopyIntService(2))
    assert_equal(sb_nc_svc.call(io, 3, StopToken()), 6)

    # 4. StopCheckService & built-in function layers/services Copyable/Send/Sync
    comptime ScSend = StopCheckService[_SendCopyIntService]
    assert_true(conforms_to(ScSend, Copyable))
    assert_true(conforms_to(ScSend, Deinitable))
    assert_true(conforms_to(ScSend, Send))
    assert_true(conforms_to(ScSend, Sync))

    comptime ScLocal = StopCheckService[_TrackedShardService]
    assert_true(conforms_to(ScLocal, Copyable))
    assert_true(conforms_to(ScLocal, Deinitable))
    assert_false(conforms_to(ScLocal, Send))
    assert_false(conforms_to(ScLocal, Sync))

    comptime ScNonCopy = StopCheckService[_NonCopyService]
    assert_false(conforms_to(ScNonCopy, Copyable))
    assert_true(conforms_to(ScNonCopy, Send))
    assert_true(conforms_to(ScNonCopy, Sync))

    # Thin function layers & services are Copyable + Deinitable
    var ps = service_fn(_fn_add3)
    assert_true(conforms_to(type_of(ps), Copyable))
    var ps_copy = ps.copy()
    assert_equal(ps_copy.call(io, 7, StopToken()), 10)

    var ts = try_service_fn(_fn_try_echo)
    assert_true(conforms_to(type_of(ts), Copyable))
    var ts_copy = ts.copy()
    assert_equal(ts_copy.call(io, 7, StopToken()), 8)

    var mr_l = map_request(_fn_add3)
    var mp_l = map_response(_fn_mul2)
    var me_l = map_error(_fn_err_id)
    var ob_l = observe(_fn_obs_noop, _fn_obs_noop)
    assert_true(conforms_to(type_of(mr_l), Copyable))
    assert_true(conforms_to(type_of(mp_l), Copyable))
    assert_true(conforms_to(type_of(me_l), Copyable))
    assert_true(conforms_to(type_of(ob_l), Copyable))

    var composed = (
        _SendCopyIntService(3)
        | mr_l.copy()
        | mp_l.copy()
        | me_l.copy()
        | ob_l.copy()
        | stop_check()
    )
    assert_true(conforms_to(type_of(composed), Copyable))
    var composed_copy = composed.copy()
    # (2 + 3) * 3 * 2 = 30
    assert_equal(composed.call(io, 2, StopToken()), 30)
    assert_equal(composed_copy.call(io, 2, StopToken()), 30)

    # Non-copyable inner drops Copyable on MapRequestService
    var nc_wrapped = _NonCopyService(1) | mr_l^
    assert_false(conforms_to(type_of(nc_wrapped), Copyable))
    assert_equal(nc_wrapped.call(io, 5, StopToken()), 9)

    # Capturing closure observer does NOT falsely claim Send or Sync
    var obs_acc = 0
    var obs_ptr = Pointer(to=obs_acc).unsafe_origin_cast[MutUntrackedOrigin]()

    def _cap_obs(x: Int) {imm obs_ptr}:
        obs_ptr[] += x

    var cap_layer = observe(_cap_obs, _cap_obs)
    assert_false(conforms_to(type_of(cap_layer), Send))
    assert_false(conforms_to(type_of(cap_layer), Sync))
    var cap_svc = _SendCopyIntService(2) | cap_layer^
    assert_false(conforms_to(type_of(cap_svc), Send))
    assert_false(conforms_to(type_of(cap_svc), Sync))
    assert_equal(cap_svc.call(io, 5, StopToken()), 10)
    assert_equal(obs_acc, 15)


def test_make_service_shared_layered_and_shard_idx_propagation() raises:
    var io = EagerIo()

    # 1. SharedMakeService conforms to Copyable, Deinitable, Send, Sync
    var shared = shared_make_service(_SendCopyIntService(2))
    assert_true(conforms_to(type_of(shared), Copyable))
    assert_true(conforms_to(type_of(shared), Deinitable))
    assert_true(conforms_to(type_of(shared), Send))
    assert_true(conforms_to(type_of(shared), Sync))

    var shared_copy = shared.copy()
    var s0 = shared_copy.make_service(0)
    assert_equal(s0.call(io, 5, StopToken()), 10)
    assert_equal(s0.call_count, 1)

    # 2. StackLayer (`|`) propagates `shard_idx` through BOTH inner & outer layers!
    # Also retires `WebStackLayer`: `layer_a | layer_b` is directly `Copyable & Send & Sync`.
    var stack = _ShardTagLayer(100) | _ShardTagLayer(10) | stop_check()
    assert_true(conforms_to(type_of(stack), Copyable))
    assert_true(conforms_to(type_of(stack), Deinitable))
    assert_true(conforms_to(type_of(stack), Send))
    assert_true(conforms_to(type_of(stack), Sync))

    var layered = shared^.with_layer(stack^)
    assert_true(conforms_to(type_of(layered), Copyable))
    assert_true(conforms_to(type_of(layered), Deinitable))
    assert_true(conforms_to(type_of(layered), Send))
    assert_true(conforms_to(type_of(layered), Sync))

    # Build shard 0, shard 1, and shard 7 services
    var svc_s0 = layered.make_service(0)
    var svc_s1 = layered.make_service(1)
    var svc_s7 = layered.make_service(7)

    # Returned services are `!Send` (contain LocalRc) yet `Copyable & Deinitable`!
    assert_true(conforms_to(type_of(svc_s0), Copyable))
    assert_true(conforms_to(type_of(svc_s0), Deinitable))
    assert_false(conforms_to(type_of(svc_s0), Send))

    # Expected: req*2 + shard*100 + shard*10 = req*2 + shard*110
    assert_equal(svc_s0.call(io, 3, StopToken()), 6)
    assert_equal(svc_s1.call(io, 3, StopToken()), 6 + 110)
    assert_equal(svc_s7.call(io, 3, StopToken()), 6 + 770)

    # Cloning a shard service (H2 stream clone) shares the shard-local `LocalRc` counter
    var svc_s7_clone = svc_s7.copy()
    assert_equal(svc_s7._inner._local_hits.strong_count(), 2)
    assert_equal(svc_s7_clone.call(io, 1, StopToken()), 2 + 770)
    assert_equal(svc_s7._inner._local_hits.get(), 2)
    assert_equal(svc_s7._inner._inner._local_hits.get(), 2)
    assert_equal(svc_s7._inner._local_hits.strong_count(), 2)
    _ = svc_s7_clone^
    assert_equal(svc_s7._inner._local_hits.strong_count(), 1)

    # 3. Chained `.with_layer(...)` and free helper `layer_make_service(...)`
    var chained = layer_make_service(
        SharedMakeService(_SendCopyIntService(1)), _ShardTagLayer(1000)
    ).with_layer(_ShardTagLayer(1))
    var svc_c = chained.make_service(4)
    # 5*1 + 4*1000 + 4*1 = 4009
    assert_equal(svc_c.call(io, 5, StopToken()), 4009)

    # 4. LayeredMakeService with `!Send` layer is `!Send` and `!Sync`
    var ns_make = layer_make_service(
        SharedMakeService(_SendCopyIntService(2)), _NonSendCopyLayer(7)
    )
    assert_true(conforms_to(type_of(ns_make), Copyable))
    assert_false(conforms_to(type_of(ns_make), Send))
    assert_false(conforms_to(type_of(ns_make), Sync))
    var ns_svc = ns_make.make_service(0)
    assert_equal(ns_svc.call(io, 4, StopToken()), 8)

    # 5. LayeredMakeService with `Send & !Sync` layer is `Send & !Sync`
    var send_only_make = layer_make_service(
        SharedMakeService(_SendCopyIntService(2)), _SendOnlyLayer(1)
    )
    assert_true(conforms_to(type_of(send_only_make), Copyable))
    assert_true(conforms_to(type_of(send_only_make), Send))
    assert_false(conforms_to(type_of(send_only_make), Sync))
    var so_svc = send_only_make.make_service(0)
    assert_equal(so_svc.call(io, 4, StopToken()), 8)

    # 6. LayeredMakeService with `!Copyable` inner `MakeService` is `!Copyable` yet `Send & Sync`
    var nc_make = _NonCopyMakeService(10).with_layer(_ShardTagLayer(100))
    assert_false(conforms_to(type_of(nc_make), Copyable))
    assert_true(conforms_to(type_of(nc_make), Deinitable))
    assert_true(conforms_to(type_of(nc_make), Send))
    assert_true(conforms_to(type_of(nc_make), Sync))
    var nc_svc = nc_make.make_service(3)
    # 2 * (10 + 3) + 3 * 100 = 326
    assert_equal(nc_svc.call(io, 2, StopToken()), 326)


def test_on_shard_shutdown_forwarding() raises:
    var io = EagerIo()
    var hook_marker = 0
    var hp = Pointer(to=hook_marker).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Deep layered stack forwards `on_shard_shutdown(io, svc)` down to leaf `_TrackedShardService`
    var make = (
        _TrackedMakeService(hp)
        .with_layer(map_request(_fn_add3))
        .with_layer(map_response(_fn_mul2))
        .with_layer(map_error(_fn_err_id))
        .with_layer(observe(_fn_obs_noop, _fn_obs_noop))
        .with_layer(_ShardTagLayer(100))
        .with_layer(stop_check())
    )

    var s0 = make.make_service(0)
    var s2 = make.make_service(2)

    # s0: ((4 + 3) + 0) * 2 + 0 = 14
    assert_equal(s0.call(io, 4, StopToken()), 14)
    # s2: ((4 + 3) + 2) * 2 + 200 = 218
    assert_equal(s2.call(io, 4, StopToken()), 218)

    # Keep a LocalRc handle to each shard's log to inspect post-shutdown state
    var log0 = s0._inner._inner._inner._inner._inner._inner._log.copy()
    var log2 = s2._inner._inner._inner._inner._inner._inner._log.copy()
    assert_equal(log0.get().shutdowns, 0)
    assert_equal(log2.get().shutdowns, 0)

    make.on_shard_shutdown(io, s0)
    make.on_shard_shutdown(io, s2)
    assert_equal(log0.get().shutdowns, 1)
    assert_equal(log2.get().shutdowns, 1)
    assert_equal(log0.get().calls, 1)
    assert_equal(log2.get().calls, 1)
    assert_equal(log0.get().saw_simulated, io.io_is_simulated())

    # 2. Custom `MakeService.on_shard_shutdown` preserved through `IdentityLayer`
    var id_make = _TrackedMakeService(hp, custom_shutdown_hook=True).with_layer(
        IdentityLayer()
    )
    var sid = id_make.make_service(6)
    id_make.on_shard_shutdown(io, sid)
    assert_equal(hook_marker, 1006)
    assert_equal(sid._log.get().shutdowns, 1)

    # 3. Custom `MakeService.on_shard_shutdown` preserved through ALL built-in layers,
    #    chained `.with_layer(...)`, `StackLayer`, and custom `shutdown_wrapped` (exactly once!)
    hook_marker = 0
    var sc_make = _TrackedMakeService(hp, custom_shutdown_hook=True).with_layer(
        stop_check()
    )
    var sc_svc = sc_make.make_service(9)
    sc_make.on_shard_shutdown(io, sc_svc)
    assert_equal(hook_marker, 1009)
    assert_equal(sc_svc._inner._log.get().shutdowns, 1)

    hook_marker = 0
    var deep_custom = (
        _TrackedMakeService(hp, custom_shutdown_hook=True)
        .with_layer(map_request(_fn_add3))
        .with_layer(map_response(_fn_mul2))
        .with_layer(map_error(_fn_err_id))
        .with_layer(observe(_fn_obs_noop, _fn_obs_noop))
        .with_layer(_ShardTagLayer(100))
        .with_layer(stop_check())
    )
    var deep_svc = deep_custom.make_service(11)
    var deep_log = (
        deep_svc._inner._inner._inner._inner._inner._inner._log.copy()
    )
    deep_custom.on_shard_shutdown(io, deep_svc)
    assert_equal(hook_marker, 1011)
    assert_equal(deep_log.get().shutdowns, 1)

    hook_marker = 0
    var stacked_custom = _TrackedMakeService(
        hp, custom_shutdown_hook=True
    ).with_layer(map_request(_fn_add3) | map_response(_fn_mul2) | stop_check())
    var stacked_svc = stacked_custom.make_service(14)
    var stacked_log = stacked_svc._inner._inner._inner._log.copy()
    stacked_custom.on_shard_shutdown(io, stacked_svc)
    assert_equal(hook_marker, 1014)
    assert_equal(stacked_log.get().shutdowns, 1)


def test_linear_cancelable_request_stop_checks() raises:
    """P2-8: `PureService` and `StopCheckService` never skip `tok.stop_requested()`
    for linear (`not Deinitable`, `LinearCancelable`) requests."""
    var io = EagerIo()
    var cancels = 0
    var cp = Pointer(to=cancels).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    var pure_svc = service_fn(_linear_req_double)
    var wrapped_svc = service_fn(_linear_req_double) | stop_check()

    # Non-stopped calls execute normally and consume the linear request
    assert_equal(pure_svc.call(io, _LinearReq(21, cp), StopToken()), 42)
    assert_equal(wrapped_svc.call(io, _LinearReq(15, cp), StopToken()), 30)
    assert_equal(cancels, 0)

    # Stopped token cancels via `LinearCancelable.release_on_cancel()` and raises STOPPED
    var ss = StopSource()
    _ = ss.request_stop(io.worker())
    var pure_stopped = False
    try:
        _ = pure_svc.call(io, _LinearReq(99, cp), ss.token())
    except err:
        pure_stopped = err == IoError.STOPPED
    assert_true(pure_stopped)
    assert_equal(cancels, 1)

    var sc_stopped = False
    try:
        _ = wrapped_svc.call(io, _LinearReq(88, cp), ss.token())
    except err:
        sc_stopped = err == IoError.STOPPED
    assert_true(sc_stopped)
    assert_equal(cancels, 2)


# ===-----------------------------------------------------------------------===#
# 3. StackPool 256 KiB Fast-Path & Configurable Warm Watermark Tests
# ===-----------------------------------------------------------------------===#


def test_stack_pool_256k_fast_path_and_watermark() raises:
    # 1. Default pool lifts the old hard cap of 8 for 256 KiB warm watermark
    var def_pool = StackPool()
    assert_equal(def_pool.warm_watermark(), DEFAULT_WARM_STACK_WATERMARK)
    assert_equal(def_pool.warm_watermark_256k(), DEFAULT_WARM_STACK_WATERMARK)
    assert_true(def_pool.warm_watermark_256k() >= 16)

    # 2. `warm_watermark_256k = -1` inherits `warm_watermark` (even when > 8)
    var inherit_pool = StackPool(max_cached=32, warm_watermark=12)
    assert_equal(inherit_pool.warm_watermark(), 12)
    assert_equal(inherit_pool.warm_watermark_256k(), 12)

    # 3. Clamping to `max_cached` and zero watermark
    var clamp_pool = StackPool(
        max_cached=10, warm_watermark=4, warm_watermark_256k=50
    )
    assert_equal(clamp_pool.warm_watermark(), 4)
    assert_equal(clamp_pool.warm_watermark_256k(), 10)

    var zero_wm_pool = StackPool(
        max_cached=8, warm_watermark=4, warm_watermark_256k=0
    )
    assert_equal(zero_wm_pool.warm_watermark_256k(), 0)

    # 4. `alloc_raw_state` / `borrow_raw` / `destroy_raw_state` preserves `warm_watermark_256k`
    var raw_state = StackPool.alloc_raw_state(
        max_cached=32, warm_watermark=8, warm_watermark_256k=18
    )
    var borrowed = StackPool.borrow_raw(raw_state)
    assert_equal(borrowed.warm_watermark(), 8)
    assert_equal(borrowed.warm_watermark_256k(), 18)
    _ = borrowed^
    StackPool.destroy_raw_state(raw_state)

    # 5. Concurrent 256 KiB warm reuse past 8 stacks (e.g. 20 warm stacks, 0 madvise!)
    var pool = StackPool(
        max_cached=32, warm_watermark=16, warm_watermark_256k=20
    )
    assert_equal(pool.warm_watermark(), 16)
    assert_equal(pool.warm_watermark_256k(), 20)

    comptime N_ALLOC = 22
    var stacks = List[MutPointer[VirtualStack, MutUntrackedOrigin]](
        capacity=N_ALLOC
    )
    for _ in range(N_ALLOC):
        var st = pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        assert_equal(st[].usable_bytes(), FIBER_STACK_MEDIUM_BYTES)
        stacks.append(st)
    assert_equal(pool.total_allocated(), N_ALLOC)

    comptime if FIBER_STACK_USABLE_BYTES < FIBER_STACK_MEDIUM_BYTES:
        # Normal build: 256 KiB bucket uses `_warm_watermark_256k == 20` (no cap of 8!)
        for i in range(20):
            pool.release(stacks[i])
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 20)
        assert_equal(pool.total_reclaimed(), 0)

        # Releases 21 & 22 exceed `warm_watermark_256k == 20` -> lazy madvise triggers
        pool.release(stacks[20])
        pool.release(stacks[21])
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 22)
        assert_equal(pool.total_reclaimed(), 2)

        # 50 steady-state warm bursts of 20 concurrent 256 KiB stacks (starting from
        # 20 warm stacks by keeping the 2 excess stacks checked out):
        # 100% inline fast-path reuse, zero additional mmap, zero additional madvise!
        var excess0 = pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        var excess1 = pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 20)
        var hot = List[MutPointer[VirtualStack, MutUntrackedOrigin]](
            capacity=20
        )
        for _ in range(50):
            hot.clear()
            for j in range(20):
                # Also exercise intermediate rounding (131_072 -> 256 KiB fast path)
                var req_sz = 131_072 if (
                    j % 2 == 0
                ) else FIBER_STACK_MEDIUM_BYTES
                var s = pool.acquire(req_sz)
                assert_equal(s[].usable_bytes(), FIBER_STACK_MEDIUM_BYTES)
                hot.append(s)
            for j in range(20):
                pool.release(hot[j])
        assert_equal(pool.total_allocated(), N_ALLOC)
        assert_equal(pool.total_reclaimed(), 2)
        pool.release(excess0)
        pool.release(excess1)
        assert_equal(pool.total_reclaimed(), 4)

        # 6. `warm_watermark_256k = 0` reclaims immediately on every 256 KiB release
        var zst = zero_wm_pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        zero_wm_pool.release(zst)
        assert_equal(
            zero_wm_pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 1
        )
        assert_equal(zero_wm_pool.total_reclaimed(), 1)

        # 7. `reclaim_excess()` honors `warm_watermark_256k` (NOT old cap of 8)
        var exc_pool = StackPool(
            max_cached=32, warm_watermark=16, warm_watermark_256k=10
        )
        var exc_stacks = List[MutPointer[VirtualStack, MutUntrackedOrigin]](
            capacity=14
        )
        for _ in range(14):
            exc_stacks.append(exc_pool.acquire(FIBER_STACK_MEDIUM_BYTES))
        for i in range(14):
            exc_pool.release(exc_stacks[i], reclaim=False)
        assert_equal(exc_pool.total_reclaimed(), 0)
        exc_pool.reclaim_excess()
        # 14 cached - 10 warm_watermark_256k = 4 reclaimed (would have been 6 with cap of 8)
        assert_equal(exc_pool.total_reclaimed(), 4)
    else:
        # ASan/TSan mode: default usable stack is already 256 KiB (`_buf` coalesced)
        for i in range(16):
            pool.release(stacks[i])
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 16)
        assert_equal(pool.total_reclaimed(), 0)
        for i in range(16, N_ALLOC):
            pool.release(stacks[i])
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 22)
        assert_equal(pool.total_reclaimed(), 6)

    # 8. 64 KiB and 1 MiB classes remain intact alongside 256 KiB fast path
    var s64 = pool.acquire(FIBER_STACK_USABLE_BYTES)
    var s1m = pool.acquire(FIBER_STACK_LARGE_BYTES)
    assert_equal(s64[].usable_bytes(), FIBER_STACK_USABLE_BYTES)
    assert_equal(s1m[].usable_bytes(), FIBER_STACK_LARGE_BYTES)
    pool.release(s64)
    pool.release(s1m)
    assert_equal(pool.cached_count_for_size(FIBER_STACK_LARGE_BYTES), 1)


def test_zero_alloc_local_rc_service_and_stack_pool_256k() raises:
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)

    # Warm up LocalRc, LayeredMakeService shard service, and 16x 256 KiB StackPool
    var rc = LocalRc(Int(0))
    var io = EagerIo()
    var make = shared_make_service(_SendCopyIntService(2)).with_layer(
        _ShardTagLayer(10) | stop_check()
    )
    var svc = make.make_service(3)

    var pool = StackPool(
        max_cached=32, warm_watermark=16, warm_watermark_256k=16
    )
    var warmup = List[MutPointer[VirtualStack, MutUntrackedOrigin]](capacity=16)
    for _ in range(16):
        warmup.append(pool.acquire(FIBER_STACK_MEDIUM_BYTES))
    for i in range(16):
        pool.release(warmup[i])
    assert_equal(pool.total_allocated(), 16)
    assert_equal(pool.total_reclaimed(), 0)

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    var acc = 0
    for i in range(500):
        # 1. LocalRc clone + mutate + drop: 0 allocs
        var c = rc.copy()
        c.as_mut_ptr()[] += 1
        acc += c.get()
        _ = c^

        # 2. Shard service clone + call + drop: 0 allocs
        var sc = svc.copy()
        acc += sc.call(io, i, StopToken())
        _ = sc^

        # 3. 256 KiB StackPool warm acquire/release fast path: 0 allocs, 0 mmap, 0 madvise
        var st = pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        pool.release(st)

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"LocalRc / LayeredMakeService / 256K StackPool allocated"
                t" {allocs} times!"
            ),
        )
    assert_equal(rc.get(), 500)
    assert_equal(pool.total_allocated(), 16)
    assert_equal(pool.total_reclaimed(), 0)
    assert_true(acc > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
