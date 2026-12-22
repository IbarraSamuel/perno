"""Option B zero-vtable, zero-TLS composable `Service`, `Layer`, and `MakeService` middleware.

Monomorphized request/response abstraction for Perno servers and protocol
ecosystems (`perno-http`, `perno-web`, `perno-rpc`, `perno-grpc`, etc.):

- **Zero vtables / zero heap boxing**: every `Layer` wraps the inner `Service`
  as a static concrete struct, so the Mojo compiler fully inlines middleware
  chains into a single hot function (`alloc_spy == 0`).
- **Zero ambient TLS (`LD-5`)**: every `Service.call` receives `mut io: I`
  (`I: Io`) and an explicit `StopToken` in registers.
- **Shard-aware multi-core factories (`MakeService`)**:
  - `MakeService.make_service(mut self, shard_idx: Int)` builds a per-shard
    `Svc: Service & Copyable & Deinitable` (which may be `!Send`).
  - `Layer.layer_for_shard(deinit self, var inner: S, shard_idx: Int)` and
    `LayeredMakeService` propagate `shard_idx` through composed `StackLayer`
    chains (`layer_a | layer_b`) to shard-aware layers (e.g. `RequestIdLayer`).
  - `Service.on_shard_shutdown[I: Io]` and `MakeService.on_shard_shutdown[I: Io]`
    propagate graceful per-shard shutdown through arbitrary middleware stacks.
- **Pipeable composition (`|`)**:
  - `svc | layer` wraps a `Service` with a `Layer`.
  - `layer_a | layer_b` composes two `Layer`s into a reusable `StackLayer`
    (`inner_layer | outer_layer`: `outer_layer` executes first on request and
    last on response).
  - `ServiceBuilder` provides fluent assembly.

```mojo
var svc = (
    service_fn(_double)
    | map_request(_parse_int)
    | map_response(_format_resp)
    | stop_check()
)
var resp = svc.call(io, req^, stop_token)
```
"""

from std.builtin.rebind import downcast, rebind_var
from std.memory import MutPointer, Pointer, forget_deinit

from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.core.traits import LinearCancelable, Send, Sync
from perno.io.traits import Io


@inline(.always)
def _cancel_or_drop_req[T: Movable](var val: T):
    comptime if conforms_to(T, Deinitable):
        _ = (
            Pointer(to=val)
            .unsafe_bitcast[downcast[T, Deinitable]]()
            .unsafe_take_pointee()
        )
        forget_deinit(val^)
    elif conforms_to(T, LinearCancelable):
        rebind_var[downcast[T, LinearCancelable]](val^).release_on_cancel()
    else:
        forget_deinit(val^)


# ===-----------------------------------------------------------------------===#
# Core Traits: `Service`, `Layer`, & `MakeService`
# ===-----------------------------------------------------------------------===#


trait Layer(Movable):
    """Zero-vtable middleware factory wrapping an inner `Service`."""

    comptime Wrapped[S: Service]: Service

    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        ...

    @inline(.always)
    def layer_for_shard[
        S: Service
    ](deinit self, var inner: S, shard_idx: Int) -> Self.Wrapped[S]:
        """Shard-aware middleware instantiation hook invoked by `LayeredMakeService`.

        Defaults to `self^.layer(inner^)`. Shard-aware middleware layers (such
        as `RequestIdLayer`) override this to incorporate `shard_idx` without
        breaking existing `Layer` implementations.
        """
        _ = shard_idx
        return self^.layer(inner^)

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        """Forwards `LayeredMakeService.on_shard_shutdown` through this `Layer`.

        Layers wrapping an inner service without extra shutdown state delegate
        directly to `inner_make.on_shard_shutdown(io, svc._inner)` so custom
        `MakeService.on_shard_shutdown` hooks run even behind middleware stacks.
        Custom layers with their own per-shard teardown may override this method
        to bracket `inner_make.on_shard_shutdown(io, svc._inner)` with their
        own pre/post shutdown work; the default preserves `IdentityLayer`-like
        passthroughs and otherwise invokes `svc.on_shard_shutdown(io)`.
        """
        comptime if Self.Wrapped[M.Svc] == M.Svc:
            inner_make.on_shard_shutdown(
                io, Pointer(to=svc).unsafe_bitcast[M.Svc]()[]
            )
        else:
            svc.on_shard_shutdown(io)

    @inline(.always)
    def __or__[
        _LayerOuter: Layer
    ](deinit self, var outer: _LayerOuter) -> StackLayer[Self, _LayerOuter]:
        """Composes two layers (`inner_layer | outer_layer`).

        When applied to `svc`, `self` wraps `svc` first and `outer` wraps the
        result, matching left-to-right `svc | inner_layer | outer_layer`.
        """
        return StackLayer[Self, _LayerOuter](self^, outer^)


trait Service(Movable):
    """Zero-vtable, zero-TLS async request/response handler.

    Implement `call[I: Io](mut self, mut io: I, var req: Self.Request, tok: StopToken)`
    on concrete service structs. Middleware layers wrap `Self` statically via `|`.
    """

    comptime Request: Movable
    comptime Response: Movable
    comptime Error: Movable & Deinitable

    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.Request, tok: StopToken
    ) raises Self.Error -> Self.Response:
        ...

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        """Optional per-shard graceful shutdown hook invoked before dropping `self`.

        Wrapper middleware services forward this to `self._inner.on_shard_shutdown(io)`.
        Defaults to a no-op so existing `Service` implementations need no boilerplate.
        """
        _ = io

    @inline(.always)
    def __or__[
        _SvcLayer: Layer
    ](deinit self, var layer: _SvcLayer) -> _SvcLayer.Wrapped[Self]:
        """Wraps `self` in middleware `layer` (`svc | layer`)."""
        return layer^.layer(self^)


trait MakeService(Movable):
    """Per-shard factory creating a shard-confined `Svc: Service & Copyable & Deinitable`.

    Invoked once per P-core shard by multi-shard servers; the returned `Svc`
    may be `!Send`, receives `on_shard_shutdown(io, svc)` once active
    connections drain, and is destroyed on that same shard thread.
    """

    comptime Svc: Service & Copyable & Deinitable

    def make_service(mut self, shard_idx: Int) raises -> Self.Svc:
        ...

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I, mut svc: Self.Svc):
        """Graceful per-shard shutdown hook invoked before dropping `svc`.

        Non-raising so servers can call it unconditionally inside `finally:`
        cleanup paths. Defaults to `svc.on_shard_shutdown(io)`, allowing
        composed middleware stacks (`LayeredMakeService`) to forward shutdown
        automatically down to leaf services.
        """
        svc.on_shard_shutdown(io)

    @inline(.always)
    def with_layer[
        Next: Layer & Copyable & Deinitable
    ](deinit self, var next: Next) -> LayeredMakeService[Self, Next]:
        """Wraps this `MakeService` with an outer `Layer` applied per shard."""
        return LayeredMakeService[Self, Next](self^, next^)


# ===-----------------------------------------------------------------------===#
# Per-Shard Factories: `SharedMakeService` & `LayeredMakeService`
# ===-----------------------------------------------------------------------===#


struct SharedMakeService[S: Service & Copyable & Deinitable & Send](
    Copyable, Deinitable, MakeService, Movable, Send, Sync
):
    """Ergonomic `MakeService` cloning a `Copyable + Send` `Service` onto every shard.
    """

    comptime Svc = Self.S

    var _svc: Self.S

    @inline(.always)
    def __init__(out self, var svc: Self.S):
        self._svc = svc^

    @inline(.always)
    def __init__(out self, *, copy: Self):
        self._svc = copy._svc.copy()

    @inline(.always)
    def make_service(mut self, shard_idx: Int) raises -> Self.S:
        _ = shard_idx
        return self._svc.copy()


@inline(.always)
def shared_make_service[
    S: Service & Copyable & Deinitable & Send
](var svc: S) -> SharedMakeService[S]:
    """Wraps a `Copyable + Send` `Service` in a `SharedMakeService`."""
    return SharedMakeService[S](svc^)


struct LayeredMakeService[
    M: MakeService,
    L: Layer & Copyable & Deinitable,
](
    Copyable where conforms_to(M, Copyable),
    Deinitable where conforms_to(M, Deinitable),
    MakeService,
    Movable,
    Send where conforms_to(M, Send) and conforms_to(L, Send),
    Sync where conforms_to(M, Sync) and conforms_to(L, Sync),
):
    """Wraps a `MakeService` with a `Layer`, instantiating the layer per shard.

    Propagates `shard_idx` through `Layer.layer_for_shard(svc^, shard_idx)` and
    forwards `on_shard_shutdown` through the wrapped service stack.
    """

    comptime Svc = downcast[
        Self.L.Wrapped[Self.M.Svc], Service & Copyable & Deinitable
    ]

    var _inner: Self.M
    var _layer: Self.L

    @inline(.always)
    def __init__(out self, var inner: Self.M, var layer: Self.L):
        comptime assert conforms_to(
            Self.L.Wrapped[Self.M.Svc], Copyable & Deinitable
        ), (
            "LayeredMakeService requires Layer.Wrapped[M.Svc] to be Copyable &"
            " Deinitable"
        )
        self._inner = inner^
        self._layer = layer^

    @inline(.always)
    def make_service(mut self, shard_idx: Int) raises -> Self.Svc:
        comptime assert conforms_to(
            Self.L.Wrapped[Self.M.Svc], Copyable & Deinitable
        ), (
            "LayeredMakeService requires Layer.Wrapped[M.Svc] to be Copyable &"
            " Deinitable"
        )
        var svc = self._inner.make_service(shard_idx)
        return rebind_var[Self.Svc](
            self._layer.copy().layer_for_shard(svc^, shard_idx)
        )

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I, mut svc: Self.Svc):
        self._layer.shutdown_wrapped[I, Self.M](
            io,
            Pointer(to=svc).unsafe_bitcast[Self.L.Wrapped[Self.M.Svc]]()[],
            self._inner,
        )


@inline(.always)
def layer_make_service[
    M: MakeService,
    L: Layer & Copyable & Deinitable,
](var inner: M, var layer: L) -> LayeredMakeService[M, L]:
    """Wraps `inner` with a shard-aware `Layer` (`LayeredMakeService[M, L]`)."""
    return LayeredMakeService[M, L](inner^, layer^)


# ===-----------------------------------------------------------------------===#
# Layer Composition: `IdentityLayer`, `StackLayer`, `ServiceBuilder`
# ===-----------------------------------------------------------------------===#


struct IdentityLayer(
    Copyable, Defaultable, Deinitable, Layer, Movable, Send, Sync
):
    """No-op identity middleware (`svc | IdentityLayer()` returns `svc`)."""

    comptime Wrapped[S: Service] = S

    @inline(.always)
    def __init__(out self):
        pass

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> S:
        return inner^

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: M.Svc, mut inner_make: M):
        inner_make.on_shard_shutdown(io, svc)


struct _ShutdownForwardMake[M: MakeService, L: Layer](MakeService, Movable):
    """Internal zero-cost adapter forwarding `StackLayer.shutdown_wrapped`."""

    comptime Svc = downcast[
        Self.L.Wrapped[Self.M.Svc], Service & Copyable & Deinitable
    ]

    var _inner: MutPointer[Self.M, MutUnsafeUntrackedOrigin]
    var _layer: MutPointer[Self.L, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        inner: MutPointer[Self.M, MutUnsafeUntrackedOrigin],
        layer: MutPointer[Self.L, MutUnsafeUntrackedOrigin],
    ):
        self._inner = inner
        self._layer = layer

    def make_service(mut self, shard_idx: Int) raises -> Self.Svc:
        _ = shard_idx
        raise Error("_ShutdownForwardMake.make_service is unreachable")

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I, mut svc: Self.Svc):
        self._layer[].shutdown_wrapped[I, Self.M](
            io,
            Pointer(to=svc).unsafe_bitcast[Self.L.Wrapped[Self.M.Svc]]()[],
            self._inner[],
        )


struct StackLayer[Inner: Layer, Outer: Layer](
    Copyable where conforms_to(Inner, Copyable) and conforms_to(
        Outer, Copyable
    ),
    Deinitable where conforms_to(Inner, Deinitable) and conforms_to(
        Outer, Deinitable
    ),
    Layer,
    Movable,
    Send where conforms_to(Inner, Send) and conforms_to(Outer, Send),
    Sync where conforms_to(Inner, Sync) and conforms_to(Outer, Sync),
):
    """Static composition of two layers (`inner | outer`).

    Applying `StackLayer(inner, outer)` to `svc` produces
    `outer.layer(inner.layer(svc))` with zero indirection, and `layer_for_shard`
    propagates `shard_idx` through both `inner` and `outer`.
    """

    comptime Wrapped[S: Service] = Self.Outer.Wrapped[Self.Inner.Wrapped[S]]

    var _inner: Self.Inner
    var _outer: Self.Outer

    @inline(.always)
    def __init__(out self, var inner: Self.Inner, var outer: Self.Outer):
        self._inner = inner^
        self._outer = outer^

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        return self._outer^.layer(self._inner^.layer(inner^))

    @inline(.always)
    def layer_for_shard[
        S: Service
    ](deinit self, var inner: S, shard_idx: Int) -> Self.Wrapped[S]:
        return self._outer^.layer_for_shard(
            self._inner^.layer_for_shard(inner^, shard_idx), shard_idx
        )

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        comptime if conforms_to(
            Self.Inner.Wrapped[M.Svc], Service & Copyable & Deinitable
        ):
            var fwd = _ShutdownForwardMake[M, Self.Inner](
                Pointer(to=inner_make).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                Pointer(to=self._inner).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
            )
            self._outer.shutdown_wrapped[
                I, _ShutdownForwardMake[M, Self.Inner]
            ](
                io,
                Pointer(to=svc).unsafe_bitcast[
                    Self.Outer.Wrapped[_ShutdownForwardMake[M, Self.Inner].Svc]
                ]()[],
                fwd,
            )
        else:
            svc.on_shard_shutdown(io)


struct ServiceBuilder[L: Layer = IdentityLayer](
    Copyable where conforms_to(L, Copyable),
    Deinitable where conforms_to(L, Deinitable),
    Movable,
    Send where conforms_to(L, Send),
    Sync where conforms_to(L, Sync),
):
    """Zero-cost builder assembling a stack of `Layer`s around a leaf `Service`.
    """

    var _layer: Self.L

    @inline(.always)
    def __init__(out self) where Self.L == IdentityLayer:
        self._layer = rebind_var[Self.L](IdentityLayer())

    @inline(.always)
    def __init__(out self, var layer: Self.L):
        self._layer = layer^

    @inline(.always)
    def layer[
        Next: Layer
    ](deinit self, var next: Next) -> ServiceBuilder[StackLayer[Self.L, Next]]:
        """Adds `next` as an outer middleware layer around the current stack."""
        return ServiceBuilder[StackLayer[Self.L, Next]](
            StackLayer[Self.L, Next](self._layer^, next^)
        )

    @inline(.always)
    def service[S: Service](deinit self, var inner: S) -> Self.L.Wrapped[S]:
        """Applies the accumulated layer stack to `inner`."""
        return self._layer^.layer(inner^)

    @inline(.always)
    def service_for_shard[
        S: Service
    ](deinit self, var inner: S, shard_idx: Int) -> Self.L.Wrapped[S]:
        """Applies the accumulated layer stack to `inner` for `shard_idx`."""
        return self._layer^.layer_for_shard(inner^, shard_idx)

    @inline(.always)
    def into_layer(deinit self) -> Self.L:
        """Extracts the accumulated `Layer` stack from this builder."""
        return self._layer^


# ===-----------------------------------------------------------------------===#
# Leaf Services: `PureService` (`service_fn`) & `TryService` (`try_service_fn`)
# ===-----------------------------------------------------------------------===#


struct PureService[
    Req: Movable,
    Resp: Movable,
    F: def(var Req) -> Resp,
](
    Copyable where conforms_to(F, Copyable),
    Deinitable where conforms_to(F, Deinitable),
    Movable,
    Send where conforms_to(F, Send),
    Service,
    Sync where conforms_to(F, Sync),
):
    """Lifts a pure `def(var Req) -> Resp` function/closure into a `Service`.

    Honors cooperative cancellation unconditionally: if `tok.stop_requested()`
    is true, drops `req` (or calls `LinearCancelable.release_on_cancel()`) and
    raises `IoError.STOPPED` without invoking `F`. Requires `Req` to conform to
    `Deinitable` or `LinearCancelable` (use `TryService` / `try_service_fn` for
    custom linear request disposal).
    """

    comptime Request = Self.Req
    comptime Response = Self.Resp
    comptime Error = IoError

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        comptime assert conforms_to(Self.Req, Deinitable) or conforms_to(
            Self.Req, LinearCancelable
        ), (
            "PureService requires Req to conform to Deinitable or"
            " LinearCancelable so stopped requests can be safely"
            " dropped/canceled; use TryService (try_service_fn) for custom"
            " linear request disposal"
        )
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.Req, tok: StopToken
    ) raises IoError -> Self.Resp:
        comptime assert conforms_to(Self.Req, Deinitable) or conforms_to(
            Self.Req, LinearCancelable
        ), (
            "PureService requires Req to conform to Deinitable or"
            " LinearCancelable so stopped requests can be safely"
            " dropped/canceled; use TryService (try_service_fn) for custom"
            " linear request disposal"
        )
        if tok.stop_requested():
            _cancel_or_drop_req(req^)
            raise IoError.STOPPED
        return self._f(req^)


@inline(.always)
def service_fn[
    Req: Movable,
    Resp: Movable,
    F: def(var Req) -> Resp,
](var f: F) -> PureService[Req, Resp, F]:
    """Wraps a pure `def(var Req) -> Resp` function or closure as a `Service`.
    """
    return PureService[Req, Resp, F](f^)


struct TryService[
    Req: Movable,
    Resp: Movable,
    E: Movable & Deinitable,
    F: def(var Req, StopToken) raises E -> Resp,
](
    Copyable where conforms_to(F, Copyable),
    Deinitable where conforms_to(F, Deinitable),
    Movable,
    Send where conforms_to(F, Send),
    Service,
    Sync where conforms_to(F, Sync),
):
    """Lifts a fallible, stop-aware `def(var Req, StopToken) raises E -> Resp` into a `Service`.
    """

    comptime Request = Self.Req
    comptime Response = Self.Resp
    comptime Error = Self.E

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.Req, tok: StopToken
    ) raises Self.E -> Self.Resp:
        return self._f(req^, tok)


@inline(.always)
def try_service_fn[
    Req: Movable,
    Resp: Movable,
    E: Movable & Deinitable,
    F: def(var Req, StopToken) raises E -> Resp,
](var f: F) -> TryService[Req, Resp, E, F]:
    """Wraps a fallible `def(var Req, StopToken) raises E -> Resp` as a `Service`.
    """
    return TryService[Req, Resp, E, F](f^)


# ===-----------------------------------------------------------------------===#
# Built-In Zero-Overhead Middleware Layers
# ===-----------------------------------------------------------------------===#


struct MapRequestService[
    S: Service,
    OuterReq: Movable,
    InnerReq: Movable,
    F: def(var OuterReq) -> InnerReq,
](
    Copyable where conforms_to(S, Copyable) and conforms_to(F, Copyable),
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Movable,
    Send where conforms_to(S, Send) and conforms_to(F, Send),
    Service,
    Sync where conforms_to(S, Sync) and conforms_to(F, Sync),
):
    """Transforms incoming `OuterReq` into `S.Request` before calling `S`."""

    comptime Request = Self.OuterReq
    comptime Response = Self.S.Response
    comptime Error = Self.S.Error

    var _inner: Self.S
    var _f: Self.F

    @inline(.always)
    def __init__(out self, var inner: Self.S, var f: Self.F):
        comptime assert (
            Self.S.Request == Self.InnerReq
        ), "MapRequestService output type must match inner Service.Request"
        self._inner = inner^
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.OuterReq, tok: StopToken
    ) raises Self.S.Error -> Self.S.Response:
        comptime assert (
            Self.S.Request == Self.InnerReq
        ), "MapRequestService output type must match inner Service.Request"
        var mapped = self._f(req^)
        return self._inner.call(io, rebind_var[Self.S.Request](mapped^), tok)

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct MapRequestLayer[
    OuterReq: Movable,
    InnerReq: Movable,
    F: def(var OuterReq) -> InnerReq,
](
    Copyable where conforms_to(F, Copyable),
    Deinitable where conforms_to(F, Deinitable),
    Layer,
    Movable,
    Send where conforms_to(F, Send),
    Sync where conforms_to(F, Sync),
):
    """Middleware `Layer` transforming requests via `f` (`svc | map_request(f)`).
    """

    comptime Wrapped[S: Service] = MapRequestService[
        S, Self.OuterReq, Self.InnerReq, Self.F
    ]

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        comptime assert (
            S.Request == Self.InnerReq
        ), "MapRequestLayer output type must match inner Service.Request"
        return MapRequestService[S, Self.OuterReq, Self.InnerReq, Self.F](
            inner^, self._f^
        )

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        inner_make.on_shard_shutdown(io, svc._inner)


@inline(.always)
def map_request[
    OuterReq: Movable,
    InnerReq: Movable,
    F: def(var OuterReq) -> InnerReq,
](var f: F) -> MapRequestLayer[OuterReq, InnerReq, F]:
    """Creates a pipeable request-mapping `Layer`."""
    return MapRequestLayer[OuterReq, InnerReq, F](f^)


struct MapResponseService[
    S: Service,
    InnerResp: Movable,
    OuterResp: Movable,
    F: def(var InnerResp) -> OuterResp,
](
    Copyable where conforms_to(S, Copyable) and conforms_to(F, Copyable),
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Movable,
    Send where conforms_to(S, Send) and conforms_to(F, Send),
    Service,
    Sync where conforms_to(S, Sync) and conforms_to(F, Sync),
):
    """Transforms `S.Response` into `OuterResp` after calling `S`."""

    comptime Request = Self.S.Request
    comptime Response = Self.OuterResp
    comptime Error = Self.S.Error

    var _inner: Self.S
    var _f: Self.F

    @inline(.always)
    def __init__(out self, var inner: Self.S, var f: Self.F):
        comptime assert (
            Self.S.Response == Self.InnerResp
        ), "MapResponseService input type must match inner Service.Response"
        self._inner = inner^
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.S.Request, tok: StopToken
    ) raises Self.S.Error -> Self.OuterResp:
        comptime assert (
            Self.S.Response == Self.InnerResp
        ), "MapResponseService input type must match inner Service.Response"
        var resp = self._inner.call(io, req^, tok)
        return self._f(rebind_var[Self.InnerResp](resp^))

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct MapResponseLayer[
    InnerResp: Movable,
    OuterResp: Movable,
    F: def(var InnerResp) -> OuterResp,
](
    Copyable where conforms_to(F, Copyable),
    Deinitable where conforms_to(F, Deinitable),
    Layer,
    Movable,
    Send where conforms_to(F, Send),
    Sync where conforms_to(F, Sync),
):
    """Middleware `Layer` transforming responses via `f` (`svc | map_response(f)`).
    """

    comptime Wrapped[S: Service] = MapResponseService[
        S, Self.InnerResp, Self.OuterResp, Self.F
    ]

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        comptime assert (
            S.Response == Self.InnerResp
        ), "MapResponseLayer input type must match inner Service.Response"
        return MapResponseService[S, Self.InnerResp, Self.OuterResp, Self.F](
            inner^, self._f^
        )

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        inner_make.on_shard_shutdown(io, svc._inner)


@inline(.always)
def map_response[
    InnerResp: Movable,
    OuterResp: Movable,
    F: def(var InnerResp) -> OuterResp,
](var f: F) -> MapResponseLayer[InnerResp, OuterResp, F]:
    """Creates a pipeable response-mapping `Layer`."""
    return MapResponseLayer[InnerResp, OuterResp, F](f^)


struct MapErrorService[
    S: Service,
    InnerErr: Movable & Deinitable,
    OuterErr: Movable & Deinitable,
    F: def(var InnerErr) -> OuterErr,
](
    Copyable where conforms_to(S, Copyable) and conforms_to(F, Copyable),
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Movable,
    Send where conforms_to(S, Send) and conforms_to(F, Send),
    Service,
    Sync where conforms_to(S, Sync) and conforms_to(F, Sync),
):
    """Transforms `S.Error` into `OuterErr` on failure."""

    comptime Request = Self.S.Request
    comptime Response = Self.S.Response
    comptime Error = Self.OuterErr

    var _inner: Self.S
    var _f: Self.F

    @inline(.always)
    def __init__(out self, var inner: Self.S, var f: Self.F):
        comptime assert (
            Self.S.Error == Self.InnerErr
        ), "MapErrorService input type must match inner Service.Error"
        self._inner = inner^
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.S.Request, tok: StopToken
    ) raises Self.OuterErr -> Self.S.Response:
        comptime assert (
            Self.S.Error == Self.InnerErr
        ), "MapErrorService input type must match inner Service.Error"
        try:
            return self._inner.call(io, req^, tok)
        except err:
            raise self._f(rebind_var[Self.InnerErr](err^))

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct MapErrorLayer[
    InnerErr: Movable & Deinitable,
    OuterErr: Movable & Deinitable,
    F: def(var InnerErr) -> OuterErr,
](
    Copyable where conforms_to(F, Copyable),
    Deinitable where conforms_to(F, Deinitable),
    Layer,
    Movable,
    Send where conforms_to(F, Send),
    Sync where conforms_to(F, Sync),
):
    """Middleware `Layer` transforming errors via `f` (`svc | map_error(f)`)."""

    comptime Wrapped[S: Service] = MapErrorService[
        S, Self.InnerErr, Self.OuterErr, Self.F
    ]

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        comptime assert (
            S.Error == Self.InnerErr
        ), "MapErrorLayer input type must match inner Service.Error"
        return MapErrorService[S, Self.InnerErr, Self.OuterErr, Self.F](
            inner^, self._f^
        )

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        inner_make.on_shard_shutdown(io, svc._inner)


@inline(.always)
def map_error[
    InnerErr: Movable & Deinitable,
    OuterErr: Movable & Deinitable,
    F: def(var InnerErr) -> OuterErr,
](var f: F) -> MapErrorLayer[InnerErr, OuterErr, F]:
    """Creates a pipeable error-mapping `Layer`."""
    return MapErrorLayer[InnerErr, OuterErr, F](f^)


struct StopCheckService[S: Service](
    Copyable where conforms_to(S, Copyable),
    Deinitable where conforms_to(S, Deinitable),
    Movable,
    Send where conforms_to(S, Send),
    Service,
    Sync where conforms_to(S, Sync),
):
    """Short-circuits calls with `IoError.STOPPED` when `tok.stop_requested()`.
    """

    comptime Request = Self.S.Request
    comptime Response = Self.S.Response
    comptime Error = IoError

    var _inner: Self.S

    @inline(.always)
    def __init__(out self, var inner: Self.S):
        comptime assert (
            Self.S.Error == IoError
        ), "StopCheckService requires inner S.Error == IoError"
        comptime assert conforms_to(Self.S.Request, Deinitable) or conforms_to(
            Self.S.Request, LinearCancelable
        ), (
            "StopCheckService requires S.Request to conform to Deinitable or"
            " LinearCancelable so stopped requests can be safely"
            " dropped/canceled"
        )
        self._inner = inner^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.S.Request, tok: StopToken
    ) raises IoError -> Self.S.Response:
        comptime assert (
            Self.S.Error == IoError
        ), "StopCheckService requires inner S.Error == IoError"
        comptime assert conforms_to(Self.S.Request, Deinitable) or conforms_to(
            Self.S.Request, LinearCancelable
        ), (
            "StopCheckService requires S.Request to conform to Deinitable or"
            " LinearCancelable so stopped requests can be safely"
            " dropped/canceled"
        )
        if tok.stop_requested():
            _cancel_or_drop_req(req^)
            raise IoError.STOPPED
        try:
            return self._inner.call(io, req^, tok)
        except err:
            raise rebind_var[IoError](err^)

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct StopCheckLayer(
    Copyable, Defaultable, Deinitable, Layer, Movable, Send, Sync
):
    """Middleware `Layer` rejecting requests when `StopToken` is already stopped.
    """

    comptime Wrapped[S: Service] = StopCheckService[S]

    @inline(.always)
    def __init__(out self):
        pass

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> StopCheckService[S]:
        return StopCheckService[S](inner^)

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        inner_make.on_shard_shutdown(io, svc._inner)


@inline(.always)
def stop_check() -> StopCheckLayer:
    """Creates a pipeable stop-token short-circuit `Layer`."""
    return StopCheckLayer()


struct ObserveService[
    S: Service,
    Req: Movable,
    Resp: Movable,
    OnReq: def(Req) -> None,
    OnResp: def(Resp) -> None,
](
    Copyable where (
        conforms_to(S, Copyable)
        and conforms_to(OnReq, Copyable)
        and conforms_to(OnResp, Copyable)
    ),
    Deinitable where (
        conforms_to(S, Deinitable)
        and conforms_to(OnReq, Deinitable)
        and conforms_to(OnResp, Deinitable)
    ),
    Movable,
    Send where (
        conforms_to(S, Send)
        and conforms_to(OnReq, Send)
        and conforms_to(OnResp, Send)
    ),
    Service,
    Sync where (
        conforms_to(S, Sync)
        and conforms_to(OnReq, Sync)
        and conforms_to(OnResp, Sync)
    ),
):
    """Zero-alloc request/response observer middleware (metrics, tracing, logging).
    """

    comptime Request = Self.S.Request
    comptime Response = Self.S.Response
    comptime Error = Self.S.Error

    var _inner: Self.S
    var _on_req: Self.OnReq
    var _on_resp: Self.OnResp

    @inline(.always)
    def __init__(
        out self,
        var inner: Self.S,
        var on_req: Self.OnReq,
        var on_resp: Self.OnResp,
    ):
        comptime assert (
            Self.S.Request == Self.Req
        ), "ObserveService request type must match inner Service.Request"
        comptime assert (
            Self.S.Response == Self.Resp
        ), "ObserveService response type must match inner Service.Response"
        self._inner = inner^
        self._on_req = on_req^
        self._on_resp = on_resp^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.S.Request, tok: StopToken
    ) raises Self.S.Error -> Self.S.Response:
        comptime assert (
            Self.S.Request == Self.Req
        ), "ObserveService request type must match inner Service.Request"
        comptime assert (
            Self.S.Response == Self.Resp
        ), "ObserveService response type must match inner Service.Response"
        self._on_req(rebind[Self.Req](req))
        var resp = self._inner.call(io, req^, tok)
        self._on_resp(rebind[Self.Resp](resp))
        return resp^

    @inline(.always)
    def on_shard_shutdown[I: Io](mut self, mut io: I):
        self._inner.on_shard_shutdown(io)


struct ObserveLayer[
    Req: Movable,
    Resp: Movable,
    OnReq: def(Req) -> None,
    OnResp: def(Resp) -> None,
](
    Copyable where conforms_to(OnReq, Copyable) and conforms_to(
        OnResp, Copyable
    ),
    Deinitable where conforms_to(OnReq, Deinitable) and conforms_to(
        OnResp, Deinitable
    ),
    Layer,
    Movable,
    Send where conforms_to(OnReq, Send) and conforms_to(OnResp, Send),
    Sync where conforms_to(OnReq, Sync) and conforms_to(OnResp, Sync),
):
    """Middleware `Layer` invoking zero-alloc observers around `inner.call`."""

    comptime Wrapped[S: Service] = ObserveService[
        S, Self.Req, Self.Resp, Self.OnReq, Self.OnResp
    ]

    var _on_req: Self.OnReq
    var _on_resp: Self.OnResp

    @inline(.always)
    def __init__(out self, var on_req: Self.OnReq, var on_resp: Self.OnResp):
        self._on_req = on_req^
        self._on_resp = on_resp^

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        comptime assert (
            S.Request == Self.Req
        ), "ObserveLayer request type must match inner Service.Request"
        comptime assert (
            S.Response == Self.Resp
        ), "ObserveLayer response type must match inner Service.Response"
        return ObserveService[S, Self.Req, Self.Resp, Self.OnReq, Self.OnResp](
            inner^, self._on_req^, self._on_resp^
        )

    @inline(.always)
    def shutdown_wrapped[
        I: Io,
        M: MakeService,
    ](mut self, mut io: I, mut svc: Self.Wrapped[M.Svc], mut inner_make: M,):
        inner_make.on_shard_shutdown(io, svc._inner)


@inline(.always)
def observe[
    Req: Movable,
    Resp: Movable,
    OnReq: def(Req) -> None,
    OnResp: def(Resp) -> None,
](var on_req: OnReq, var on_resp: OnResp) -> ObserveLayer[
    Req, Resp, OnReq, OnResp
]:
    """Creates a pipeable request/response observation `Layer`."""
    return ObserveLayer[Req, Resp, OnReq, OnResp](on_req^, on_resp^)
