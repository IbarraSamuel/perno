"""Option B zero-vtable, zero-TLS composable `Service` and `Layer` middleware.

Monomorphized request/response abstraction for Perno servers and protocol
ecosystems (`perno-http`, `perno-rpc`, `perno-grpc`, etc.):

- **Zero vtables / zero heap boxing**: every `Layer` wraps the inner `Service`
  as a static concrete struct, so the Mojo compiler fully inlines middleware
  chains into a single hot function (`alloc_spy == 0`).
- **Zero ambient TLS (`LD-5`)**: every `Service.call` receives `mut io: I`
  (`I: Io`) and an explicit `StopToken` in registers.
- **Pipeable composition (`|`)**:
  - `svc | layer` wraps a `Service` with a `Layer`.
  - `layer_a | layer_b` composes two `Layer`s into a reusable `StackLayer`
    (`inner_layer | outer_layer`: `outer_layer` executes first on request and
    last on response).
  - `ServiceBuilder` provides fluent outer-to-inner assembly.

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
from std.memory import Pointer, forget_deinit

from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.io.traits import Io


@inline(.always)
def _drop_if_deinitable[T: Movable](var val: T):
    comptime if conforms_to(T, Deinitable):
        _ = (
            Pointer(to=val)
            .unsafe_bitcast[downcast[T, Deinitable]]()
            .unsafe_take_pointee()
        )
    forget_deinit(val^)


# ===-----------------------------------------------------------------------===#
# Core Traits: `Service` & `Layer`
# ===-----------------------------------------------------------------------===#


trait Layer(Movable):
    """Zero-vtable middleware factory wrapping an inner `Service`."""

    comptime Wrapped[S: Service]: Service

    def layer[S: Service](deinit self, var inner: S) -> Self.Wrapped[S]:
        ...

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
    def __or__[
        _SvcLayer: Layer
    ](deinit self, var layer: _SvcLayer) -> _SvcLayer.Wrapped[Self]:
        """Wraps `self` in middleware `layer` (`svc | layer`)."""
        return layer^.layer(self^)


# ===-----------------------------------------------------------------------===#
# Layer Composition: `IdentityLayer`, `StackLayer`, `ServiceBuilder`
# ===-----------------------------------------------------------------------===#


struct IdentityLayer(Copyable, Defaultable, Deinitable, Layer):
    """No-op identity middleware (`svc | IdentityLayer()` returns `svc`)."""

    comptime Wrapped[S: Service] = S

    @inline(.always)
    def __init__(out self):
        pass

    @inline(.always)
    def layer[S: Service](deinit self, var inner: S) -> S:
        return inner^


struct StackLayer[Inner: Layer, Outer: Layer](
    Deinitable where conforms_to(Inner, Deinitable) and conforms_to(
        Outer, Deinitable
    ),
    Layer,
):
    """Static composition of two layers (`inner | outer`).

    Applying `StackLayer(inner, outer)` to `svc` produces
    `outer.layer(inner.layer(svc))` with zero indirection.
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


struct ServiceBuilder[L: Layer = IdentityLayer](
    Deinitable where conforms_to(L, Deinitable),
    Movable,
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


# ===-----------------------------------------------------------------------===#
# Leaf Services: `PureService` (`service_fn`) & `TryService` (`try_service_fn`)
# ===-----------------------------------------------------------------------===#


struct PureService[
    Req: Movable,
    Resp: Movable,
    F: def(var Req) -> Resp,
](
    Deinitable where conforms_to(F, Deinitable),
    Service,
):
    """Lifts a pure `def(var Req) -> Resp` function/closure into a `Service`.

    Honors cooperative cancellation: if `tok.stop_requested()` is true and
    `Req` is `Deinitable`, raises `IoError.STOPPED` without invoking `F`.
    """

    comptime Request = Self.Req
    comptime Response = Self.Resp
    comptime Error = IoError

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def call[
        I: Io
    ](
        mut self, mut io: I, var req: Self.Req, tok: StopToken
    ) raises IoError -> Self.Resp:
        comptime if conforms_to(Self.Req, Deinitable):
            if tok.stop_requested():
                _drop_if_deinitable(req^)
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
    Deinitable where conforms_to(F, Deinitable),
    Service,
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
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Service,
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


struct MapRequestLayer[
    OuterReq: Movable,
    InnerReq: Movable,
    F: def(var OuterReq) -> InnerReq,
](
    Deinitable where conforms_to(F, Deinitable),
    Layer,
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
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Service,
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


struct MapResponseLayer[
    InnerResp: Movable,
    OuterResp: Movable,
    F: def(var InnerResp) -> OuterResp,
](
    Deinitable where conforms_to(F, Deinitable),
    Layer,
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
    Deinitable where conforms_to(S, Deinitable) and conforms_to(F, Deinitable),
    Service,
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


struct MapErrorLayer[
    InnerErr: Movable & Deinitable,
    OuterErr: Movable & Deinitable,
    F: def(var InnerErr) -> OuterErr,
](
    Deinitable where conforms_to(F, Deinitable),
    Layer,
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
def map_error[
    InnerErr: Movable & Deinitable,
    OuterErr: Movable & Deinitable,
    F: def(var InnerErr) -> OuterErr,
](var f: F) -> MapErrorLayer[InnerErr, OuterErr, F]:
    """Creates a pipeable error-mapping `Layer`."""
    return MapErrorLayer[InnerErr, OuterErr, F](f^)


struct StopCheckService[S: Service](
    Deinitable where conforms_to(S, Deinitable),
    Service,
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
        comptime if conforms_to(Self.S.Request, Deinitable):
            if tok.stop_requested():
                _drop_if_deinitable(req^)
                raise IoError.STOPPED
        try:
            return self._inner.call(io, req^, tok)
        except err:
            raise rebind_var[IoError](err^)


struct StopCheckLayer(Copyable, Defaultable, Deinitable, Layer):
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
    Deinitable where (
        conforms_to(S, Deinitable)
        and conforms_to(OnReq, Deinitable)
        and conforms_to(OnResp, Deinitable)
    ),
    Service,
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


struct ObserveLayer[
    Req: Movable,
    Resp: Movable,
    OnReq: def(Req) -> None,
    OnResp: def(Resp) -> None,
](
    Deinitable where conforms_to(OnReq, Deinitable) and conforms_to(
        OnResp, Deinitable
    ),
    Layer,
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
