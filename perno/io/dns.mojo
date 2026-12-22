"""Layer 5 non-blocking async DNS resolution (`resolve_host`, `connect_host`, `AsyncDnsResolver`).

- Literal IPv4/IPv6 fast path: parses locally with zero syscalls and zero
  thread offload.
- Hostnames (`resolve_host` / `connect_host`): runs POSIX `getaddrinfo`
  **off the reactor thread** via `io.io_blocking` (bounded persistent
  `BlockingFilePool` / `BlockingPoolHandle`, zero per-call `Thread.spawn`),
  cooperatively suspending the caller so the P-core shard never stalls. Always
  frees results with `freeaddrinfo`.
- Opt-in pure-async RFC 1035 resolver (`AsyncDnsResolver`, `2.4`): async UDP
  (`UdpSocket`) with automatic 2-byte-length-prefixed TCP (`TcpStream`)
  fallback on `TC` truncation, name compression pointer decoding, A/AAAA
  support, and a bounded zero-allocation (`alloc_spy == 0` on cache hit) TTL
  cache driven by `io.io_now_ns()`.
- Deterministic DST under `SimProactor` (`io.io_is_simulated()`): resolves
  literals, custom virtual DNS records (`add_dns_record`), and `"localhost"`
  deterministically via `io.io_sim_dns_lookup` with TTL expiry, `NXDOMAIN`,
  lookup delay, and failover fault injection without touching host DNS;
  supports virtual UDP/TCP mock nameservers in `AsyncDnsResolver`.
- Zero TLS (`LD-5`).
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import c_int, external_call
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.stop import StopCallbackNode, StopToken, TimeoutStopGuard
from perno.io.tcp import SockAddr, TcpStream
from perno.io.traits import Io, WaitNode
from perno.io.udp import UdpSocket
from perno.proactor.traits import BlockingWorkFn
from perno.sync.primitives import SpinLock
from perno.sys.posix import errno_val
from perno.sys.thread import pthread_create_opt, pthread_self
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNSPEC,
    EAI_ADDRFAMILY,
    EAI_AGAIN,
    EAI_BADFLAGS,
    EAI_FAIL,
    EAI_FAMILY,
    EAI_MEMORY,
    EAI_NODATA,
    EAI_NONAME,
    EAI_OVERFLOW,
    EAI_SERVICE,
    EAI_SOCKTYPE,
    EAI_SYSTEM,
    SOCK_STREAM,
    addrinfo,
    addrinfo_addr,
    addrinfo_addrlen,
    addrinfo_family,
    addrinfo_next,
    freeaddrinfo,
    getaddrinfo,
    htons,
    make_addrinfo_hints,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_linux,
    sockaddr_in6_macos,
    sockaddr_in_linux,
    sockaddr_in_macos,
    sockaddr_storage,
)


def _map_eai_error(code: c_int, sys_errno: Int32) -> IoError:
    """Maps a `getaddrinfo` `EAI_*` return code to a Perno `IoError`."""
    if code == EAI_AGAIN:
        return IoError.AGAIN
    if code == EAI_MEMORY:
        return IoError.NOMEM
    if code == EAI_BADFLAGS or code == EAI_SOCKTYPE or code == EAI_OVERFLOW:
        return IoError.INVAL
    if code == EAI_FAMILY:
        return IoError.NOT_SUPPORTED
    if (
        code == EAI_NONAME
        or code == EAI_NODATA
        or code == EAI_SERVICE
        or code == EAI_ADDRFAMILY
    ):
        return IoError.NOENT
    if code == EAI_SYSTEM:
        if sys_errno != 0:
            return IoError.from_errno(sys_errno)
        return IoError.IO
    if code == EAI_FAIL:
        return IoError.IO
    return IoError.IO


def _append_unique(mut out: List[SockAddr], var addr: SockAddr):
    for i in range(len(out)):
        if out[i] == addr:
            return
    out.append(addr^)


struct _DnsResolveReq(not Movable):
    var host: String
    var family: c_int
    var port: UInt16
    var out: MutPointer[List[SockAddr], MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        var host: String,
        family: c_int,
        port: UInt16,
        out_list: MutPointer[List[SockAddr], MutUnsafeUntrackedOrigin],
    ):
        self.host = host^
        self.family = family
        self.port = port
        self.out = out_list


def _dns_resolve_worker(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = ctx.unsafe_bitcast[_DnsResolveReq]()
        var hints = make_addrinfo_hints(
            family=req[].family,
            socktype=SOCK_STREAM,
            protocol=0,
            flags=0,
        )
        var res_opt: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]] = None
        var rc = getaddrinfo(req[].host, Pointer(to=hints), Pointer(to=res_opt))
        if rc != 0:
            var sys_err = errno_val() if rc == EAI_SYSTEM else Int32(0)
            return _map_eai_error(rc, sys_err).code

        if case .some(head) = res_opt:
            var cur_opt: Optional[
                MutOpaquePointer[MutUnsafeUntrackedOrigin]
            ] = Optional(head)
            var port_be = htons(req[].port)
            while True:
                if case .some(cur) = cur_opt:
                    ref ai = cur.unsafe_bitcast[addrinfo]()[]
                    var fam = addrinfo_family(ai)
                    var alen = addrinfo_addrlen(ai)
                    if case .some(sa_raw) = addrinfo_addr(ai):
                        if (
                            fam == AF_INET
                            and Int(alen) >= size_of[sockaddr_in]()
                        ):
                            var storage = sockaddr_storage()
                            comptime if CompilationTarget.is_macos():
                                var sa = sa_raw.unsafe_bitcast[
                                    sockaddr_in_macos
                                ]()[].copy()
                                sa.sin_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in_macos
                                ]().unsafe_write(sa^)
                            else:
                                var sa = sa_raw.unsafe_bitcast[
                                    sockaddr_in_linux
                                ]()[].copy()
                                sa.sin_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in_linux
                                ]().unsafe_write(sa^)
                            _append_unique(
                                req[].out[],
                                SockAddr(
                                    storage, UInt32(size_of[sockaddr_in]())
                                ),
                            )
                        elif (
                            fam == AF_INET6
                            and Int(alen) >= size_of[sockaddr_in6]()
                        ):
                            var storage = sockaddr_storage()
                            comptime if CompilationTarget.is_macos():
                                var sa6 = sa_raw.unsafe_bitcast[
                                    sockaddr_in6_macos
                                ]()[].copy()
                                sa6.sin6_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in6_macos
                                ]().unsafe_write(sa6^)
                            else:
                                var sa6 = sa_raw.unsafe_bitcast[
                                    sockaddr_in6_linux
                                ]()[].copy()
                                sa6.sin6_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in6_linux
                                ]().unsafe_write(sa6^)
                            _append_unique(
                                req[].out[],
                                SockAddr(
                                    storage, UInt32(size_of[sockaddr_in6]())
                                ),
                            )
                    cur_opt = addrinfo_next(ai)
                else:
                    break
            freeaddrinfo(head)

        var count = len(req[].out[])
        if count == 0:
            return IoError.NOENT.code
        return Int32(count)
    else:
        return IoError.NOT_SUPPORTED.code


def resolve_host[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
) raises IoError -> List[SockAddr]:
    """Resolves `host:port` asynchronously without stalling the reactor thread (`2.4`).

    - Literal IPv4/IPv6 addresses return immediately with zero syscalls.
    - Under `SimProactor` (`io.io_is_simulated()`), only literals and
      `"localhost"` (`127.0.0.1` / `::1`) resolve deterministically.
    - Otherwise offloads `getaddrinfo` onto the bounded persistent blocking pool
      via `io.io_blocking` and frees results with `freeaddrinfo`.
    """
    if host.byte_length() == 0:
        raise IoError.INVAL

    # Literal IPv4 / IPv6 fast path (zero syscalls, no worker offload).
    try:
        var lit = SockAddr.parse_ip(host, port)
        if family != Int32(AF_UNSPEC):
            if family == Int32(AF_INET) and not lit.is_ipv4():
                raise IoError.NOENT
            if family == Int32(AF_INET6) and not lit.is_ipv6():
                raise IoError.NOENT
            if family != Int32(AF_INET) and family != Int32(AF_INET6):
                raise IoError.NOT_SUPPORTED
        var out = List[SockAddr](capacity=1)
        out.append(lit^)
        return out^
    except err:
        if err != IoError.INVAL:
            raise err

    # Deterministic DST path on `SimProactor` (`6.3`).
    if io.io_is_simulated():
        if (
            family != Int32(AF_UNSPEC)
            and family != Int32(AF_INET)
            and family != Int32(AF_INET6)
        ):
            raise IoError.NOT_SUPPORTED
        var sim_res = io.io_sim_dns_lookup(host)
        var eff_port = port if port != UInt16(0) else sim_res[1]
        var out = List[SockAddr](capacity=len(sim_res[0]))
        for i in range(len(sim_res[0])):
            var sa = SockAddr.parse_ip(sim_res[0][i], eff_port)
            if family == Int32(AF_INET) and not sa.is_ipv4():
                continue
            if family == Int32(AF_INET6) and not sa.is_ipv6():
                continue
            _append_unique(out, sa^)
        if len(out) == 0:
            raise IoError.NOENT
        return out^

    var results = List[SockAddr]()
    var req = _DnsResolveReq(
        host.copy(),
        c_int(family),
        port,
        Pointer(to=results).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var ctx = (
        Pointer(to=req)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ctx)
    _ = io.io_blocking(_dns_resolve_worker, ctx)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ctx)
    _ = req
    return results^


comptime _DNS_WIN_NONE: UInt8 = 0
comptime _DNS_WIN_DONE: UInt8 = 1
comptime _DNS_WIN_TIMEOUT: UInt8 = 2
comptime _DNS_WIN_STOPPED: UInt8 = 3


struct _DetachedDnsState(not Movable):
    """Refcounted heap state for cancelable/timed-out `resolve_host_with` offload.

    Allows the caller fiber to wake immediately on timeout or `StopToken` and
    return safely while an uninterruptible libc `getaddrinfo` call finishes on a
    detached OS thread without touching any caller stack memory or starving
    `BlockingFilePool` file-I/O workers.
    """

    var marshal_hdr: IntrusiveOpHeader
    var stop_marshal_hdr: IntrusiveOpHeader
    var host: String
    var family: c_int
    var port: UInt16
    var results: List[SockAddr]
    var res_code: Int32
    var refcount: Atomic[Int32]
    var lock: SpinLock
    var wait_node: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]]
    var owner_tid: UInt
    var worker_handle: WorkerHandle
    var winner: UInt8
    var stop_marshaled: Bool
    var custom_work: Optional[BlockingWorkFn]

    def __init__(
        out self,
        var host: String,
        family: c_int,
        port: UInt16,
        owner_tid: UInt,
        worker_handle: WorkerHandle,
        custom_work: Optional[BlockingWorkFn] = None,
    ):
        self.marshal_hdr = IntrusiveOpHeader(
            OpKind.TASK, _on_detached_dns_worker_marshaled
        )
        self.stop_marshal_hdr = IntrusiveOpHeader(
            OpKind.TASK, _on_detached_dns_stop_marshaled
        )
        self.host = host^
        self.family = family
        self.port = port
        self.results = List[SockAddr]()
        self.res_code = Int32(0)
        self.refcount = Atomic[Int32](Int32(2))
        self.lock = SpinLock()
        self.wait_node = None
        self.owner_tid = owner_tid
        self.worker_handle = worker_handle
        self.winner = _DNS_WIN_NONE
        self.stop_marshaled = False
        self.custom_work = custom_work


@inline(.always)
def _detached_dns_release(
    st: MutPointer[_DetachedDnsState, MutUnsafeUntrackedOrigin]
):
    if (
        st[].refcount.fetch_sub[ordering=Ordering.acquire_release](Int32(1))
        == 1
    ):
        st.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=st,
                layout=Layout[_DetachedDnsState](length=1),
            )
        )


def _on_detached_dns_worker_marshaled(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    _ = res
    _ = flags
    var st = op.unsafe_bitcast[_DetachedDnsState]()
    st[].lock.lock()
    var wn_opt = st[].wait_node
    var code = Int32(0)
    if st[].winner == _DNS_WIN_DONE:
        code = st[].res_code
        st[].wait_node = None
    else:
        wn_opt = None
    st[].lock.unlock()
    if case .some(wn) = wn_opt:
        wn[].notify_done(worker, Int64(0), code)
    _detached_dns_release(st)


def _on_detached_dns_stop_marshaled(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    _ = res
    _ = flags
    # `stop_marshal_hdr` is immediately after `marshal_hdr` (offset `size_of[IntrusiveOpHeader]()`).
    var st_addr = Int(UInt(Int(op)) - UInt(size_of[IntrusiveOpHeader]()))
    var st = MutPointer[_DetachedDnsState, MutUnsafeUntrackedOrigin](
        unsafe_from_address=st_addr
    )
    st[].lock.lock()
    var wn_opt: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]] = None
    if st[].winner == _DNS_WIN_NONE:
        st[].winner = _DNS_WIN_STOPPED
        wn_opt = st[].wait_node
        st[].wait_node = None
    st[].lock.unlock()
    if case .some(wn) = wn_opt:
        wn[].notify_done(worker, Int64(0), IoError.STOPPED.code)
    _detached_dns_release(st)


struct _DetachedDnsTimerBox(not Movable):
    var hdr: IntrusiveOpHeader
    var state: MutPointer[_DetachedDnsState, MutUnsafeUntrackedOrigin]

    def __init__(
        out self, state: MutPointer[_DetachedDnsState, MutUnsafeUntrackedOrigin]
    ):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self.state = state

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        _ = res
        _ = flags
        var box_ptr = op.unsafe_bitcast[Self]()
        var st = box_ptr[].state
        st[].lock.lock()
        var wn_opt: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None
        if st[].winner == _DNS_WIN_NONE:
            st[].winner = _DNS_WIN_TIMEOUT
            wn_opt = st[].wait_node
            st[].wait_node = None
        st[].lock.unlock()
        if case .some(wn) = wn_opt:
            wn[].notify_done(worker, Int64(0), IoError.TIMED_OUT.code)


def _on_detached_dns_stop(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
):
    var st = ctx.unsafe_bitcast[_DetachedDnsState]()
    if pthread_self() == st[].owner_tid:
        st[].lock.lock()
        var wn_opt: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None
        if st[].winner == _DNS_WIN_NONE:
            st[].winner = _DNS_WIN_STOPPED
            wn_opt = st[].wait_node
            st[].wait_node = None
        st[].lock.unlock()
        if case .some(wn) = wn_opt:
            wn[].notify_done(worker, Int64(0), IoError.STOPPED.code)
        return

    st[].lock.lock()
    var should_marshal = (
        st[].winner == _DNS_WIN_NONE
        and Bool(st[].wait_node)
        and not st[].stop_marshaled
    )
    var wh = st[].worker_handle
    if should_marshal:
        st[].stop_marshaled = True
        _ = st[].refcount.fetch_add[ordering=Ordering.relaxed](Int32(1))
    st[].lock.unlock()
    if should_marshal:
        var stop_hdr = Pointer(to=st[].stop_marshal_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = wh.wake_remote(stop_hdr)


def _detached_dns_thread_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    var st = arg.unsafe_bitcast[_DetachedDnsState]()
    var req = _DnsResolveReq(
        st[].host.copy(),
        st[].family,
        st[].port,
        Pointer(to=st[].results).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var req_ctx = (
        Pointer(to=req)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var rc: Int32
    if case .some(work_fn) = st[].custom_work:
        rc = work_fn(req_ctx)
    else:
        rc = _dns_resolve_worker(req_ctx)
    _ = req
    st[].lock.lock()
    st[].res_code = rc
    var should_wake = st[].winner == _DNS_WIN_NONE and Bool(st[].wait_node)
    var wh = st[].worker_handle
    if should_wake:
        st[].winner = _DNS_WIN_DONE
        _ = st[].refcount.fetch_add[ordering=Ordering.relaxed](Int32(1))
    st[].lock.unlock()

    if should_wake:
        var hdr = Pointer(to=st[].marshal_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = wh.wake_remote(hdr)

    _detached_dns_release(st)
    return None


def _resolve_host_with_impl[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
    timeout: Optional[Duration] = None,
    stop_token: StopToken = StopToken(),
    custom_work: Optional[BlockingWorkFn] = None,
) raises IoError -> List[SockAddr]:
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if host.byte_length() == 0:
        raise IoError.INVAL

    # Literal IPv4 / IPv6 fast path (zero syscalls, no worker offload).
    if not custom_work:
        try:
            var lit = SockAddr.parse_ip(host, port)
            if family != Int32(AF_UNSPEC):
                if family == Int32(AF_INET) and not lit.is_ipv4():
                    raise IoError.NOENT
                if family == Int32(AF_INET6) and not lit.is_ipv6():
                    raise IoError.NOENT
                if family != Int32(AF_INET) and family != Int32(AF_INET6):
                    raise IoError.NOT_SUPPORTED
            var out = List[SockAddr](capacity=1)
            out.append(lit^)
            return out^
        except err:
            if err != IoError.INVAL:
                raise err

    var deadline_ns: Optional[UInt64] = None
    if case .some(dur) = timeout:
        deadline_ns = Optional(io.io_now_ns() + dur.as_ns())

    # Cancelable detached offload when running on a shard-backed async Io with
    # a timeout or stop_token: caller wakes immediately on deadline/stop without
    # waiting for a stuck libc `getaddrinfo` or starving `BlockingFilePool`.
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var want_cancelable = (
            not io.io_is_simulated()
            and io.supports_concurrency()
            and io.worker().can_wake_remote()
            and (
                Bool(timeout) or stop_token.stop_possible() or Bool(custom_work)
            )
        )
        if want_cancelable:
            var st_alloc = alloc(Layout[_DetachedDnsState](length=1))
            var st_ptr = (
                st_alloc
                ^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var my_tid = pthread_self()
            var wh_copy = io.worker()

            def _mk_state() {
                imm host,
                imm family,
                imm port,
                imm my_tid,
                imm wh_copy,
                imm custom_work,
            } -> _DetachedDnsState:
                return _DetachedDnsState(
                    host.copy(),
                    c_int(family),
                    port,
                    my_tid,
                    wh_copy,
                    custom_work,
                )

            st_ptr.unsafe_write(init_with=_mk_state)

            var wn = WaitNode()
            wn.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            st_ptr[].wait_node = Optional(wn_ptr)

            var tbox = _DetachedDnsTimerBox(st_ptr)
            var tnode = TimerNode()
            var timer_armed = False
            if case .some(dur) = timeout:
                var thdr = Pointer(to=tbox.hdr).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var tnode_ptr = Pointer(to=tnode).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                tnode_ptr[].header = Optional(thdr)
                io.worker().schedule_timer(tnode_ptr, dur.as_ns())
                timer_armed = True

            var stop_node = StopCallbackNode()
            var stop_armed = False
            if stop_token.stop_possible():
                stop_node.callback = _on_detached_dns_stop
                stop_node.ctx = st_ptr.unsafe_bitcast[NoneType]()
                var snode_ptr = Pointer(to=stop_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                if not stop_token.register_callback(snode_ptr, io.worker()):
                    # Already stopped before thread spawn.
                    if timer_armed:
                        io.worker().cancel_timer(
                            Pointer(to=tnode).unsafe_origin_cast[
                                MutUnsafeUntrackedOrigin
                            ]()
                        )
                    st_ptr[].wait_node = None
                    _detached_dns_release(st_ptr)  # worker ref
                    _detached_dns_release(st_ptr)  # caller ref
                    _ = tbox
                    _ = tnode
                    _ = stop_node
                    _ = wn
                    raise IoError.STOPPED
                stop_armed = True

            var tid: UInt = 0
            var spawn_rc = pthread_create_opt(
                Pointer(to=tid),
                _detached_dns_thread_entry,
                st_ptr.unsafe_bitcast[NoneType](),
            )
            if spawn_rc != 0:
                if stop_armed:
                    stop_token.unregister_callback(
                        Pointer(to=stop_node).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
                if timer_armed:
                    io.worker().cancel_timer(
                        Pointer(to=tnode).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
                st_ptr[].lock.lock()
                st_ptr[].wait_node = None
                st_ptr[].lock.unlock()
                _detached_dns_release(st_ptr)  # worker ref
                _detached_dns_release(st_ptr)  # caller ref
                _ = tbox
                _ = tnode
                _ = stop_node
                _ = wn
                raise IoError.from_errno(spawn_rc)
            _ = external_call["pthread_detach", c_int](tid)

            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](wn_ptr)
            var await_err = IoError.OK
            try:
                io.io_await_wait_node(wn_ptr)
            except err:
                await_err = err
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](wn_ptr)

            # Disarm timer and stop callback BEFORE touching/destroying stack locals.
            if timer_armed:
                io.worker().cancel_timer(
                    Pointer(to=tnode).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            if stop_armed:
                stop_token.unregister_callback(
                    Pointer(to=stop_node).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )

            st_ptr[].lock.lock()
            st_ptr[].wait_node = None
            var winner = st_ptr[].winner
            var rc = Int32(0)
            var addrs = List[SockAddr]()
            if winner == _DNS_WIN_DONE:
                rc = st_ptr[].res_code
                if rc >= 0:
                    addrs = st_ptr[].results.copy()
            st_ptr[].lock.unlock()

            _detached_dns_release(st_ptr)
            _ = tbox
            _ = tnode
            _ = stop_node
            _ = wn

            if winner == _DNS_WIN_STOPPED or stop_token.stop_requested():
                raise IoError.STOPPED
            if winner == _DNS_WIN_TIMEOUT:
                raise IoError.TIMED_OUT
            if await_err != IoError.OK:
                raise await_err
            if rc < 0:
                raise IoError(rc)
            return addrs^

    var tmo_guard = TimeoutStopGuard()
    if not tmo_guard.arm_optional(io.worker(), timeout, stop_token):
        tmo_guard.disarm(io.worker())
        raise IoError.STOPPED
    try:
        var addrs = resolve_host(io, host, port, family)
        tmo_guard.disarm(io.worker())
        if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
            raise IoError.STOPPED
        if tmo_guard.was_timed_out():
            raise IoError.TIMED_OUT
        if case .some(dl) = deadline_ns:
            if io.io_now_ns() >= dl:
                raise IoError.TIMED_OUT
        return addrs^
    except err:
        tmo_guard.disarm(io.worker())
        if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
            raise IoError.STOPPED
        if tmo_guard.was_timed_out():
            raise IoError.TIMED_OUT
        raise err


def resolve_host_with[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
    timeout: Optional[Duration] = None,
    stop_token: StopToken = StopToken(),
) raises IoError -> List[SockAddr]:
    """Resolves `host:port` asynchronously with optional `timeout` and `stop_token`.

    - Literal IPv4/IPv6 addresses return immediately with zero syscalls.
    - On shard-backed async `Io`, runs `getaddrinfo` on a detached refcounted
      worker so the calling fiber resumes immediately when `timeout` or
      `stop_token` fires without stalling `BlockingFilePool` or risking stack UAF.
    """
    return _resolve_host_with_impl(
        io, host, port, family, timeout, stop_token, None
    )


def connect_host[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
) raises IoError -> TcpStream:
    """Resolves `host:port` via `resolve_host` and connects to the first reachable address (`2.4`).
    """
    var addrs = resolve_host(io, host, port, family)
    if len(addrs) == 0:
        raise IoError.NOENT
    var last_err = IoError.CONNREFUSED
    for i in range(len(addrs)):
        try:
            return TcpStream.connect(io, addrs[i])
        except err:
            last_err = err
    raise last_err


# ===-----------------------------------------------------------------------===#
# Opt-In Pure-Async RFC 1035 DNS Wire Codec & Bounded TTL Cache (`2.4` Part 2)
# ===-----------------------------------------------------------------------===#

comptime DNS_TYPE_A: UInt16 = 1
comptime DNS_TYPE_CNAME: UInt16 = 5
comptime DNS_TYPE_SOA: UInt16 = 6
comptime DNS_TYPE_AAAA: UInt16 = 28
comptime DNS_CLASS_IN: UInt16 = 1

comptime DNS_FLAG_QR: UInt16 = 0x8000
comptime DNS_FLAG_TC: UInt16 = 0x0200
comptime DNS_FLAG_RD: UInt16 = 0x0100
comptime DNS_RCODE_MASK: UInt16 = 0x000F
comptime DNS_RCODE_OK: UInt16 = 0
comptime DNS_RCODE_FORMERR: UInt16 = 1
comptime DNS_RCODE_SERVFAIL: UInt16 = 2
comptime DNS_RCODE_NXDOMAIN: UInt16 = 3
comptime DNS_RCODE_NOTIMP: UInt16 = 4
comptime DNS_RCODE_REFUSED: UInt16 = 5

comptime DNS_CACHE_CAP: Int = 64
comptime DNS_CACHE_MAX_NAME_LEN: Int = 255
comptime DNS_CACHE_MAX_ADDRS: Int = 8
comptime DNS_DEFAULT_MAX_TTL_SECS: UInt64 = 3600
comptime DNS_DEFAULT_NEGATIVE_TTL_SECS: UInt64 = 60


@inline(.always)
def _dns_read_u16_be(pkt: Span[UInt8, _], off: Int) -> UInt16:
    return (UInt16(pkt[off]) << 8) | UInt16(pkt[off + 1])


@inline(.always)
def _dns_read_u32_be(pkt: Span[UInt8, _], off: Int) -> UInt32:
    return (
        (UInt32(pkt[off]) << 24)
        | (UInt32(pkt[off + 1]) << 16)
        | (UInt32(pkt[off + 2]) << 8)
        | UInt32(pkt[off + 3])
    )


@inline(.always)
def _dns_write_u16_be(
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin], off: Int, v: UInt16
):
    buf[unsafe_offset=off] = UInt8((v >> 8) & 0xFF)
    buf[unsafe_offset=off + 1] = UInt8(v & 0xFF)


@inline(.always)
def _dns_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


def _dns_trimmed_len(name_bytes: Span[UInt8, _]) -> Int:
    var n = len(name_bytes)
    while n > 0 and name_bytes[n - 1] == UInt8(ord(".")):
        n -= 1
    return n


def encode_dns_query_into(
    tx_id: UInt16,
    name: String,
    qtype: UInt16,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    cap: Int,
) raises IoError -> Int:
    """Encodes an RFC 1035 DNS query packet directly into `buf[0..cap]`.

    Returns encoded packet length in bytes. Raises `IoError.INVAL` if `name`
    or buffer capacity is invalid. Zero heap allocations.
    """
    var bytes = name.as_bytes()
    var end = _dns_trimmed_len(bytes)
    if end <= 0 or end > DNS_CACHE_MAX_NAME_LEN:
        raise IoError.INVAL
    if cap < 12 + end + 2 + 4:
        raise IoError.INVAL

    # 12-byte RFC 1035 header
    _dns_write_u16_be(buf, 0, tx_id)
    _dns_write_u16_be(buf, 2, DNS_FLAG_RD)
    _dns_write_u16_be(buf, 4, UInt16(1))  # QDCOUNT = 1
    _dns_write_u16_be(buf, 6, UInt16(0))  # ANCOUNT = 0
    _dns_write_u16_be(buf, 8, UInt16(0))  # NSCOUNT = 0
    _dns_write_u16_be(buf, 10, UInt16(0))  # ARCOUNT = 0

    var out_pos = 12
    var label_start = 0
    for i in range(end + 1):
        var at_sep = (i == end) or (bytes[i] == UInt8(ord(".")))
        if at_sep:
            var label_len = i - label_start
            if label_len <= 0 or label_len > 63:
                raise IoError.INVAL
            if out_pos + 1 + label_len + 5 > cap:
                raise IoError.INVAL
            buf[unsafe_offset=out_pos] = UInt8(label_len)
            out_pos += 1
            for j in range(label_start, i):
                var c = bytes[j]
                if c == 0:
                    raise IoError.INVAL
                buf[unsafe_offset=out_pos] = c
                out_pos += 1
            label_start = i + 1

    buf[unsafe_offset=out_pos] = UInt8(0)
    out_pos += 1
    _dns_write_u16_be(buf, out_pos, qtype)
    _dns_write_u16_be(buf, out_pos + 2, DNS_CLASS_IN)
    return out_pos + 4


def encode_dns_query(
    tx_id: UInt16, name: String, qtype: UInt16, mut out: List[UInt8]
) raises IoError:
    """Encodes an RFC 1035 DNS query packet for `(tx_id, name, qtype)` into `out`.
    """
    var tmp = Array[UInt8, 512](fill=UInt8(0))
    var ptr = tmp.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var n = encode_dns_query_into(tx_id, name, qtype, ptr, 512)
    out.clear()
    for i in range(n):
        out.append(tmp[i])


def skip_dns_name(pkt: Span[UInt8, _], start_off: Int) raises IoError -> Int:
    """Advances past an RFC 1035 domain name (including compression pointers).

    Validates compression pointer targets and rejects cycles/truncation with
    `IoError.INVAL`.
    """
    var n = len(pkt)
    if start_off < 0 or start_off >= n:
        raise IoError.INVAL
    var cur = start_off
    var end_off = -1
    var steps = 0
    while True:
        if cur >= n or steps > 128:
            raise IoError.INVAL
        steps += 1
        var tag = Int(pkt[cur])
        if tag == 0:
            if end_off < 0:
                end_off = cur + 1
            return end_off
        var kind = tag & 0xC0
        if kind == 0xC0:
            if cur + 1 >= n:
                raise IoError.INVAL
            if end_off < 0:
                end_off = cur + 2
            var target = ((tag & 0x3F) << 8) | Int(pkt[cur + 1])
            if target >= n:
                raise IoError.INVAL
            cur = target
        elif kind == 0:
            var label_len = tag
            cur += 1 + label_len
            if cur > n:
                raise IoError.INVAL
        else:
            raise IoError.INVAL


def _map_dns_rcode(rcode: UInt16) -> IoError:
    if rcode == DNS_RCODE_NXDOMAIN:
        return IoError.NOENT
    if rcode == DNS_RCODE_FORMERR:
        return IoError.INVAL
    if rcode == DNS_RCODE_SERVFAIL:
        return IoError.AGAIN
    if rcode == DNS_RCODE_NOTIMP:
        return IoError.NOT_SUPPORTED
    if rcode == DNS_RCODE_REFUSED:
        return IoError.ACCES
    return IoError.IO


def parse_dns_response(
    pkt: Span[UInt8, _],
    expected_tx_id: UInt16,
    qtype: UInt16,
    port: UInt16,
    mut out_addrs: List[SockAddr],
) raises IoError -> Tuple[Bool, UInt32]:
    """Parses an RFC 1035 DNS response packet into `out_addrs`.

    Returns `(truncated, min_ttl_secs)`:
      - If the `TC` (truncated) bit is set, returns `(True, 0)` cleanly so
        callers can fall back to TCP DNS transport.
      - Maps DNS RCODEs (`NXDOMAIN -> NOENT`, `SERVFAIL -> AGAIN`, etc.).
      - Handles compression pointers and extracts matching A (`rdlen=4`) and
        AAAA (`rdlen=16`) RRs when `rclass == IN`.
    """
    var n = len(pkt)
    if n < 12:
        raise IoError.INVAL
    var rx_id = _dns_read_u16_be(pkt, 0)
    if rx_id != expected_tx_id:
        raise IoError.INVAL
    var flags = _dns_read_u16_be(pkt, 2)
    if (flags & DNS_FLAG_QR) == 0:
        raise IoError.INVAL
    if (flags & DNS_FLAG_TC) != 0:
        return (True, UInt32(0))
    var rcode = flags & DNS_RCODE_MASK
    if rcode != DNS_RCODE_OK:
        raise _map_dns_rcode(rcode)

    var qdcount = Int(_dns_read_u16_be(pkt, 4))
    var ancount = Int(_dns_read_u16_be(pkt, 6))
    var nscount = Int(_dns_read_u16_be(pkt, 8))
    var off = 12

    for _ in range(qdcount):
        off = skip_dns_name(pkt, off)
        if off + 4 > n:
            raise IoError.INVAL
        off += 4

    var min_ttl = UInt32.max
    var found_any = False
    for _ in range(ancount):
        off = skip_dns_name(pkt, off)
        if off + 10 > n:
            raise IoError.INVAL
        var rtype = _dns_read_u16_be(pkt, off)
        var rclass = _dns_read_u16_be(pkt, off + 2)
        var ttl = _dns_read_u32_be(pkt, off + 4)
        var rdlen = Int(_dns_read_u16_be(pkt, off + 8))
        off += 10
        if off + rdlen > n:
            raise IoError.INVAL

        if rclass == DNS_CLASS_IN and rtype == qtype:
            if rtype == DNS_TYPE_A and rdlen == 4:
                var ip = _dns_read_u32_be(pkt, off)
                _append_unique(out_addrs, SockAddr.ipv4(ip, port))
                if ttl < min_ttl:
                    min_ttl = ttl
                found_any = True
            elif rtype == DNS_TYPE_AAAA and rdlen == 16:
                var ip6 = Array[UInt8, 16](fill=UInt8(0))
                for k in range(16):
                    ip6[k] = pkt[off + k]
                _append_unique(out_addrs, SockAddr.ipv6(ip6, port))
                if ttl < min_ttl:
                    min_ttl = ttl
                found_any = True
        off += rdlen

    if not found_any:
        var found_soa = False
        var soa_ttl = UInt32.max
        for _ in range(nscount):
            if off >= n:
                break
            off = skip_dns_name(pkt, off)
            if off + 10 > n:
                raise IoError.INVAL
            var rtype = _dns_read_u16_be(pkt, off)
            var rclass = _dns_read_u16_be(pkt, off + 2)
            var ttl = _dns_read_u32_be(pkt, off + 4)
            var rdlen = Int(_dns_read_u16_be(pkt, off + 8))
            off += 10
            if off + rdlen > n:
                raise IoError.INVAL
            if rclass == DNS_CLASS_IN and rtype == DNS_TYPE_SOA:
                var rdata_end = off + rdlen
                var p = skip_dns_name(pkt, off)
                p = skip_dns_name(pkt, p)
                if p + 20 > rdata_end:
                    raise IoError.INVAL
                var soa_min = _dns_read_u32_be(pkt, p + 16)
                var eff = ttl if ttl < soa_min else soa_min
                if eff < soa_ttl:
                    soa_ttl = eff
                found_soa = True
            off += rdlen
        min_ttl = soa_ttl if found_soa else UInt32(0)
    return (False, min_ttl)


@inline(.always)
def _sockaddr_with_port(addr: SockAddr, port: UInt16) -> SockAddr:
    var out = addr.copy()
    var be = htons(port)
    if out.is_ipv4():
        comptime if CompilationTarget.is_macos():
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in_macos
            ]()[].sin_port = be
        else:
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in_linux
            ]()[].sin_port = be
    elif out.is_ipv6():
        comptime if CompilationTarget.is_macos():
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in6_macos
            ]()[].sin6_port = be
        else:
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in6_linux
            ]()[].sin6_port = be
    return out^


struct _DnsCacheEntry(Copyable, Defaultable, Movable):
    var valid: Bool
    var qtype: UInt16
    var name_len: UInt16
    var addr_count: UInt8
    var name_bytes: Array[UInt8, DNS_CACHE_MAX_NAME_LEN]
    var addrs: Array[SockAddr, DNS_CACHE_MAX_ADDRS]
    var expires_ns: UInt64
    var last_used_seq: UInt64

    def __init__(out self):
        self.valid = False
        self.qtype = 0
        self.name_len = 0
        self.addr_count = 0
        self.name_bytes = Array[UInt8, DNS_CACHE_MAX_NAME_LEN](fill=UInt8(0))
        self.addrs = Array[SockAddr, DNS_CACHE_MAX_ADDRS](fill=SockAddr())
        self.expires_ns = 0
        self.last_used_seq = 0

    def matches(
        self, name_bytes: Span[UInt8, _], n_len: Int, qtype: UInt16
    ) -> Bool:
        if not self.valid or self.qtype != qtype or Int(self.name_len) != n_len:
            return False
        for i in range(n_len):
            if self.name_bytes[i] != _dns_ascii_lower(name_bytes[i]):
                return False
        return True


struct AsyncDnsResolver(Copyable, Movable):
    """Opt-in pure-async RFC 1035 DNS resolver with UDP+TCP fallback and bounded TTL cache (`2.4`).

    - Sends A (`1`) / AAAA (`28`) queries asynchronously via `UdpSocket`.
    - Automatically falls back to 2-byte length-prefixed `TcpStream` when the
      `TC` (truncated) bit is set in the UDP response.
    - Bounded inline TTL cache (`max_entries <= 64`) achieves **zero heap
      allocations** (`alloc_spy == 0`) on `resolve_into` / `resolve_one` cache
      hits and expires entries against `io.io_now_ns()`.
    """

    var nameserver: SockAddr
    var timeout: Duration
    var max_ttl_secs: UInt64
    var negative_ttl_secs: UInt64
    var cache_hits: Int
    var cache_misses: Int
    var _cap: Int
    var _tx_seq: UInt16
    var _lru_seq: UInt64
    var _cache: List[_DnsCacheEntry]

    def __init__(
        out self,
        nameserver: SockAddr = SockAddr.from_ipv4_octets(
            1, 1, 1, 1, UInt16(53)
        ),
        timeout: Duration = Duration.secs(2),
        max_cache_entries: Int = DNS_CACHE_CAP,
        max_ttl_secs: UInt64 = DNS_DEFAULT_MAX_TTL_SECS,
        negative_ttl_secs: UInt64 = DNS_DEFAULT_NEGATIVE_TTL_SECS,
    ):
        self.nameserver = nameserver.copy()
        self.timeout = timeout
        self.max_ttl_secs = max_ttl_secs
        self.negative_ttl_secs = negative_ttl_secs
        self.cache_hits = 0
        self.cache_misses = 0
        var c = max_cache_entries
        if c < 1:
            c = 1
        if c > DNS_CACHE_CAP:
            c = DNS_CACHE_CAP
        self._cap = c
        self._tx_seq = UInt16(0x1024)
        self._lru_seq = 0
        self._cache = List[_DnsCacheEntry](capacity=c)
        for _ in range(c):
            self._cache.append(_DnsCacheEntry())

    @inline(.always)
    def clear_cache(mut self):
        for i in range(self._cap):
            self._cache[i].valid = False
        self.cache_hits = 0
        self.cache_misses = 0

    def cache_size(self) -> Int:
        var count = 0
        for i in range(self._cap):
            if self._cache[i].valid:
                count += 1
        return count

    @inline(.always)
    def _next_tx_id(mut self) -> UInt16:
        self._tx_seq += UInt16(1)
        if self._tx_seq == 0:
            self._tx_seq = UInt16(1)
        return self._tx_seq

    def _lookup_cache(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        port: UInt16,
        now_ns: UInt64,
        mut out_addrs: List[SockAddr],
    ) -> Int:
        """Looks up `(name, qtype)` in the bounded cache without allocating.

        Returns number of addresses appended to `out_addrs` on hit, or `-1` on miss/expiry.
        """
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                if now_ns >= self._cache[i].expires_ns:
                    self._cache[i].valid = False
                    return -1
                self._lru_seq += 1
                self._cache[i].last_used_seq = self._lru_seq
                var cnt = Int(self._cache[i].addr_count)
                for k in range(cnt):
                    _append_unique(
                        out_addrs,
                        _sockaddr_with_port(self._cache[i].addrs[k], port),
                    )
                return cnt
        return -1

    def _lookup_cache_one(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        port: UInt16,
        now_ns: UInt64,
    ) -> Optional[SockAddr]:
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                if now_ns >= self._cache[i].expires_ns:
                    self._cache[i].valid = False
                    return None
                if self._cache[i].addr_count == 0:
                    return None
                self._lru_seq += 1
                self._cache[i].last_used_seq = self._lru_seq
                return _sockaddr_with_port(self._cache[i].addrs[0], port)
        return None

    def _insert_cache(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        ttl_secs: UInt32,
        now_ns: UInt64,
        addrs: List[SockAddr],
        start_idx: Int,
    ):
        if ttl_secs == 0 or start_idx > len(addrs):
            return
        if n_len <= 0 or n_len > DNS_CACHE_MAX_NAME_LEN:
            return
        var eff_ttl = UInt64(ttl_secs)
        if eff_ttl > self.max_ttl_secs:
            eff_ttl = self.max_ttl_secs
        if eff_ttl == 0:
            return
        var expires = now_ns + eff_ttl * UInt64(1_000_000_000)

        var slot = -1
        var first_free = -1
        var oldest_seq = UInt64.max
        var oldest_slot = 0
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                slot = i
                break
            if not self._cache[i].valid:
                if first_free < 0:
                    first_free = i
            elif self._cache[i].last_used_seq < oldest_seq:
                oldest_seq = self._cache[i].last_used_seq
                oldest_slot = i
        if slot < 0:
            slot = first_free if first_free >= 0 else oldest_slot

        self._lru_seq += 1
        self._cache[slot].valid = True
        self._cache[slot].qtype = qtype
        self._cache[slot].name_len = UInt16(n_len)
        for i in range(n_len):
            self._cache[slot].name_bytes[i] = _dns_ascii_lower(name_bytes[i])
        var n_store = len(addrs) - start_idx
        if n_store > DNS_CACHE_MAX_ADDRS:
            n_store = DNS_CACHE_MAX_ADDRS
        self._cache[slot].addr_count = UInt8(n_store)
        for k in range(n_store):
            self._cache[slot].addrs[k] = _sockaddr_with_port(
                addrs[start_idx + k], UInt16(0)
            )
        self._cache[slot].expires_ns = expires
        self._cache[slot].last_used_seq = self._lru_seq

    def _query_tcp[
        I: Io
    ](
        mut self,
        mut io: I,
        qbuf_ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        qlen: Int,
        tx_id: UInt16,
        qtype: UInt16,
        port: UInt16,
        mut out_addrs: List[SockAddr],
        eff_timeout: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> UInt32:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var conn = TcpStream.connect(io, self.nameserver)
        var tmo_ns = eff_timeout.as_ns()
        var use_tmo = io.supports_concurrency() and tmo_ns > 0
        with conn^.closing(io) as c:
            var frame = Array[UInt8, 514](fill=UInt8(0))
            frame[0] = UInt8((qlen >> 8) & 0xFF)
            frame[1] = UInt8(qlen & 0xFF)
            for i in range(qlen):
                frame[2 + i] = qbuf_ptr[unsafe_offset=i]
            _ = c[].send_all(io, Span(frame)[0 : 2 + qlen])

            var hdr2 = Array[UInt8, 2](fill=UInt8(0))
            var got_hdr = 0
            while got_hdr < 2:
                if stop_token.stop_requested():
                    raise IoError.STOPPED
                var n = (
                    c[]
                    .recv_timeout(
                        io,
                        Span(hdr2)[got_hdr:2],
                        eff_timeout,
                    ) if use_tmo else c[]
                    .recv(io, Span(hdr2)[got_hdr:2])
                )
                if n <= 0:
                    raise IoError.EOF
                got_hdr += n
            var msg_len = (Int(hdr2[0]) << 8) | Int(hdr2[1])
            if msg_len < 12:
                raise IoError.INVAL

            var rx_vec = List[UInt8](capacity=msg_len)
            rx_vec.resize(msg_len, UInt8(0))
            var got = 0
            while got < msg_len:
                if stop_token.stop_requested():
                    raise IoError.STOPPED
                var n = (
                    c[]
                    .recv_timeout(
                        io,
                        Span(rx_vec)[got:msg_len],
                        eff_timeout,
                    ) if use_tmo else c[]
                    .recv(io, Span(rx_vec)[got:msg_len])
                )
                if n <= 0:
                    raise IoError.EOF
                got += n
            var parsed = parse_dns_response(
                Span(rx_vec), tx_id, qtype, port, out_addrs
            )
            if parsed[0]:
                raise IoError.IO
            return parsed[1]

    def _query_wire[
        I: Io
    ](
        mut self,
        mut io: I,
        name: String,
        qtype: UInt16,
        port: UInt16,
        mut out_addrs: List[SockAddr],
        eff_timeout: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> UInt32:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var qbuf = Array[UInt8, 512](fill=UInt8(0))
        var qptr = qbuf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tx_id = self._next_tx_id()
        var qlen = encode_dns_query_into(tx_id, name, qtype, qptr, 512)

        var truncated = False
        var min_ttl = UInt32(0)
        var start_len = len(out_addrs)

        var sock = UdpSocket.bind(
            io, SockAddr.any_ipv6(0)
        ) if self.nameserver.is_ipv6() and not io.io_is_simulated() else UdpSocket.unbound(
            io
        )
        with sock^.closing(io) as s:
            _ = s.send_to(io, Span(qbuf)[0:qlen], self.nameserver)
            var rxbuf = Array[UInt8, 2048](fill=UInt8(0))
            var attempts = 0
            while attempts < 4:
                if stop_token.stop_requested():
                    raise IoError.STOPPED
                attempts += 1
                var recv_res = s.recv_from_timeout(
                    io, Span(rxbuf), eff_timeout
                ) if io.supports_concurrency() and eff_timeout.as_ns() > 0 else s.recv_from(
                    io, Span(rxbuf)
                )
                var rlen = recv_res[0]
                if rlen < 12:
                    continue
                if _dns_read_u16_be(Span(rxbuf)[0:rlen], 0) != tx_id:
                    continue
                var parsed = parse_dns_response(
                    Span(rxbuf)[0:rlen], tx_id, qtype, port, out_addrs
                )
                truncated = parsed[0]
                min_ttl = parsed[1]
                break

        if truncated:
            out_addrs.resize(start_len, SockAddr())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](qptr)
            min_ttl = self._query_tcp(
                io,
                qptr,
                qlen,
                tx_id,
                qtype,
                port,
                out_addrs,
                eff_timeout,
                stop_token,
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](qptr)
        _ = qbuf
        return min_ttl

    def _resolve_into_impl[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        mut out_addrs: List[SockAddr],
        family: Int32,
        eff_timeout: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Resolves `host:port` into caller-supplied `out_addrs` (`alloc_spy == 0` on cache hits).
        """
        out_addrs.clear()
        if host.byte_length() == 0:
            raise IoError.INVAL

        # Literal IP fast path (zero syscalls, zero allocations when capacity >= 1)
        try:
            var lit = SockAddr.parse_ip(host, port)
            if family != Int32(AF_UNSPEC):
                if family == Int32(AF_INET) and not lit.is_ipv4():
                    raise IoError.NOENT
                if family == Int32(AF_INET6) and not lit.is_ipv6():
                    raise IoError.NOENT
                if family != Int32(AF_INET) and family != Int32(AF_INET6):
                    raise IoError.NOT_SUPPORTED
            out_addrs.append(lit^)
            return 1
        except err:
            if err != IoError.INVAL:
                raise err

        var h_bytes = host.as_bytes()
        var n_len = _dns_trimmed_len(h_bytes)
        if n_len <= 0 or n_len > DNS_CACHE_MAX_NAME_LEN:
            raise IoError.INVAL
        var now_ns = io.io_now_ns()

        var want_v4 = family == Int32(AF_UNSPEC) or family == Int32(AF_INET)
        var want_v6 = family == Int32(AF_UNSPEC) or family == Int32(AF_INET6)
        if not want_v4 and not want_v6:
            raise IoError.NOT_SUPPORTED

        # Fast-path cache probe (zero heap allocations when `out_addrs` has capacity)
        var hit4 = -1
        var hit6 = -1
        if want_v4 and not want_v6:
            hit4 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_A, port, now_ns, out_addrs
            )
            if hit4 >= 0:
                self.cache_hits += 1
                if hit4 > 0:
                    return len(out_addrs)
                raise IoError.NOENT
        elif want_v6 and not want_v4:
            hit6 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns, out_addrs
            )
            if hit6 >= 0:
                self.cache_hits += 1
                if hit6 > 0:
                    return len(out_addrs)
                raise IoError.NOENT
        else:
            hit4 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_A, port, now_ns, out_addrs
            )
            hit6 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns, out_addrs
            )
            if hit4 >= 0 and hit6 >= 0:
                self.cache_hits += 1
                if (hit4 + hit6) > 0:
                    return len(out_addrs)
                raise IoError.NOENT

        self.cache_misses += 1
        var had_nxdomain = False
        var last_err = IoError.NOENT
        var got_any = len(out_addrs) > 0

        if want_v4 and hit4 < 0:
            var base_idx = len(out_addrs)
            try:
                var ttl4 = self._query_wire(
                    io,
                    host,
                    DNS_TYPE_A,
                    port,
                    out_addrs,
                    eff_timeout,
                    stop_token,
                )
                if len(out_addrs) > base_idx:
                    got_any = True
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_A,
                        ttl4,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
                elif self.negative_ttl_secs > 0:
                    var neg_ttl4 = UInt32(self.negative_ttl_secs)
                    if ttl4 > 0 and UInt64(ttl4) < self.negative_ttl_secs:
                        neg_ttl4 = ttl4
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_A,
                        neg_ttl4,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
            except err:
                if err == IoError.NOENT:
                    had_nxdomain = True
                elif err == IoError.NOT_SUPPORTED and io.io_is_simulated():
                    pass
                else:
                    last_err = err
                    if not want_v6 and not got_any:
                        raise err

        if want_v6 and hit6 < 0:
            var base_idx = len(out_addrs)
            try:
                var ttl6 = self._query_wire(
                    io,
                    host,
                    DNS_TYPE_AAAA,
                    port,
                    out_addrs,
                    eff_timeout,
                    stop_token,
                )
                if len(out_addrs) > base_idx:
                    got_any = True
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_AAAA,
                        ttl6,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
                elif self.negative_ttl_secs > 0:
                    var neg_ttl6 = UInt32(self.negative_ttl_secs)
                    if ttl6 > 0 and UInt64(ttl6) < self.negative_ttl_secs:
                        neg_ttl6 = ttl6
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_AAAA,
                        neg_ttl6,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
            except err:
                if err == IoError.NOENT:
                    had_nxdomain = True
                elif not got_any:
                    last_err = err

        if got_any:
            return len(out_addrs)
        if io.io_is_simulated() and host == "localhost":
            if want_v4:
                out_addrs.append(SockAddr.loopback(port))
            elif want_v6:
                out_addrs.append(SockAddr.ipv6_loopback(port))
            return len(out_addrs)
        if had_nxdomain:
            raise IoError.NOENT
        raise last_err

    def resolve_into[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        mut out_addrs: List[SockAddr],
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> Int:
        """Resolves `host:port` into caller-supplied `out_addrs` (`alloc_spy == 0` on cache hits).
        """
        return self._resolve_into_impl(
            io, host, port, out_addrs, family, self.timeout
        )

    def resolve_one[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> SockAddr:
        """Resolves the first `SockAddr` for `host:port` (`alloc_spy == 0` on cache hits).
        """
        if host.byte_length() == 0:
            raise IoError.INVAL
        try:
            var lit = SockAddr.parse_ip(host, port)
            if family == Int32(AF_INET) and not lit.is_ipv4():
                raise IoError.NOENT
            if family == Int32(AF_INET6) and not lit.is_ipv6():
                raise IoError.NOENT
            return lit^
        except err:
            if err != IoError.INVAL:
                raise err

        var h_bytes = host.as_bytes()
        var n_len = _dns_trimmed_len(h_bytes)
        if n_len > 0 and n_len <= DNS_CACHE_MAX_NAME_LEN:
            var now_ns = io.io_now_ns()
            if family == Int32(AF_UNSPEC) or family == Int32(AF_INET):
                if case .some(hit) = self._lookup_cache_one(
                    h_bytes, n_len, DNS_TYPE_A, port, now_ns
                ):
                    self.cache_hits += 1
                    return hit.copy()
            if family == Int32(AF_UNSPEC) or family == Int32(AF_INET6):
                if case .some(hit) = self._lookup_cache_one(
                    h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns
                ):
                    self.cache_hits += 1
                    return hit.copy()

        var tmp = List[SockAddr](capacity=4)
        _ = self.resolve_into(io, host, port, tmp, family)
        if len(tmp) == 0:
            raise IoError.NOENT
        return tmp[0].copy()

    def resolve[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> List[SockAddr]:
        """Resolves `host:port` to all matching `SockAddr`s via async UDP/TCP + TTL cache.
        """
        var out = List[SockAddr](capacity=4)
        _ = self.resolve_into(io, host, port, out, family)
        return out^

    def resolve_with[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> List[SockAddr]:
        """Resolves `host:port` via async UDP/TCP + TTL cache with `timeout` and `stop_token`.

        Passes the effective per-call timeout explicitly without mutating `self.timeout`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var eff_tmo = self.timeout
        if case .some(dur) = timeout:
            if eff_tmo.as_ns() == 0 or dur.as_ns() < eff_tmo.as_ns():
                eff_tmo = dur
        var tmo_guard = TimeoutStopGuard()
        if not tmo_guard.arm_optional(io.worker(), timeout, stop_token):
            tmo_guard.disarm(io.worker())
            raise IoError.STOPPED
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        var out = List[SockAddr](capacity=4)
        try:
            _ = self._resolve_into_impl(
                io, host, port, out, family, eff_tmo, stop_token
            )
            tmo_guard.disarm(io.worker())
            if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
                raise IoError.STOPPED
            if tmo_guard.was_timed_out():
                raise IoError.TIMED_OUT
            if case .some(dl) = deadline_ns:
                if io.io_now_ns() >= dl:
                    raise IoError.TIMED_OUT
            return out^
        except err:
            tmo_guard.disarm(io.worker())
            if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
                raise IoError.STOPPED
            if tmo_guard.was_timed_out():
                raise IoError.TIMED_OUT
            raise err
