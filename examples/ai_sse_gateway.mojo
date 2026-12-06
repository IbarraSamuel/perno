"""Flagship Mojo-Native AI Serving Gateway Showcase.

End-to-end single-binary Perno + `perno_gpu` inference gateway demonstrating:
  1. HTTP/1.1 POST framing over loopback TCP (`TcpListener` / `TcpStream` +
     `BytesMut` + SIMD `find_crlf_crlf` header boundary scan from `perno.simd`).
  2. Register-fused SIMD input normalization (`perno.simd` `LinearSimd.clamp`).
  3. Zero-TLS cross-fiber `DynamicBatcher[InferRequest, InferResponse]` coalescing
     concurrent client fibers up to `max_batch` / `token_budget` / `max_wait_ns`.
  4. Non-blocking fused `perno_gpu` pipeline (`gpu_scale | gpu_bias | gpu_silu |
     gpu_clamp` `.optimize()`) staged through 4096B DMA-aligned linear
     `PinnedBufPool` / `PinnedBufLease` (`IoBufferDomain.GPU_PINNED`) with
     `GpuCompletionBridge` wired into `CoreShard` Step C `TickPollHook`
     (0 blocking `.synchronize()` calls).
  5. Streaming Server-Sent Events (`text/event-stream`, `data: ...\n\n`,
     `data: [DONE]\n\n`) delivered concurrently to every client fiber.
"""

from std.collections import List
from std.memory import Pointer
from std.testing import assert_equal, assert_true

from perno import (
    CoreShard,
    Duration,
    FiberExecutor,
    FiberIo,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
)
from perno.bytes import BytesMut
from perno.proactor import DefaultProactor
from perno.simd import LinearSimd, find_crlf_crlf
from perno_gpu import (
    DynamicBatcher,
    GpuBackendKind,
    GpuCompletionBridge,
    GpuPipelineExecutor,
    MaxGpuEventPoller,
    MaxHostBuffer,
    PinnedBufPool,
    await_gpu_pipeline,
    gpu_bias,
    gpu_clamp,
    gpu_scale,
    gpu_silu,
)


comptime FEAT_DIM: Int = 8
comptime NUM_CLIENTS: Int = 4


struct InferRequest(Deinitable, Movable):
    var client_id: Int
    var prompt_scale: Float32

    def __init__(out self, client_id: Int, prompt_scale: Float32):
        self.client_id = client_id
        self.prompt_scale = prompt_scale


struct InferResponse(Deinitable, Movable):
    var client_id: Int
    var batch_size: Int
    var tokens: List[Int]

    def __init__(
        out self, client_id: Int, batch_size: Int, var tokens: List[Int]
    ):
        self.client_id = client_id
        self.batch_size = batch_size
        self.tokens = tokens^


def _parse_scale_from_http_body(raw: Span[UInt8, _]) -> Tuple[Int, Float32]:
    """Extracts `(client_id, scale)` from a minimal `POST /v1/stream` request.
    """
    var hdr_end = find_crlf_crlf(raw)
    var body_start = hdr_end + 4 if hdr_end >= 0 else 0
    # Body format: `<digit>` representing client_id 0..9
    var cid = 0
    if body_start < len(raw):
        var ch = raw[body_start]
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            cid = Int(ch - UInt8(ord("0")))
    return (cid, Float32(cid + 1) * Float32(0.5))


def _format_sse_response(resp: InferResponse) -> BytesMut:
    """Formats a streaming HTTP/1.1 Server-Sent Events response frame."""
    var out = BytesMut(capacity=256)
    out.extend(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n"
    )
    for i in range(len(resp.tokens)):
        var line = String(
            'data: {"client":',
            resp.client_id,
            ',"batch":',
            resp.batch_size,
            ',"tok":',
            resp.tokens[i],
            "}\n\n",
        )
        out.extend(line.as_bytes())
    out.extend("data: [DONE]\n\n")
    return out^


def main() raises:
    var shard = CoreShard[DefaultProactor](
        shard_id=UInt16(0), minimal_spin=True
    )
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
    var gpu_exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )
    var dma_pool = PinnedBufPool(slot_count=4, slot_bytes=4096)
    var batcher = DynamicBatcher[InferRequest, InferResponse](
        max_batch=NUM_CLIENTS,
        token_budget=NUM_CLIENTS * FEAT_DIM,
        max_wait_ns=Duration.ms(2).as_ns(),
    )

    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[MutUntrackedOrigin]()
    var gpu_ptr = Pointer(to=gpu_exec).unsafe_origin_cast[MutUntrackedOrigin]()
    var pool_ptr = Pointer(to=dma_pool).unsafe_origin_cast[MutUntrackedOrigin]()
    var batcher_ptr = Pointer(to=batcher).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var exec = FiberExecutor(shard)

    def _run_gateway(
        mut io: FiberIo[DefaultProactor],
    ) raises {
        imm bridge_ptr, imm gpu_ptr, imm pool_ptr, imm batcher_ptr
    } -> Tuple[Int, Int]:
        # Fused GPU inference kernel: (x * 1.5 + 0.25) -> SiLU -> clamp[0, 10]
        var gpu_stage = (
            gpu_scale[DType.float32](1.5)
            | gpu_bias[DType.float32](0.25)
            | gpu_silu[DType.float32]()
            | gpu_clamp[DType.float32](0.0, 10.0)
        ).optimize()

        # Register-fused SIMD input normalizer (FMA + clamp)
        var simd_norm = LinearSimd[DType.float32](0.5, 0.125).clamp(-4.0, 4.0)

        var stop_src = StopSource()
        var stop_tok = stop_src.token()
        var sse_done_clients = 0
        var max_coalesced_batch = 0

        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()

            with io.scope() as grp:
                # 1. GPU Batch Driver Fiber: drains DynamicBatcher -> SIMD -> PinnedBufPool -> GPU
                def _batch_driver(
                    mut dio: FiberIo[DefaultProactor], var tok: StopToken
                ) raises {
                    imm bridge_ptr,
                    imm gpu_ptr,
                    imm pool_ptr,
                    imm batcher_ptr,
                    imm gpu_stage,
                    imm simd_norm,
                    mut max_coalesced_batch,
                }:
                    var served = 0
                    while served < NUM_CLIENTS and not tok.stop_requested():
                        var ticket = batcher_ptr[].next_batch(dio, tok)
                        var bsz = len(ticket)
                        if bsz == 0:
                            continue
                        if bsz > max_coalesced_batch:
                            max_coalesced_batch = bsz

                        # Acquire linear 4096B DMA-aligned staging lease (IoBufferDomain.GPU_PINNED)
                        var dma_lease = pool_ptr[].acquire()
                        var dma_aligned = dma_lease.is_dma_aligned()

                        var total_elems = bsz * FEAT_DIM
                        var src_buf = MaxHostBuffer[DType.float32](total_elems)
                        var dst_buf = MaxHostBuffer[DType.float32](total_elems)
                        var dma_f32 = dma_lease.unsafe_ptr[DType.float32]()

                        # SIMD register-fused normalization into pinned DMA buffer
                        for b in range(bsz):
                            var s = ticket.requests[b].prompt_scale
                            var base = b * FEAT_DIM
                            var v = SIMD[DType.float32, 4](
                                s, s + 0.5, s + 1.0, s + 1.5
                            )
                            var norm_lo = simd_norm.apply[4](v)
                            var norm_hi = simd_norm.apply[4](v + Float32(2.0))
                            for k in range(4):
                                dma_f32[unsafe_offset=base + k] = norm_lo[k]
                                dma_f32[unsafe_offset=base + 4 + k] = norm_hi[k]
                                src_buf[base + k] = norm_lo[k]
                                src_buf[base + 4 + k] = norm_hi[k]

                        # Return linear DMA staging lease before throwing GPU await
                        dma_lease^.release()
                        assert_true(dma_aligned)

                        # Non-blocking GPU dispatch via FiberIo + GpuCompletionBridge (0 .synchronize())
                        var receipt = await_gpu_pipeline(
                            dio,
                            gpu_ptr[],
                            bridge_ptr[],
                            gpu_stage,
                            src_buf,
                            dst_buf,
                        )
                        assert_equal(receipt.elem_count, total_elems)

                        # Fan out synthesized token IDs back to every coalesced client fiber
                        for b in range(bsz):
                            var base = b * FEAT_DIM
                            var toks = List[Int](capacity=3)
                            for t in range(3):
                                toks.append(
                                    Int(dst_buf[base + t] * Float32(100.0))
                                )
                            ticket.complete(
                                b,
                                InferResponse(
                                    ticket.requests[b].client_id, bsz, toks^
                                ),
                                dio.worker(),
                            )
                            served += 1

                grp[].spawn(io, stop_tok.copy(), _batch_driver)

                # 2. HTTP Accept Loop Fiber: frames POST -> DynamicBatcher -> SSE stream
                def _http_server(
                    mut sio: FiberIo[DefaultProactor], var tok: StopToken
                ) raises {var listener, imm batcher_ptr}:
                    with sio.scope() as conn_grp:
                        for _ in range(NUM_CLIENTS):
                            var conn = listener[].accept_resilient(sio, tok)

                            def _handle_http_sse(
                                mut cio: FiberIo[DefaultProactor],
                                var stream: TcpStream[DefaultProactor.Fd],
                            ) raises {imm batcher_ptr}:
                                with stream^.closing(cio) as c:
                                    var req = BytesMut(capacity=256)
                                    var tmp = List[UInt8](
                                        length=256, fill=UInt8(0)
                                    )
                                    while True:
                                        var hdr = find_crlf_crlf(req.as_span())
                                        if hdr >= 0 and len(req) >= hdr + 5:
                                            break
                                        var n = c[].recv(cio, Span(tmp))
                                        if n <= 0:
                                            break
                                        req.extend(Span(tmp)[0:n])
                                    var parsed = _parse_scale_from_http_body(
                                        req.as_span()
                                    )
                                    var resp = batcher_ptr[].submit(
                                        cio,
                                        InferRequest(parsed[0], parsed[1]),
                                        tokens=FEAT_DIM,
                                    )
                                    var sse = _format_sse_response(resp)
                                    _ = c[].send_all(cio, sse.as_span())

                            conn_grp[].spawn(sio, conn^, _handle_http_sse)

                grp[].spawn(io, stop_tok.copy(), _http_server)

                # 3. Spawn NUM_CLIENTS concurrent HTTP/SSE clients
                for cid in range(NUM_CLIENTS):

                    def _sse_client(
                        mut cio: FiberIo[DefaultProactor],
                        var client_id: Int,
                    ) raises {imm addr, mut sse_done_clients}:
                        with TcpStream.connect(cio, addr).closing(cio) as cli:
                            var req = String(
                                t"POST /v1/stream HTTP/1.1\r\n"
                                t"Host: localhost\r\n"
                                t"Content-Length: 1\r\n\r\n{client_id}"
                            )
                            _ = cli[].send_all(cio, req)

                            var acc = BytesMut(capacity=512)
                            var rstream = cli[].recv_stream()
                            while case .some(var chunk) = rstream.next_scoped(
                                cio
                            ):
                                with chunk^ as data:
                                    acc.extend(data)

                            var text = String(
                                StringSpan(unsafe_from_utf8=acc.as_span())
                            )
                            assert_true("text/event-stream" in text)
                            assert_true("data: [DONE]" in text)
                            sse_done_clients += 1

                    grp[].spawn(io, cid, _sse_client)

        _ = stop_src.request_stop(io.worker())
        batcher_ptr[].close(io.worker())
        return (sse_done_clients, max_coalesced_batch)

    var result = exec.run_fiber(_run_gateway)
    assert_equal(result[0], NUM_CLIENTS)
    assert_true(result[1] >= 1)
    assert_equal(dma_pool.in_use(), 0)
    assert_equal(gpu_exec.stats().blocking_sync_calls, 0)
    print(
        String(
            t"[ai_sse_gateway] PASS: served={result[0]} SSE clients,"
            t" max_coalesced_batch={result[1]},"
            t" gpu_dispatches={gpu_exec.stats().total_dispatches},"
            t" blocking_syncs={gpu_exec.stats().blocking_sync_calls}"
        )
    )
    gpu_exec.shutdown()
    _ = exec^
    _ = batcher^
    _ = dma_pool^
    _ = bridge^
    _ = shard
