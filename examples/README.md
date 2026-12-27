# Perno Examples

Runnable programs showing how to use `perno`, `perno-compute`, and experimental `perno-gpu`.

## Running Examples

From the repository root:

```bash
# Core perno examples
pixi run mojo run --Werror -I . examples/<name>.mojo

# Compute examples (add -I perno_compute)
pixi run mojo run --Werror -I . -I perno_compute examples/ergonomic_pipelines.mojo

# Optional GPU + compute example (add -I perno_compute -I perno_gpu)
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo
```

## Example Catalog

| Example | Demonstrates | Extra Flags |
| :--- | :--- | :--- |
| [`tcp_echo.mojo`](tcp_echo.mojo) | Multi-shard TCP echo (`start_serving_all_shards`, `IoGroup`, `Closing*`, graceful `drain`) | — |
| [`http_server.mojo`](http_server.mojo) | Concurrent multi-shard HTTP/1.1 server (`BytesMut`, SIMD `find_crlf_crlf`, `LocalRc`, `MakeService`) | — |
| [`rpc_timeout_cancel.mojo`](rpc_timeout_cancel.mojo) | Client/server RPC with `TimeoutStopGuard`, `WithStopToken`, and `accept_resilient` | — |
| [`async_fanout_race.mojo`](async_fanout_race.mojo) | Scatter-gather fan-out, hedged racing (`io_select`), and Layer-0 P2300 `CoreShard.block_on` | — |
| [`udp_and_fs.mojo`](udp_and_fs.mojo) | Proactor UDP ping-pong and TOCTOU-free dirfd async file I/O (`ClosingTempFile`, `canonicalize`) | — |
| [`dst_protocol_test.mojo`](dst_protocol_test.mojo) | Single generic protocol tested live and across 20 fault-injected `SimProactor` seeds via `sim_run` | — |
| [`parallel_quicksort.mojo`](parallel_quicksort.mojo) | Multi-core Heartbeat quicksort (`DisjointSpan`, `join_recurse`, `parallel_reduce`, `oneshot_channel`) | — |
| [`parallel_analytics.mojo`](parallel_analytics.mojo) | Parallel `parallel_for_chunks`, single-pass reductions, and batched `CoreSpscChannel` streaming | — |
| [`ergonomic_pipelines.mojo`](ergonomic_pipelines.mojo) | `perno_compute` DAGs, `comptime_run`, Mermaid/tracing, fused SIMD, and `perno.resilience` DST | `-I perno_compute` |
| [`ai_sse_gateway.mojo`](ai_sse_gateway.mojo) | Optional `perno_gpu` + `perno_compute` streaming SSE gateway with `DynamicBatcher` | `-I perno_compute -I perno_gpu` |

## See Also

- [Perno README](../README.md) · [Getting Started](../docs/getting-started.md) · [Troubleshooting](../docs/troubleshooting.md) · [Agent Guide](../AGENTS.md)
