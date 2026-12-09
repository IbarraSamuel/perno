"""Zero-contention span capture and trace reporting powered by `CalibratedClock`.

Provides:
  - `TraceSpan`: Monotonic nanosecond timing record (`CalibratedClock.now_ns()`),
    stage name, executing Heartbeat `worker_id`, and nesting `depth`.
  - `BranchTraceBuffer`: `@align(128)` stack-resident lock-free span capture
    buffer for parallel `&` / `Zip` branches (zero mutexes, zero atomics,
    zero false sharing, zero heap allocs up to `INLINE_BRANCH_SPANS`), flushed
    into the parent collector only after the Heartbeat join barrier completes.
  - `TraceReport`: Human-readable `Writable` trace summary with `format_trace()`.
"""

from std.collections import Array, List


comptime INLINE_BRANCH_SPANS: Int = 16


@fieldwise_init
struct TraceSpan(
    Copyable, Equatable, Movable, TrivialRegisterPassable, Writable
):
    """Timing span recorded for a single pipeline stage execution."""

    var stage: StaticString
    var start_ns: UInt64
    var end_ns: UInt64
    var worker_id: UInt16
    var depth: UInt16

    def __init__(
        out self,
        stage: StaticString,
        start_ns: UInt64,
        end_ns: UInt64,
    ):
        self.stage = stage
        self.start_ns = start_ns
        self.end_ns = end_ns
        self.worker_id = UInt16(0)
        self.depth = UInt16(0)

    @inline(.always)
    def duration_ns(self) -> UInt64:
        """Returns non-negative elapsed nanoseconds (`end_ns - start_ns`)."""
        if self.end_ns >= self.start_ns:
            return self.end_ns - self.start_ns
        return UInt64(0)

    def write_to(self, mut writer: Some[Writer]):
        for _ in range(Int(self.depth)):
            writer.write("  ")
        writer.write(
            "[w",
            self.worker_id,
            "] ",
            self.stage,
            ": ",
            self.duration_ns(),
            "ns",
        )


@align(128)
struct BranchTraceBuffer(Copyable, Defaultable, Movable):
    """128B cache-line-isolated lock-free span buffer for one parallel branch.

    Strictly owned by a single branch during a parallel `&` / `Zip` fan-out so
    Heartbeat worker threads record spans directly onto their own stack slot
    with zero mutexes, zero atomics, and zero false sharing. Flushed/merged
    deterministically on the parent thread after join.
    """

    var _inline: Array[TraceSpan, INLINE_BRANCH_SPANS]
    var _inline_len: Int
    var _overflow: List[TraceSpan]

    def __init__(out self):
        self._inline = Array[TraceSpan, INLINE_BRANCH_SPANS](
            fill=TraceSpan("", UInt64(0), UInt64(0), UInt16(0), UInt16(0))
        )
        self._inline_len = 0
        self._overflow = List[TraceSpan]()

    @inline(.always)
    def push(mut self, span: TraceSpan):
        """Appends `span` lock-free to this branch's private buffer."""
        if self._inline_len < INLINE_BRANCH_SPANS:
            self._inline[self._inline_len] = span
            self._inline_len += 1
        else:
            self._overflow.append(span)

    @inline(.always)
    def __len__(self) -> Int:
        return self._inline_len + len(self._overflow)

    def flush_into(self, mut dst: List[TraceSpan]):
        """Flushes all captured branch spans in order into `dst`."""
        for i in range(self._inline_len):
            dst.append(self._inline[i])
        for i in range(len(self._overflow)):
            dst.append(self._overflow[i])

    def flush_into_buffer(self, mut dst: BranchTraceBuffer):
        """Flushes all captured spans into a parent `BranchTraceBuffer` (nested `&`).
        """
        for i in range(self._inline_len):
            dst.push(self._inline[i])
        for i in range(len(self._overflow)):
            dst.push(self._overflow[i])


struct TraceReport(Copyable, Defaultable, Movable, Writable):
    """Collected pipeline execution trace with human-readable formatting."""

    var spans: List[TraceSpan]

    def __init__(out self):
        self.spans = List[TraceSpan]()

    def __init__(out self, var spans: List[TraceSpan]):
        self.spans = spans^

    @inline(.always)
    def span_count(self) -> Int:
        return len(self.spans)

    def total_duration_ns(self) -> UInt64:
        """Returns the sum of all recorded span durations in nanoseconds."""
        var total = UInt64(0)
        for i in range(len(self.spans)):
            total += self.spans[i].duration_ns()
        return total

    def wall_duration_ns(self) -> UInt64:
        """Returns wall-clock span from earliest `start_ns` to latest `end_ns`.
        """
        var n = len(self.spans)
        if n == 0:
            return UInt64(0)
        var min_s = self.spans[0].start_ns
        var max_e = self.spans[0].end_ns
        for i in range(1, n):
            var s = self.spans[i].start_ns
            var e = self.spans[i].end_ns
            if s < min_s:
                min_s = s
            if e > max_e:
                max_e = e
        if max_e >= min_s:
            return max_e - min_s
        return UInt64(0)

    def format_trace(self) -> String:
        """Formats all recorded spans as a multi-line human-readable report."""
        return String(self)

    def write_to(self, mut writer: Some[Writer]):
        var n = len(self.spans)
        writer.write(
            "PipelineTrace(spans=",
            n,
            ", total=",
            self.total_duration_ns(),
            "ns, wall=",
            self.wall_duration_ns(),
            "ns)",
        )
        for i in range(n):
            writer.write("\n  ")
            self.spans[i].write_to(writer)
