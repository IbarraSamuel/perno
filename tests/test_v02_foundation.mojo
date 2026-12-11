"""Comprehensive v0.2.0 foundation verification suite.

Covers (under `SimProactor` DST `strict_fds=True`, live `DefaultProactor`, `AnyIo`,
`EagerIo`, `alloc_spy == 0`, ASan, and TSan):
  1. `RateLimitDecision`, `GcraRateLimiter.{check, remaining, reset_after_ns}`,
     `TokenBucket.check`, `Send`/`Sync` markers, and `io.io_now_ns()` wiring.
  2. 3-platform `O_EXCL` / `AT_REMOVEDIR`, `OpenOptions.create_new(0o600)`,
     `SimProactor` `O_EXCL -> IoError.EXIST`, dirfd-relative `remove_file_at` /
     `remove_dir_at`, `File.create_unique_at`, and linear `ClosingTempFile`.
  3. Zero-alloc `SockAddr` extractors (`ipv4_bits`, `ipv4_octets`, `ipv6_octets`,
     `unmap_ipv4`, `is_loopback`) and `CidrRange` (`Send, Sync, TrivialRegisterPassable`).
  4. `perno.spi.{constant_time_eq, secure_zero}` compiler-barriered helpers.
  5. `HdrLatencyHistogram.{sum_ns, count_le_ns}`, `Send`/`Sync` telemetry snapshots,
     and `Io.io_shard_id()` across `EagerIo`, `ProactorIo`, `FiberIo`, `AnyIo`,
     and multi-shard `Runtime`.
"""

from std.benchmark import keep
from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, external_call
from std.os import getenv, mkdir as std_mkdir, rmdir as std_rmdir
from std.sys import CompilationTarget, size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno import (
    Duration,
    FiberIo,
    File,
    IoError,
    OpenOptions,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopToken,
    sim_run,
)
from perno.bytes import Bytes
from perno.introspect import (
    HdrLatencyHistogram,
    ProactorStatsSnapshot,
    ShardMetricsSnapshot,
)
from perno.resilience import (
    CircuitBreaker,
    CircuitBreakerConfig,
    GcraRateLimiter,
    RateLimitDecision,
    TokenBucket,
    circuit_breaker_call,
)
from perno.spi import (
    AT_REMOVEDIR,
    AnyIo,
    CidrRange,
    ClosingTempFile,
    CoreShard,
    DefaultProactor,
    EagerIo,
    FiberExecutor,
    O_EXCL,
    ProactorIo,
    Send,
    SimProactor,
    Sync,
    constant_time_eq,
    create_dir,
    random_u64,
    read_dir,
    remove_dir_at,
    remove_file_at,
    secure_zero,
)


def _assert_send[T: Send]():
    pass


def _assert_sync[T: Sync]():
    pass


def _open_alloc_spy() raises -> Tuple[OwnedDLHandle, Bool, Bool]:
    var dl = OwnedDLHandle()
    var has_global = dl.check_symbol("perno_alloc_spy_count")
    var has_thread = dl.check_symbol("perno_alloc_spy_thread_count")
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(
            has_global or has_thread,
            "PERNO_REQUIRE_ALLOC_SPY=1 set but alloc_spy library not loaded",
        )
    return (dl^, has_thread, has_global or has_thread)


def _reset_alloc_spy(
    dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool
) raises:
    if not spy_active:
        return
    if thread_spy:
        dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
    else:
        dl.get_function[NoneType]("perno_alloc_spy_reset")()


def _assert_alloc_spy_zero(
    dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool, label: StringSpan
) raises:
    if not spy_active:
        return
    var allocs = dl.get_function[UInt64](
        "perno_alloc_spy_thread_count"
    )() if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")()
    if allocs != UInt64(0) and dl.check_symbol("perno_alloc_spy_dump_recent"):
        dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
    assert_equal(
        allocs,
        UInt64(0),
        String(t"{label} allocated {allocs} times!"),
    )


def _mk_symlink(target: String, link_path: String) raises:
    var t_s = target.copy()
    var l_s = link_path.copy()
    var rc = external_call["symlink", c_int](
        t_s.as_c_string_span(), l_s.as_c_string_span()
    )
    _ = t_s
    _ = l_s
    assert_equal(Int(rc), 0, "symlink() failed")


def test_rate_limit_decision_gcra_token_bucket_and_dst() raises:
    _assert_send[RateLimitDecision]()
    _assert_sync[RateLimitDecision]()
    _assert_send[GcraRateLimiter]()
    _assert_sync[GcraRateLimiter]()
    _assert_send[TokenBucket]()
    _assert_sync[TokenBucket]()

    # 1. Exact GCRA decision semantics.
    var gcra = GcraRateLimiter.from_interval(Duration.ms(100), burst=3)
    var t0 = UInt64(1_000_000_000)
    assert_equal(gcra.remaining(t0), 3)
    assert_equal(gcra.reset_after_ns(t0), UInt64(0))

    var d1 = gcra.check(t0)
    assert_true(d1.allowed)
    assert_equal(d1.limit, 3)
    assert_equal(d1.remaining, 2)
    assert_equal(d1.retry_after_ns, UInt64(0))
    assert_equal(d1.reset_after_ns, UInt64(100_000_000))

    var d2 = gcra.check(t0, 2)
    assert_true(d2.allowed)
    assert_equal(d2.remaining, 0)
    assert_equal(d2.retry_after_ns, UInt64(0))
    assert_equal(d2.reset_after_ns, UInt64(300_000_000))

    var d3 = gcra.check(t0)
    assert_false(d3.allowed)
    assert_equal(d3.remaining, 0)
    assert_equal(d3.retry_after_ns, UInt64(100_000_000))
    assert_equal(d3.reset_after_ns, UInt64(300_000_000))

    # Half-interval advance: still 0 remaining, retry_after halved.
    var d4 = gcra.check(t0 + UInt64(50_000_000))
    assert_false(d4.allowed)
    assert_equal(d4.remaining, 0)
    assert_equal(d4.retry_after_ns, UInt64(50_000_000))
    assert_equal(d4.reset_after_ns, UInt64(250_000_000))

    # Full interval advance: 1 slot recovered and admitted.
    var d5 = gcra.check(t0 + UInt64(100_000_000))
    assert_true(d5.allowed)
    assert_equal(d5.remaining, 0)
    assert_equal(d5.retry_after_ns, UInt64(0))

    # Impossible request (count > burst) never mutates TAT.
    var d_big = gcra.check(t0 + UInt64(10_000_000_000), 4)
    assert_false(d_big.allowed)
    assert_equal(d_big.remaining, 3)
    assert_equal(d_big.retry_after_ns, UInt64.max)

    # 2. TokenBucket decision semantics (including zero/negative rate clamping).
    var tb = TokenBucket(refill_rate_per_sec=10.0, capacity=2.0, start_ns=t0)
    var td1 = tb.check(t0, 1.0)
    assert_true(td1.allowed)
    assert_equal(td1.limit, 2)
    assert_equal(td1.remaining, 1)
    assert_equal(td1.retry_after_ns, UInt64(0))
    assert_equal(td1.reset_after_ns, UInt64(100_000_000))

    var td2 = tb.check(t0, 1.0)
    assert_true(td2.allowed)
    assert_equal(td2.remaining, 0)
    assert_equal(td2.reset_after_ns, UInt64(200_000_000))

    var td3 = tb.check(t0, 1.0)
    assert_false(td3.allowed)
    assert_equal(td3.remaining, 0)
    assert_equal(td3.retry_after_ns, UInt64(100_000_000))

    var td4 = tb.check(t0 + UInt64(100_000_000), 1.0)
    assert_true(td4.allowed)
    assert_equal(td4.remaining, 0)

    var tb_zero = TokenBucket(refill_rate_per_sec=-5.0, capacity=1.0)
    var tz1 = tb_zero.check(t0, 1.0)
    assert_true(tz1.allowed)
    var tz2 = tb_zero.check(t0 + UInt64(1_000_000_000), 1.0)
    assert_false(tz2.allowed)
    assert_true(tz2.retry_after_ns > UInt64(0))

    # Huge / Inf capacity and NaN cost/rate never overflow Float64->Int casts.
    var tb_huge = TokenBucket(
        refill_rate_per_sec=10.0, capacity=1e30, start_ns=t0
    )
    var th1 = tb_huge.check(t0, 1.0)
    assert_true(th1.allowed)
    assert_equal(th1.limit, Int.max)
    assert_equal(th1.remaining, Int.max)
    var nan_f = Float64(0.0) / Float64(0.0)
    var th_nan = tb_huge.check(t0, nan_f)
    assert_true(th_nan.allowed)
    tb_huge.refill_rate_per_sec = nan_f
    var th_nan_rate = tb_huge.check(t0 + UInt64(1_000_000), 1.0)
    assert_true(th_nan_rate.allowed)
    assert_equal(th_nan_rate.remaining, Int.max)

    # 3. alloc_spy == 0 hot loop for both rate limiters.
    var dl, thread_spy, spy_active = _open_alloc_spy()
    var g_hot = GcraRateLimiter.from_interval(Duration.us(10), burst=64)
    var tb_hot = TokenBucket(100_000.0, 64.0, start_ns=UInt64(1))
    var acc = 0
    _reset_alloc_spy(dl, thread_spy, spy_active)
    for i in range(1000):
        var ts = UInt64(1 + i * 5000)
        var gd = g_hot.check(ts)
        var tbd = tb_hot.check(ts)
        acc += (1 if gd.allowed else 0) + (1 if tbd.allowed else 0)
    _assert_alloc_spy_zero(dl, thread_spy, spy_active, "rate_limiter.check")
    keep(acc)
    assert_true(acc > 0)

    # 4. DST virtual-clock `acquire` / `circuit_breaker_call` over `AnyIo` (`io.io_now_ns()`).
    def _dst_resilience(mut io: FiberIo[SimProactor]) raises -> Int:
        var any = AnyIo.from_io(io)
        var g = GcraRateLimiter.from_interval(Duration.ms(20), burst=1)
        g.acquire(any)
        g.acquire(any)
        var b = TokenBucket(50.0, 1.0)
        b.acquire(any)
        b.acquire(any)
        var cb = CircuitBreaker(CircuitBreakerConfig(failure_threshold=2))

        def _ok(mut inner: AnyIo) raises IoError -> Int:
            _ = inner.io_now_ns()
            return 42

        return circuit_breaker_call(any, cb, _ok)

    var sres = sim_run(_dst_resilience, seed=UInt64(2026), strict_fds=True)
    assert_equal(sres.value, 42)
    assert_true(sres.virtual_now_ns >= Duration.ms(40).as_ns())
    assert_equal(sres.open_fds, 0)
    assert_true(sres.zero_leaks)


def test_o_excl_unlinkat_and_closing_temp_file_dst() raises:
    # Deterministic naming check: same seed -> identical unique filename.
    def _gen_name(mut io: FiberIo[SimProactor]) raises -> String:
        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as d:
            var f, rel = File.create_unique_at(io, d.fd(), "part_")
            f^.close(io)
            remove_file_at(io, d.fd(), rel)
            return rel^

    var r1 = sim_run(_gen_name, seed=UInt64(0xCAFEBABE), strict_fds=True)
    var r2 = sim_run(_gen_name, seed=UInt64(0xCAFEBABE), strict_fds=True)
    assert_equal(r1.value, r2.value)
    assert_equal(r1.value.byte_length(), 5 + 32)
    assert_true(r1.zero_leaks and r2.zero_leaks)

    # Deterministic O_EXCL collision retry & exhaustion under SimProactor:
    # pre-create the exact first candidate for seed 0xCAFEBABE so attempt 1 hits
    # IoError.EXIST, verifying max_attempts=1 exhaustion and max_attempts=4 retry.
    var first_candidate = r1.value.copy()

    def _collision_exhaust(
        mut io: FiberIo[SimProactor],
    ) raises {var first_candidate} -> Int:
        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as d:
            var dfd = d.fd()
            var pre_fd = io._proactor[].virtual_file_open_at(
                dfd,
                first_candidate,
                OpenOptions.create_new(0o600).to_posix_flags(),
                c_int(0o600),
            )
            var exhausted = False
            try:
                var f, _ = File.create_unique_at(
                    io, dfd, "part_", max_attempts=1
                )
                f^.close(io)
            except err:
                assert_equal(err, IoError.EXIST)
                exhausted = True
            assert_true(exhausted)
            File.from_fd(pre_fd).close(io)
            remove_file_at(io, dfd, first_candidate)
        return 1

    var ex_res = sim_run(
        _collision_exhaust, seed=UInt64(0xCAFEBABE), strict_fds=True
    )
    assert_equal(ex_res.value, 1)
    assert_true(ex_res.zero_leaks)

    var first_candidate2 = r1.value.copy()

    def _collision_retry(
        mut io: FiberIo[SimProactor],
    ) raises {var first_candidate2} -> Int:
        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as d:
            var dfd = d.fd()
            var pre_fd = io._proactor[].virtual_file_open_at(
                dfd,
                first_candidate2,
                OpenOptions.create_new(0o600).to_posix_flags(),
                c_int(0o600),
            )
            var f, rel2 = File.create_unique_at(
                io, dfd, "part_", max_attempts=4
            )
            assert_true(rel2 != first_candidate2)
            assert_equal(rel2.byte_length(), 5 + 32)
            f^.close(io)
            File.from_fd(pre_fd).close(io)
            remove_file_at(io, dfd, rel2)
            remove_file_at(io, dfd, first_candidate2)
        assert_equal(len(read_dir(io, "/spool")), 0)
        return 1

    var rt_res = sim_run(
        _collision_retry, seed=UInt64(0xCAFEBABE), strict_fds=True
    )
    assert_equal(rt_res.value, 1)
    assert_true(rt_res.zero_leaks)

    # Real SimProactor injected EIO write fault unwinding ClosingTempFile:
    # verifies FD is closed and temp file is unlinked with 0 residual files.
    def _fault_injected_cleanup(mut io: FiberIo[SimProactor]) raises -> Int:
        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as d:
            var dfd = d.fd()
            var tmp_name = String("")
            var caught_eio = False
            try:
                with ClosingTempFile.create_at(io, dfd, "fault_") as tmp:
                    tmp_name = tmp.rel_name()
                    io._proactor[].faults.eio_pct = UInt8(100)
                    _ = tmp.write_all_at(io, 0, "boom")
            except err:
                assert_equal(err, IoError.IO)
                caught_eio = True
            io._proactor[].faults.eio_pct = UInt8(0)
            assert_true(caught_eio)
            assert_true(tmp_name.byte_length() > 0)
            # Empty rel_path must raise NOENT (never unlink dirfd itself).
            var empty_file_noent = False
            try:
                remove_file_at(io, dfd, "")
            except err:
                assert_equal(err, IoError.NOENT)
                empty_file_noent = True
            assert_true(empty_file_noent)
            var empty_dir_noent = False
            try:
                remove_dir_at(io, dfd, "")
            except err:
                assert_equal(err, IoError.NOENT)
                empty_dir_noent = True
            assert_true(empty_dir_noent)
        assert_equal(len(read_dir(io, "/spool")), 0)
        return 1

    var fault_res = sim_run(
        _fault_injected_cleanup, seed=UInt64(0xBEEF), strict_fds=True
    )
    assert_equal(fault_res.value, 1)
    assert_equal(fault_res.open_fds, 0)
    assert_true(fault_res.zero_leaks)

    # Full O_EXCL, symlink O_NOFOLLOW, collision exhaustion, ClosingTempFile, and AnyIo DST test.
    def _dst_fs(mut io: FiberIo[SimProactor]) raises -> Int:
        create_dir(io, "/spool", 0o700)
        create_dir(io, "/spool/sub", 0o700)
        io._proactor[].create_virtual_symlink("/spool/link", "/spool/target")

        with File.open_dir(io, "/spool").closing(io) as d:
            var dfd = d.fd()
            # 1. OpenOptions.create_new creates once, second fails IoError.EXIST.
            var opts = OpenOptions.create_new(0o600)
            assert_true((opts.to_posix_flags() & O_EXCL) != 0)
            with File.open_at(io, dfd, "fixed.tmp", opts).closing(io) as f:
                _ = f.write_all_at(io, 0, "hello")

            var got_exist = False
            try:
                var dup = File.open_at(io, dfd, "fixed.tmp", opts)
                dup^.close(io)
            except err:
                assert_equal(err, IoError.EXIST)
                got_exist = True
            assert_true(got_exist)

            # 2. O_CREAT|O_EXCL on existing symlink raises IoError.EXIST (POSIX),
            #    while O_NOFOLLOW read raises IoError.LOOP.
            var link_exist = False
            try:
                var lf = File.open_at(io, dfd, "link", opts)
                lf^.close(io)
            except err:
                assert_equal(err, IoError.EXIST)
                link_exist = True
            assert_true(link_exist)

            var link_loop = False
            try:
                var lf2 = File.open_at(
                    io, dfd, "link", OpenOptions.read_only().with_no_follow()
                )
                lf2^.close(io)
            except err:
                assert_equal(err, IoError.LOOP)
                link_loop = True
            assert_true(link_loop)

            # 3. Prefix path-traversal & max_attempts validation.
            var bad_prefix = False
            try:
                var bf, _ = File.create_unique_at(io, dfd, "../escape_")
                bf^.close(io)
            except err:
                assert_equal(err, IoError.INVAL)
                bad_prefix = True
            assert_true(bad_prefix)

            var bad_attempts = False
            try:
                var bf2, _ = File.create_unique_at(
                    io, dfd, "ok_", max_attempts=0
                )
                bf2^.close(io)
            except err:
                assert_equal(err, IoError.INVAL)
                bad_attempts = True
            assert_true(bad_attempts)

            # 4. ClosingTempFile normal exit closes FD + unlinks file.
            var scoped_name: String
            with ClosingTempFile.create_at(io, dfd, "auto_") as tmp:
                scoped_name = tmp.rel_name()
                _ = tmp.write_all_at(io, 0, "ephemeral")
            var scoped_gone = False
            try:
                var check_f = File.open_at(io, dfd, scoped_name)
                check_f^.close(io)
            except err:
                assert_equal(err, IoError.NOENT)
                scoped_gone = True
            assert_true(scoped_gone)

            # 5. ClosingTempFile exception exit (simulated disconnect/StopToken) cleans up!
            var abort_name = String("")
            var caught_abort: Bool
            try:
                with ClosingTempFile.create_at(io, dfd, "abort_") as tmp:
                    abort_name = tmp.rel_name()
                    _ = tmp.write_all_at(io, 0, "partial")
                    raise IoError.STOPPED
            except err:
                assert_equal(err, IoError.STOPPED)
                caught_abort = True
            assert_true(caught_abort)
            assert_true(abort_name.byte_length() > 0)
            var abort_gone = False
            try:
                var check_f2 = File.open_at(io, dfd, abort_name)
                check_f2^.close(io)
            except err:
                assert_equal(err, IoError.NOENT)
                abort_gone = True
            assert_true(abort_gone)

            # 6. ClosingTempFile with mark_persisted() keeps file; remove_file_at deletes it.
            var kept_name: String
            with ClosingTempFile.create_at(io, dfd, "keep_") as tmp:
                kept_name = tmp.rel_name()
                _ = tmp.write_all_at(io, 0, "persisted")
                tmp.mark_persisted()
            with File.open_at(io, dfd, kept_name).closing(io) as kf:
                var buf = List[UInt8](length=9, fill=UInt8(0))
                var n = kf.read_at(io, 0, Span(buf))
                assert_equal(n, 9)
                assert_equal(String(from_utf8_lossy=Span(buf)), "persisted")
            remove_file_at(io, dfd, kept_name)

            # 7. ClosingTempFile take_parts() + direct persist()/into_parts()/cleanup().
            var taken_f: File
            var taken_name: String
            with ClosingTempFile.create_at(io, dfd, "take_") as tmp:
                _ = tmp.write_all_at(io, 0, "part1")
                taken_f, taken_name = tmp.take_parts()
            _ = taken_f.write_all_at(io, 5, "part2")
            taken_f^.close(io)
            remove_file_at(io, dfd, taken_name)

            var direct_tmp = ClosingTempFile.create_at(io, dfd, "direct_")
            var direct_name = direct_tmp^.persist()
            remove_file_at(io, dfd, direct_name)

            var parts_tmp = ClosingTempFile.create_at(io, dfd, "parts_")
            var parts_f, parts_name = parts_tmp^.into_parts()
            _ = parts_f.write_all_at(io, 0, "xyz")
            parts_f^.close(io)
            remove_file_at(io, dfd, parts_name)

            var clean_tmp = ClosingTempFile.create_at(io, dfd, "clean_")
            var clean_name = clean_tmp.rel_name()
            clean_tmp^.cleanup()
            var clean_gone = False
            try:
                var cf = File.open_at(io, dfd, clean_name)
                cf^.close(io)
            except err:
                assert_equal(err, IoError.NOENT)
                clean_gone = True
            assert_true(clean_gone)

            # 8. AnyIo dirfd create_unique_at + remove_file_at + remove_dir_at.
            var any = AnyIo.from_io(io)
            var af, aname = File.create_unique_at(any, dfd, "any_")
            af^.close(any)
            remove_file_at(any, dfd, aname)
            remove_dir_at(any, dfd, "sub")
            remove_file_at(io, dfd, "fixed.tmp")
            remove_file_at(io, dfd, "link")

        var rem_entries = read_dir(io, "/spool")
        assert_equal(len(rem_entries), 0)
        return 1

    var fres = sim_run(_dst_fs, seed=UInt64(0x12345678), strict_fds=True)
    assert_equal(fres.value, 1)
    assert_equal(fres.open_fds, 0)
    assert_true(fres.zero_leaks)


def test_o_excl_unlinkat_and_closing_temp_file_live() raises:
    var tag = random_u64()
    var base = String(t"/tmp/perno_v02_live_spool_{tag}")
    std_mkdir(base, 0o700)
    var sub = base + "/sub"
    std_mkdir(sub, 0o700)
    var link_path = base + "/sym"
    _mk_symlink(base + "/nonexistent", link_path)

    try:
        with Runtime[DefaultProactor](RuntimeConfig(num_p_shards=1)) as rt:
            var base_copy = base.copy()

            def _live_fs(
                mut io: FiberIo[DefaultProactor],
            ) raises {var base_copy} -> Int:
                with File.open_dir(io, base_copy).closing(io) as d:
                    var dfd = d.fd()
                    var opts = OpenOptions.create_new(0o600)
                    with File.open_at(io, dfd, "one.tmp", opts).closing(
                        io
                    ) as f:
                        _ = f.write_all_at(io, 0, "live")
                        var meta = f.metadata(io)
                        assert_equal(Int(meta.mode & UInt32(0o077)), 0)
                        assert_equal(meta.size, Int64(4))

                    var dup_err = False
                    try:
                        var f2 = File.open_at(io, dfd, "one.tmp", opts)
                        f2^.close(io)
                    except err:
                        assert_equal(err, IoError.EXIST)
                        dup_err = True
                    assert_true(dup_err)

                    var sym_err = False
                    try:
                        var sf = File.open_at(io, dfd, "sym", opts)
                        sf^.close(io)
                    except err:
                        assert_equal(err, IoError.EXIST)
                        sym_err = True
                    assert_true(sym_err)

                    var tmp_name = String("")
                    var caught: Bool
                    try:
                        with ClosingTempFile.create_at(io, dfd, "mp_") as tmp:
                            tmp_name = tmp.rel_name()
                            _ = tmp.write_all_at(io, 0, "spool_bytes")
                            raise IoError.STOPPED
                    except err:
                        assert_equal(err, IoError.STOPPED)
                        caught = True
                    assert_true(caught)

                    var gone = False
                    try:
                        var chk = File.open_at(io, dfd, tmp_name)
                        chk^.close(io)
                    except err:
                        assert_equal(err, IoError.NOENT)
                        gone = True
                    assert_true(gone)

                    remove_file_at(io, dfd, "one.tmp")
                    remove_file_at(io, dfd, "sym")
                    remove_dir_at(io, dfd, "sub")
                var remaining = read_dir(io, base_copy)
                assert_equal(len(remaining), 0)
                return 7

            assert_equal(rt[].run_fiber(_live_fs), 7)

        # Also exercise EagerIo dirfd unlinkat directly.
        var eager = EagerIo()
        with File.open_dir(eager, base).closing(eager) as d:
            var ef, ename = File.create_unique_at(eager, d.fd(), "eager_")
            ef^.close(eager)
            remove_file_at(eager, d.fd(), ename)
    finally:
        try:
            std_rmdir(base)
        except:
            pass


def test_sockaddr_extractors_and_cidr_range_alloc_spy() raises:
    _assert_send[CidrRange]()
    _assert_sync[CidrRange]()

    var v4 = SockAddr.parse("10.20.30.40:8080")
    assert_equal(v4.ipv4_bits().value(), UInt32(0x0A141E28))
    var oct4 = v4.ipv4_octets().value().copy()
    assert_equal(Int(oct4[0]), 10)
    assert_equal(Int(oct4[1]), 20)
    assert_equal(Int(oct4[2]), 30)
    assert_equal(Int(oct4[3]), 40)
    assert_false(Bool(v4.ipv6_octets()))
    assert_false(v4.is_loopback())
    assert_true(SockAddr.loopback(80).is_loopback())
    assert_true(SockAddr.parse("127.0.0.99:443").is_loopback())
    assert_true(SockAddr.ipv6_loopback(443).is_loopback())

    # IPv4-mapped IPv6 unmapping (`::ffff:10.20.30.40`).
    var mapped = SockAddr.parse("[::ffff:10.20.30.40]:8080")
    assert_true(mapped.is_ipv6())
    assert_false(Bool(mapped.ipv4_bits()))
    assert_true(Bool(mapped.ipv6_octets()))
    var unmapped = mapped.unmap_ipv4()
    assert_true(unmapped.is_ipv4())
    assert_equal(unmapped, v4)
    assert_true(SockAddr.parse("[::ffff:127.0.0.1]:80").is_loopback())

    # IPv4 CIDRs & canonical equality.
    var c_v4 = CidrRange.parse("10.1.2.3/8")
    var c_v4_canon = CidrRange.parse("10.0.0.0/8")
    assert_equal(c_v4, c_v4_canon)
    assert_true(c_v4.is_ipv4())
    assert_equal(Int(c_v4.prefix_len()), 8)
    assert_equal(String(c_v4), "10.0.0.0/8")
    assert_true(c_v4.contains(v4))
    assert_true(c_v4.contains(mapped))  # unmap_v4_mapped=True default!
    assert_false(c_v4.contains(mapped, unmap_v4_mapped=False))
    assert_false(c_v4.contains(SockAddr.parse("11.0.0.1:80")))

    var c_all4 = CidrRange.parse("0.0.0.0/0")
    assert_equal(c_all4, CidrRange.parse("10.0.0.1/0"))
    assert_true(c_all4.contains(SockAddr.parse("203.0.113.5:80")))
    assert_true(c_all4.contains_ipv4(UInt32(0xCB007105)))
    assert_false(c_all4.contains(SockAddr.unix("/tmp/test.sock")))
    assert_false(SockAddr.unix("/tmp/test.sock").is_loopback())
    var c_host4 = CidrRange.parse("192.168.1.42/32")
    assert_true(c_host4.contains(SockAddr.parse("192.168.1.42:9999")))
    assert_false(c_host4.contains(SockAddr.parse("192.168.1.43:9999")))

    # IPv6 CIDRs (prefix <=64, >64, 0, 128, and explicit ::ffff: v6 CIDR).
    var c_all6 = CidrRange.parse("::/0")
    assert_true(c_all6.is_ipv6())
    assert_equal(String(c_all6), "::/0")
    assert_true(c_all6.contains(SockAddr.ipv6_loopback(443)))
    var c_loop6 = CidrRange.parse("::1/128")
    assert_true(
        c_loop6.contains_ipv6(SockAddr.ipv6_loopback(443).ipv6_octets().value())
    )
    var c_v6 = CidrRange.parse("2001:db8:abcd::/32")
    assert_true(c_v6.is_ipv6())
    assert_equal(String(c_v6), "2001:db8::/32")
    assert_true(c_v6.contains(SockAddr.parse("[2001:db8:ffff::1]:443")))
    assert_false(c_v6.contains(SockAddr.parse("[2001:db9::1]:443")))

    var c_v6_96 = CidrRange.parse("2001:db8::1:0:0/96")
    assert_true(c_v6_96.contains(SockAddr.parse("[2001:db8::1:abcd:1234]:80")))
    assert_false(c_v6_96.contains(SockAddr.parse("[2001:db8::2:0:1]:80")))

    var c_v6_mapped = CidrRange.parse("::ffff:10.0.0.0/104")
    assert_true(c_v6_mapped.contains(mapped))

    # Strict rejection of malformed CIDRs.
    var bad_cidrs = List[String]()
    bad_cidrs.append("")
    bad_cidrs.append("10.0.0.1")
    bad_cidrs.append("10.0.0.1/")
    bad_cidrs.append("/8")
    bad_cidrs.append("10.0.0.1/33")
    bad_cidrs.append("10.0.0.1/08")
    bad_cidrs.append("010.0.0.1/8")
    bad_cidrs.append("10.0.0.1/8 ")
    bad_cidrs.append("10.0.0.1/8/8")
    bad_cidrs.append("2001:db8::/129")
    bad_cidrs.append("[::1]/128")
    bad_cidrs.append("fe80::1%1/64")
    bad_cidrs.append("not-an-ip/24")
    for i in range(len(bad_cidrs)):
        var rejected = False
        try:
            _ = CidrRange.parse(bad_cidrs[i])
        except err:
            assert_equal(err, IoError.INVAL)
            rejected = True
        assert_true(rejected, String(t"expected INVAL for {bad_cidrs[i]}"))

    # alloc_spy == 0 hot loop for CidrRange.parse + contains + SockAddr extractors.
    var dl, thread_spy, spy_active = _open_alloc_spy()
    var hits = 0
    _reset_alloc_spy(dl, thread_spy, spy_active)
    for _ in range(1000):
        var r4 = CidrRange.parse("10.0.0.0/8")
        var r6 = CidrRange.parse("2001:db8::/32")
        if r4.contains(mapped) and not r6.contains(mapped):
            hits += 1
        _ = v4.ipv4_octets()
        _ = mapped.ipv6_octets()
    _assert_alloc_spy_zero(
        dl, thread_spy, spy_active, "CidrRange.parse+contains"
    )
    keep(hits)
    assert_equal(hits, 1000)


def test_constant_time_eq_and_secure_zero_alloc_spy() raises:
    var a = Array[UInt8, 32](fill=UInt8(0x5A))
    var b = Array[UInt8, 32](fill=UInt8(0x5A))
    var short_buf = Array[UInt8, 16](fill=UInt8(0x5A))
    assert_true(constant_time_eq(Span(a), Span(b)))
    assert_false(constant_time_eq(Span(a), Span(short_buf)))

    # Single-bit flips at start, middle, end.
    b[0] ^= UInt8(1)
    assert_false(constant_time_eq(Span(a), Span(b)))
    b[0] ^= UInt8(1)
    b[15] ^= UInt8(0x80)
    assert_false(constant_time_eq(Span(a), Span(b)))
    b[15] ^= UInt8(0x80)
    b[31] ^= UInt8(1)
    assert_false(constant_time_eq(Span(a), Span(b)))
    b[31] ^= UInt8(1)
    assert_true(constant_time_eq(Span(a), Span(b)))

    # Empty slices are equal; mixed mut/immut Spans work seamlessly.
    var empty = List[UInt8]()
    assert_true(constant_time_eq(Span(empty), Span(empty)))
    secure_zero(Span(empty))
    var imm_bytes = Bytes.copy_from(Span(a))
    assert_true(constant_time_eq(Span(a), imm_bytes.as_span()))
    assert_true(constant_time_eq(imm_bytes.as_span(), Span(b)))

    # alloc_spy == 0 hot loop for constant_time_eq and secure_zero.
    var dl, thread_spy, spy_active = _open_alloc_spy()
    var eq_count = 0
    var key_buf = Array[UInt8, 32](fill=UInt8(0xAB))
    _reset_alloc_spy(dl, thread_spy, spy_active)
    for _ in range(1000):
        if constant_time_eq(Span(a), Span(b)):
            eq_count += 1
        key_buf[0] = UInt8(0xFF)
        key_buf[31] = UInt8(0xEE)
        secure_zero(Span(key_buf))
    _assert_alloc_spy_zero(
        dl, thread_spy, spy_active, "constant_time_eq+secure_zero"
    )
    keep(eq_count)
    assert_equal(eq_count, 1000)
    for i in range(32):
        assert_equal(Int(key_buf[i]), 0)


def test_hdr_histogram_and_io_shard_id_alloc_spy() raises:
    _assert_send[HdrLatencyHistogram]()
    _assert_sync[HdrLatencyHistogram]()
    _assert_send[ProactorStatsSnapshot]()
    _assert_sync[ProactorStatsSnapshot]()
    _assert_send[ShardMetricsSnapshot]()
    _assert_sync[ShardMetricsSnapshot]()

    var h = HdrLatencyHistogram()
    assert_equal(h.sum_ns(), UInt64(0))
    assert_equal(h.count_le_ns(UInt64(1000)), UInt64(0))

    h.record_ns(UInt64(5))
    h.record_ns(UInt64(10))
    h.record_ns(UInt64(500))
    h.record_ns(UInt64(1_000))
    h.record_ns(UInt64(50_000))
    h.record_ns(UInt64(10_000_000))

    assert_equal(h.count(), UInt64(6))
    assert_equal(h.sum_ns(), UInt64(10_051_515))
    assert_equal(h.count_le_ns(UInt64(4)), UInt64(0))
    assert_equal(h.count_le_ns(UInt64(5)), UInt64(1))
    assert_equal(h.count_le_ns(UInt64(10)), UInt64(2))
    assert_true(h.count_le_ns(UInt64(1_000)) >= UInt64(4))
    assert_true(h.count_le_ns(UInt64(50_000)) >= h.count_le_ns(UInt64(1_000)))
    assert_equal(h.count_le_ns(UInt64(10_000_000)), UInt64(6))
    assert_equal(h.count_le_ns(UInt64.max), UInt64(6))

    # alloc_spy == 0 for sum_ns + count_le_ns.
    var dl, thread_spy, spy_active = _open_alloc_spy()
    var sum_acc = UInt64(0)
    _reset_alloc_spy(dl, thread_spy, spy_active)
    for _ in range(500):
        sum_acc += h.sum_ns()
        sum_acc += h.count_le_ns(UInt64(1_000_000))
        sum_acc += h.count_le_ns(UInt64(50_000))
    _assert_alloc_spy_zero(
        dl, thread_spy, spy_active, "HdrLatencyHistogram.sum_ns+count_le_ns"
    )
    keep(sum_acc)
    assert_true(sum_acc > UInt64(0))

    # Io.io_shard_id() across EagerIo, ProactorIo, FiberIo, AnyIo, and multi-shard Runtime.
    var eager = EagerIo()
    assert_equal(eager.io_shard_id(), 0)
    var any_eager = AnyIo.from_io(eager)
    assert_equal(any_eager.io_shard_id(), 0)

    var shard3 = CoreShard[SimProactor](shard_id=UInt16(3))
    var pio = ProactorIo(shard3)
    assert_equal(pio.io_shard_id(), 3)
    var any_pio = AnyIo.from_io(pio)
    assert_equal(any_pio.io_shard_id(), 3)
    assert_equal(size_of[AnyIo](), 16)

    var shard2 = CoreShard[SimProactor](shard_id=UInt16(2))
    var exec2 = FiberExecutor(shard2)

    def _check_fiber_sid(mut io: FiberIo[SimProactor]) raises -> Int:
        var any = AnyIo.from_io(io)
        assert_equal(io.io_shard_id(), 2)
        assert_equal(any.io_shard_id(), 2)
        return any.io_shard_id()

    assert_equal(exec2.run_fiber(_check_fiber_sid), 2)
    deinit(exec2^)

    with Runtime[DefaultProactor](RuntimeConfig(num_p_shards=2)) as rt:

        def _get_sid(mut io: FiberIo[DefaultProactor]) raises -> Int:
            var any = AnyIo.from_io(io)
            assert_equal(io.io_shard_id(), any.io_shard_id())
            return io.io_shard_id()

        assert_equal(rt[].run_fiber(_get_sid, shard_idx=0), 0)
        assert_equal(rt[].run_fiber(_get_sid, shard_idx=1), 1)

    # Verify 3-platform ABI constants at runtime too.
    comptime if CompilationTarget.is_macos():
        assert_equal(Int(O_EXCL), 0x0800)
        assert_equal(Int(AT_REMOVEDIR), 0x0080)
    elif CompilationTarget.is_linux():
        assert_equal(Int(O_EXCL), 0x0080)
        assert_equal(Int(AT_REMOVEDIR), 0x0200)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
