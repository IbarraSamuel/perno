from std.os import remove
from std.os.path import exists
from std.subprocess import run
from std.testing import assert_true, TestSuite


def _cleanup_file(path: String):
    if exists(path):
        try:
            remove(path)
        except:
            pass


def _run_compile_fail(
    fixture_path: String,
    out_bin: String,
    required_substr_a: String,
    required_substr_b: String,
    extra_include: String = "",
) raises:
    var marker = "__PERNO_CF_EXIT__:"
    var inc_flag = String(
        t" -I {extra_include}"
    ) if extra_include.byte_length() > 0 else String("")
    var cmd = String(
        t"mojo build -I .{inc_flag} {fixture_path} -o {out_bin} 2>&1;"
        t' echo "{marker}$?"'
    )
    var output: String
    try:
        output = run(cmd)
    finally:
        _cleanup_file(out_bin)

    var parts = output.split(marker)
    assert_true(
        len(parts) >= 2,
        String(t"missing exit marker for {fixture_path}; output:\n{output}"),
    )
    var code_str = String(parts[len(parts) - 1]).strip()
    assert_true(
        code_str != "0",
        String(
            t"expected non-zero exit code for compile-fail fixture"
            t" {fixture_path}, got 0; output:\n{output}"
        ),
    )
    assert_true(
        not exists(out_bin),
        String(
            t"compile-fail fixture {fixture_path} unexpectedly produced binary"
        ),
    )
    assert_true(
        required_substr_a in output and required_substr_b in output,
        String(
            t"fixture {fixture_path} failed for unexpected reason.\nExpected"
            t" substrings: '{required_substr_a}' and"
            t" '{required_substr_b}'\nActual compiler output:\n{output}"
        ),
    )


def test_fail_drop_inflight() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_inflight.mojo",
        "/tmp/perno_cf_drop_inflight",
        "abandoned without being explicitly destroyed",
        "InFlightOp must be consumed",
    )


def test_fail_raise_over_inflight() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_inflight.mojo",
        "/tmp/perno_cf_raise_over_inflight",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_drop_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_buf_lease.mojo",
        "/tmp/perno_cf_drop_buf_lease",
        "abandoned without being explicitly destroyed",
        "BufLease must be returned via release",
    )


def test_fail_move_opstate() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_move_opstate.mojo",
        "/tmp/perno_cf_move_opstate",
        "Movable",
        "cannot transfer value",
    )


def test_fail_send_nonsend() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_send_nonsend.mojo",
        "/tmp/perno_cf_send_nonsend",
        "Send",
        "does not conform to trait 'Send'",
    )


def test_fail_buf_lease_uaf() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_buf_lease_uaf.mojo",
        "/tmp/perno_cf_buf_lease_uaf",
        "uninitialized value",
        "lease",
    )


def test_fail_drop_buf_lease_scope() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_buf_lease_scope.mojo",
        "/tmp/perno_cf_drop_buf_lease_scope",
        "abandoned without being explicitly destroyed",
        "BufLeaseScope must be consumed via a `with` statement",
    )


def test_fail_drop_scoped_inflight() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_scoped_inflight.mojo",
        "/tmp/perno_cf_drop_scoped_inflight",
        "abandoned without being explicitly destroyed",
        "ScopedInFlightOp must be consumed via a `with` statement",
    )


def test_fail_when_all_error_mismatch() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_when_all_error_mismatch.mojo",
        "/tmp/perno_cf_when_all_err",
        "constraint failed",
        "WhenAll requires S1.Error == S2.Error",
    )


def test_fail_with_timeout_error_mismatch() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_with_timeout_error_mismatch.mojo",
        "/tmp/perno_cf_with_timeout_err",
        "constraint failed",
        "WithTimeout requires S.Error == IoError",
    )


def test_fail_io_select_error_mismatch() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_io_select_error_mismatch.mojo",
        "/tmp/perno_cf_io_select_err",
        "constraint failed",
        "IoSelect requires S1.Error == S2.Error",
    )


def test_fail_let_value_error_mismatch() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_let_value_error_mismatch.mojo",
        "/tmp/perno_cf_let_value_err",
        "constraint failed",
        "LetValue requires S.Error == SOut.Error",
    )


def test_fail_immut_span_recv() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_immut_span_recv.mojo",
        "/tmp/perno_cf_immut_span_recv",
        "no matching method in call to 'recv'",
        "cannot be converted from 'Span[UInt8, ImmStaticOrigin]'",
    )


def test_fail_drop_just_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_just_buf_lease.mojo",
        "/tmp/perno_cf_drop_just_buf_lease",
        "abandoned without being explicitly destroyed",
        "Just[T] holding a linear non-Deinitable value",
    )


def test_fail_drop_then_just_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_then_just_buf_lease.mojo",
        "/tmp/perno_cf_drop_then_just_buf_lease",
        "abandoned without being explicitly destroyed",
        "Then",
    )


def test_fail_drop_select_value_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_select_value_buf_lease.mojo",
        "/tmp/perno_cf_drop_select_value_buf_lease",
        "abandoned without being explicitly destroyed",
        "SelectValue holding a linear non-Deinitable value",
    )


def test_fail_drop_owned_inflight() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_owned_inflight.mojo",
        "/tmp/perno_cf_drop_owned_inflight",
        "abandoned without being explicitly destroyed",
        "OwnedInFlightOp must be consumed",
    )


def test_fail_send_local_oneshot() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_send_local_oneshot.mojo",
        "/tmp/perno_cf_send_local_oneshot",
        "Send",
        "does not conform to trait 'Send'",
    )


def test_fail_send_optional_nonsend() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_send_optional_nonsend.mojo",
        "/tmp/perno_cf_send_optional_nonsend",
        "SendOptional",
        "has 'Send' type",
    )


def test_fail_drop_fallback_stage_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_fallback_stage_buf_lease.mojo",
        "/tmp/perno_cf_drop_fallback_stage_buf_lease",
        "abandoned without being explicitly destroyed",
        "FallbackStage holding a linear non-Deinitable secondary sender",
    )


def test_fail_drop_closing_stream() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_stream.mojo",
        "/tmp/perno_cf_drop_closing_stream",
        "abandoned without being explicitly destroyed",
        "ClosingStream / ClosingTcpStream must be consumed",
    )


def test_fail_drop_closing_listener() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_listener.mojo",
        "/tmp/perno_cf_drop_closing_listener",
        "abandoned without being explicitly destroyed",
        "ClosingListener / ClosingTcpListener must be consumed",
    )


def test_fail_drop_closing_file() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_file.mojo",
        "/tmp/perno_cf_drop_closing_file",
        "abandoned without being explicitly destroyed",
        "ClosingFile must be consumed",
    )


def test_fail_drop_closing_udp_socket() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_udp_socket.mojo",
        "/tmp/perno_cf_drop_closing_udp_socket",
        "abandoned without being explicitly destroyed",
        "ClosingUdpSocket must be consumed",
    )


def test_fail_drop_closing_unix_stream() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_unix_stream.mojo",
        "/tmp/perno_cf_drop_closing_unix_stream",
        "abandoned without being explicitly destroyed",
        "ClosingUnixStream must be consumed",
    )


def test_fail_drop_closing_unix_listener() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_unix_listener.mojo",
        "/tmp/perno_cf_drop_closing_unix_listener",
        "abandoned without being explicitly destroyed",
        "ClosingUnixListener must be consumed",
    )


def test_fail_drop_closing_pipe() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_pipe.mojo",
        "/tmp/perno_cf_drop_closing_pipe",
        "abandoned without being explicitly destroyed",
        "ClosingPipe must be consumed",
    )


def test_fail_raise_over_closing_stream() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_closing_stream.mojo",
        "/tmp/perno_cf_raise_over_closing_stream",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_raise_over_closing_file() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_closing_file.mojo",
        "/tmp/perno_cf_raise_over_closing_file",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_raise_over_closing_udp_socket() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_closing_udp_socket.mojo",
        "/tmp/perno_cf_raise_over_closing_udp_socket",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_escape_proactor_fiber_executor() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_escape_proactor_fiber_executor.mojo",
        "/tmp/perno_cf_escape_proactor_fiber_executor",
        "value 'shard' cannot be consumed, because it is used later",
        "deinit(shard^)",
    )


def test_fail_escape_proactor_fiber_executor_sim() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_escape_proactor_fiber_executor_sim.mojo",
        "/tmp/perno_cf_escape_proactor_fiber_executor_sim",
        "value 'sim' cannot be consumed, because it is used later",
        "deinit(sim^)",
    )


def test_fail_escape_proactor_io() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_escape_proactor_io.mojo",
        "/tmp/perno_cf_escape_proactor_io",
        "value 'sim' cannot be consumed, because it is used later",
        "deinit(sim^)",
    )


def test_fail_escape_proactor_io_shard() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_escape_proactor_io_shard.mojo",
        "/tmp/perno_cf_escape_proactor_io_shard",
        "value 'shard' cannot be consumed, because it is used later",
        "deinit(shard^)",
    )


def test_fail_send_local_rc() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_send_local_rc.mojo",
        "/tmp/perno_cf_send_local_rc",
        "Send",
        "does not conform to trait 'Send'",
    )


def test_fail_drop_closing_temp_file() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_temp_file.mojo",
        "/tmp/perno_cf_drop_closing_temp_file",
        "abandoned without being explicitly destroyed",
        "ClosingTempFile must be consumed",
    )


def test_fail_raise_over_closing_temp_file() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_closing_temp_file.mojo",
        "/tmp/perno_cf_raise_over_closing_temp_file",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_drop_pinned_buf_lease() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_pinned_buf_lease.mojo",
        "/tmp/perno_cf_drop_pinned_buf_lease",
        "abandoned without being explicitly destroyed",
        "Release PinnedBufLease via lease^.release()",
        extra_include="perno_gpu",
    )


def test_fail_pinned_buf_lease_uaf() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_pinned_buf_lease_uaf.mojo",
        "/tmp/perno_cf_pinned_buf_lease_uaf",
        "uninitialized value",
        "lease",
        extra_include="perno_gpu",
    )


def test_fail_drop_closing_read_half() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_read_half.mojo",
        "/tmp/perno_cf_drop_closing_read_half",
        "abandoned without being explicitly destroyed",
        "ClosingReadHalf must be consumed",
    )


def test_fail_drop_closing_write_half() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_drop_closing_write_half.mojo",
        "/tmp/perno_cf_drop_closing_write_half",
        "abandoned without being explicitly destroyed",
        "ClosingWriteHalf must be consumed",
    )


def test_fail_raise_over_closing_read_half() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_raise_over_closing_read_half.mojo",
        "/tmp/perno_cf_raise_over_closing_read_half",
        "abandoned without being explicitly destroyed",
        "value was not consumed when an error is thrown",
    )


def test_fail_fused_simd_dtype_mismatch() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_fused_simd_dtype_mismatch.mojo",
        "/tmp/perno_cf_fused_simd_dtype_mismatch",
        "constraint failed",
        "dtype mismatch",
        extra_include="perno_compute",
    )


def test_fail_fused_simd_run_inplace_dtype_change() raises:
    _run_compile_fail(
        "tests/compile_fail/fail_fused_simd_run_inplace_dtype_change.mojo",
        "/tmp/perno_cf_fused_simd_run_inplace_dtype_change",
        "violated constraint",
        "K.dtype == K.out_dtype",
        extra_include="perno_compute",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
