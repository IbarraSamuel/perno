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


def _run_checked(cmd: String) raises -> String:
    var marker = "__PERNO_CC_OK__"
    var full_cmd = String(t"{cmd} 2>&1 && echo {marker}")
    var out = run(full_cmd)
    if marker not in out:
        raise Error(String(t"command failed:\n  cmd: {cmd}\n  output:\n{out}"))
    return out


def _read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def _verify_driver_cross_compile(triple: String) raises:
    var driver_path = "/tmp/perno_cross_sys_driver.mojo"
    var out_ll = String(t"/tmp/perno_cross_sys_{triple}.ll")
    var driver_src = String(
        "from perno.sys.arch import CACHE_LINE_SIZE, CROSS_CORE_LINE_SIZE,"
        " DEFAULT_OS_PAGE_SIZE, ctz64, clz64\n"
        "from perno.sys.posix import SIGSTKSZ_BYTES, sigset_t, stack_t,"
        " sigaction_t, mmap, munmap, mprotect, madvise, PROT_READ, PROT_WRITE,"
        " MAP_PRIVATE, MAP_ANON\n"
        "from perno.sys.socket import sockaddr_in, sockaddr_in6,"
        " sockaddr_storage, iovec, msghdr, close\n"
        "from perno.sys.thread import QOS_CLASS_USER_INITIATED,"
        " detect_p_core_count, detect_e_core_count, set_current_thread_qos,"
        " set_current_thread_affinity, Thread, verify_thread_abi\n"
        "from perno.sys.linux_uring import verify_linux_uring_abi\n"
        "from perno.sys.linux_epoll import verify_linux_epoll_abi\n"
        "from perno.sys.macos_kqueue import verify_macos_kqueue_abi\n"
        "from perno.sys.windows_iocp import verify_windows_iocp_abi\n"
        "\n"
        "def main():\n"
        "    verify_linux_uring_abi()\n"
        "    verify_linux_epoll_abi()\n"
        "    verify_macos_kqueue_abi()\n"
        "    verify_windows_iocp_abi()\n"
        "    verify_thread_abi()\n"
        "    _ = CACHE_LINE_SIZE\n"
        "    _ = CROSS_CORE_LINE_SIZE\n"
        "    _ = DEFAULT_OS_PAGE_SIZE\n"
        "    _ = SIGSTKSZ_BYTES\n"
        "    _ = QOS_CLASS_USER_INITIATED\n"
        "    _ = ctz64(UInt64(8))\n"
        "    _ = clz64(UInt64(8))\n"
        "    _ = detect_p_core_count()\n"
        "    _ = detect_e_core_count()\n"
        "    _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)\n"
        "    _ = set_current_thread_affinity(0)\n"
        "    var p = mmap(None, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE |"
        " MAP_ANON, -1, 0)\n"
        "    if case .some(ptr) = p:\n"
        "        _ = mprotect(ptr, 4096, PROT_READ)\n"
        "        _ = madvise(ptr, 4096, 0)\n"
        "        _ = munmap(ptr, 4096)\n"
        "    _ = close(-1)\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit=llvm"
                t" {driver_path} -o {out_ll}"
            )
        )
        assert_true(
            exists(out_ll), String(t"missing LLVM IR output for {triple}")
        )
        var ir = _read_text(out_ll)
        assert_true(
            ir.byte_length() > 0, String(t"empty LLVM IR output for {triple}")
        )
        assert_true(
            triple in ir,
            String(t"expected target triple {triple} in LLVM IR"),
        )
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_ll)


def _verify_module_cross_compile(
    module_path: String, triple: String, emit: String = "llvm"
) raises:
    var sanitized = module_path.replace("/", "_").replace(".", "_")
    var ext = "s" if emit == "asm" else "ll"
    var out_path = String(t"/tmp/perno_cc_{sanitized}_{triple}.{ext}")
    try:
        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit={emit}"
                t" {module_path} -o {out_path}"
            )
        )
        assert_true(
            exists(out_path),
            String(t"missing {emit} output for {module_path} ({triple})"),
        )
        var content = _read_text(out_path)
        assert_true(
            content.byte_length() > 0,
            String(t"empty {emit} output for {module_path} ({triple})"),
        )
    finally:
        _cleanup_file(out_path)


def _verify_linux_proactor_and_fiber_driver(
    triple: String, expected_asm_token: String
) raises:
    var driver_path = "/tmp/perno_cross_linux_stack_driver.mojo"
    var out_ll = String(t"/tmp/perno_cross_linux_stack_{triple}.ll")
    var out_asm = String(t"/tmp/perno_cross_linux_stack_{triple}.s")
    var driver_src = String(
        "from perno.proactor.linux_uring import IoUringProactor,"
        " verify_linux_uring_proactor_abi\n"
        "from perno.proactor.linux_epoll import EpollProactor\n"
        "from perno.fiber.context import FiberContext, switch_context,"
        " verify_fiber_context_abi\n"
        "\n"
        "def main():\n"
        "    verify_linux_uring_proactor_abi()\n"
        "    verify_fiber_context_abi()\n"
        "    var uring = IoUringProactor()\n"
        "    var epoll = EpollProactor()\n"
        "    var c1 = FiberContext()\n"
        "    var c2 = FiberContext()\n"
        "    switch_context(c1, c2)\n"
        "    _ = uring.ring_fd\n"
        "    _ = epoll.epoll_wait_syscalls\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit=llvm"
                t" {driver_path} -o {out_ll}"
            )
        )
        assert_true(
            exists(out_ll),
            String(t"missing LLVM IR for linux stack ({triple})"),
        )
        var ir = _read_text(out_ll)
        assert_true(
            triple in ir,
            String(t"expected target triple {triple} in linux stack LLVM IR"),
        )

        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit=asm"
                t" {driver_path} -o {out_asm}"
            )
        )
        assert_true(
            exists(out_asm), String(t"missing ASM for linux stack ({triple})")
        )
        var asm_txt = _read_text(out_asm)
        assert_true(
            expected_asm_token in asm_txt,
            String(
                t"expected inline asm token '{expected_asm_token}' in {triple}"
                t" ASM"
            ),
        )
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_ll)
        _cleanup_file(out_asm)


def _verify_windows_iocp_proactor_driver() raises:
    var triple = "x86_64-pc-windows-msvc"
    var driver_path = "/tmp/perno_cross_win_iocp_driver.mojo"
    var out_ll = "/tmp/perno_cross_win_iocp.ll"
    var driver_src = String(
        "from perno.proactor.windows_iocp import WindowsIocpProactor,"
        " verify_windows_iocp_proactor_abi\n"
        "\n"
        "def main():\n"
        "    verify_windows_iocp_proactor_abi()\n"
        "    var p = WindowsIocpProactor()\n"
        "    _ = p.shard_id\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit=llvm"
                t" {driver_path} -o {out_ll}"
            )
        )
        assert_true(exists(out_ll), "missing LLVM IR for windows IOCP driver")
        var ir = _read_text(out_ll)
        assert_true(
            triple in ir,
            "expected x86_64-pc-windows-msvc triple in windows IOCP LLVM IR",
        )
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_ll)


def _verify_clang_assemble(
    cmd_prefix: String, asm_path: String, out_obj: String
) raises:
    try:
        _ = _run_checked(String(t"{cmd_prefix} -c {asm_path} -o {out_obj}"))
        assert_true(
            exists(out_obj),
            String(t"missing object output for {asm_path}"),
        )
        var size_out = _run_checked(String(t"wc -c < {out_obj}"))
        assert_true(
            Int(size_out.split("\n")[0].strip()) > 0,
            String(t"empty object file for {asm_path}"),
        )
    finally:
        _cleanup_file(out_obj)


def test_cross_compile_sys_driver_x86_64_linux() raises:
    _verify_driver_cross_compile("x86_64-unknown-linux-gnu")


def test_cross_compile_sys_driver_aarch64_linux() raises:
    _verify_driver_cross_compile("aarch64-unknown-linux-gnu")


def test_cross_compile_sys_driver_x86_64_windows() raises:
    _verify_driver_cross_compile("x86_64-pc-windows-msvc")


def test_cross_compile_individual_sys_modules() raises:
    var modules: List[String] = [
        "perno/sys/arch.mojo",
        "perno/sys/posix.mojo",
        "perno/sys/socket.mojo",
        "perno/sys/linux_uring.mojo",
        "perno/sys/linux_epoll.mojo",
        "perno/sys/macos_kqueue.mojo",
        "perno/sys/windows_iocp.mojo",
    ]
    var triples: List[String] = [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
    ]
    for mod in modules:
        for triple in triples:
            _verify_module_cross_compile(mod, triple, "llvm")


def test_cross_compile_proactor_and_fiber_x86_64_linux() raises:
    var triple = "x86_64-unknown-linux-gnu"
    var mods: List[String] = [
        "perno/proactor/linux_uring.mojo",
        "perno/proactor/linux_epoll.mojo",
        "perno/fiber/context.mojo",
    ]
    for mod in mods:
        _verify_module_cross_compile(mod, triple, "llvm")
        _verify_module_cross_compile(mod, triple, "asm")
    _verify_linux_proactor_and_fiber_driver(triple, "%rbx")


def test_cross_compile_proactor_and_fiber_aarch64_linux() raises:
    var triple = "aarch64-unknown-linux-gnu"
    var mods: List[String] = [
        "perno/proactor/linux_uring.mojo",
        "perno/proactor/linux_epoll.mojo",
        "perno/fiber/context.mojo",
    ]
    for mod in mods:
        _verify_module_cross_compile(mod, triple, "llvm")
        _verify_module_cross_compile(mod, triple, "asm")
    _verify_linux_proactor_and_fiber_driver(triple, "x19")


def test_cross_compile_windows_iocp_proactor() raises:
    _verify_module_cross_compile(
        "perno/proactor/windows_iocp.mojo", "x86_64-pc-windows-msvc", "llvm"
    )
    _verify_windows_iocp_proactor_driver()


def _verify_default_proactor_prelude(triple: String) raises:
    var driver_path = "/tmp/perno_cross_prelude_driver.mojo"
    var out_ll = String(t"/tmp/perno_cross_prelude_{triple}.ll")
    var driver_src = String(
        "from perno import (\n"
        "    BufLeaseScope,\n"
        "    ClosingFile,\n"
        "    ClosingListener,\n"
        "    ClosingStream,\n"
        "    ClosingUdpSocket,\n"
        "    CoreShard,\n"
        "    DefaultProactor,\n"
        "    DisjointSpan,\n"
        "    Duration,\n"
        "    FileReadAtSender,\n"
        "    FileSyncSender,\n"
        "    FileWriteAtSender,\n"
        "    IoError,\n"
        "    Just,\n"
        "    OpKind,\n"
        "    RecvBufferedTimeoutSender,\n"
        "    RecvTimeoutSender,\n"
        "    Runtime,\n"
        "    RuntimeConfig,\n"
        "    ScopedInFlightOp,\n"
        "    ScopedIoLease,\n"
        "    SendBytes,\n"
        "    SendInt,\n"
        "    SendScalar,\n"
        "    SendString,\n"
        "    SleepSender,\n"
        "    StopCallbackNode,\n"
        "    StopTokenProvider,\n"
        "    TcpListener,\n"
        "    TcpStream,\n"
        "    Then,\n"
        "    WithStopToken,\n"
        "    join_recurse_raises,\n"
        ")\n"
        "from perno.core import (\n"
        "    BufLeaseScope as CoreBufLeaseScope,\n"
        "    Duration as CoreDuration,\n"
        "    ScopedInFlightOp as CoreScopedInFlightOp,\n"
        "    SleepSender as CoreSleepSender,\n"
        "    WithStopToken as CoreWithStopToken,\n"
        ")\n"
        "from perno.io import (\n"
        "    ClosingFile as IoClosingFile,\n"
        "    ClosingUdpSocket as IoClosingUdpSocket,\n"
        "    RecvBufferedTimeoutSender as IoRecvBufferedTimeoutSender,\n"
        "    RecvTimeoutSender as IoRecvTimeoutSender,\n"
        ")\n"
        "from perno.proactor import DefaultProactor as ProactorDefault\n"
        "\n"
        "def main():\n"
        "    var cfg = RuntimeConfig(num_p_shards=1)\n"
        "    var shard = CoreShard(shard_id=UInt16(0))\n"
        "    var p2 = CoreShard[ProactorDefault](shard_id=UInt16(1))\n"
        "    _ = shard.shard_id\n"
        "    _ = p2.shard_id\n"
        "    _ = SleepSender(Duration.us(1))\n"
        "    _ = CoreSleepSender(CoreDuration.us(2))\n"
        "    _ = SendInt(1)\n"
        "    _ = cfg\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build -I . --target-triple {triple} --emit=llvm"
                t" {driver_path} -o {out_ll}"
            )
        )
        assert_true(
            exists(out_ll),
            String(t"missing LLVM IR for DefaultProactor prelude ({triple})"),
        )
        var ir = _read_text(out_ll)
        assert_true(
            triple in ir,
            String(
                t"expected target triple {triple} in DefaultProactor prelude"
                t" LLVM IR"
            ),
        )
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_ll)


def test_cross_compile_default_proactor_prelude() raises:
    _verify_default_proactor_prelude("x86_64-unknown-linux-gnu")
    _verify_default_proactor_prelude("aarch64-unknown-linux-gnu")
    _verify_default_proactor_prelude("x86_64-pc-windows-msvc")


def test_clang_assemble_fiber_s_routines() raises:
    _verify_clang_assemble(
        "clang",
        "perno/fiber/asm/switch_aarch64_darwin.s",
        "/tmp/perno_cc_switch_aarch64_darwin.o",
    )
    _verify_clang_assemble(
        "clang --target=x86_64-unknown-linux-gnu",
        "perno/fiber/asm/switch_x86_64_sysv.s",
        "/tmp/perno_cc_switch_x86_64_sysv.o",
    )
    _verify_clang_assemble(
        "clang --target=aarch64-unknown-linux-gnu",
        "perno/fiber/asm/switch_aarch64_linux.s",
        "/tmp/perno_cc_switch_aarch64_linux.o",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
