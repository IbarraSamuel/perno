from std.os import remove
from std.os.path import exists
from std.subprocess import run
from std.sys import CompilationTarget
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
        "from std.collections import Array\n"
        "from std.sys import CompilationTarget\n"
        "from perno.sys.socket import AT_REMOVEDIR, O_EXCL, sockaddr_in,"
        " sockaddr_in6, sockaddr_storage, iovec, msghdr, close\n"
        "from perno.spi.sec import constant_time_eq, secure_zero\n"
        "from perno.sys.thread import QOS_CLASS_USER_INITIATED,"
        " detect_p_core_count, detect_e_core_count, set_current_thread_qos,"
        " set_current_thread_affinity, Thread, verify_thread_abi\n"
        "from perno.sys.linux_uring import verify_linux_uring_abi\n"
        "from perno.sys.linux_epoll import verify_linux_epoll_abi\n"
        "from perno.sys.macos_kqueue import verify_macos_kqueue_abi\n"
        "\n"
        "def main():\n"
        "    verify_linux_uring_abi()\n"
        "    verify_linux_epoll_abi()\n"
        "    verify_macos_kqueue_abi()\n"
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
        "    comptime if CompilationTarget.is_macos():\n"
        "        comptime assert Int(O_EXCL) == 0x0800\n"
        "        comptime assert Int(AT_REMOVEDIR) == 0x0080\n"
        "    elif CompilationTarget.is_linux():\n"
        "        comptime assert Int(O_EXCL) == 0x0080\n"
        "        comptime assert Int(AT_REMOVEDIR) == 0x0200\n"
        "    var b1 = Array[UInt8, 8](fill=UInt8(1))\n"
        "    var b2 = Array[UInt8, 8](fill=UInt8(1))\n"
        "    _ = constant_time_eq(Span(b1), Span(b2))\n"
        "    secure_zero(Span(b1))\n"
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


def test_cross_compile_individual_sys_modules() raises:
    var modules: List[String] = [
        "perno/sys/arch.mojo",
        "perno/sys/posix.mojo",
        "perno/sys/socket.mojo",
        "perno/sys/linux_uring.mojo",
        "perno/sys/linux_epoll.mojo",
        "perno/sys/macos_kqueue.mojo",
    ]
    var triples: List[String] = [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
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


def _verify_default_proactor_prelude(triple: String) raises:
    var driver_path = "/tmp/perno_cross_prelude_driver.mojo"
    var out_ll = String(t"/tmp/perno_cross_prelude_{triple}.ll")
    var driver_src = String(
        "from perno import (\n"
        "    ClosingFile,\n"
        "    ClosingListener,\n"
        "    ClosingStream,\n"
        "    ClosingUdpSocket,\n"
        "    Duration,\n"
        "    IoError,\n"
        "    Runtime,\n"
        "    RuntimeConfig,\n"
        "    TcpListener,\n"
        "    TcpStream,\n"
        ")\n"
        "from perno.spi import (\n"
        "    BufLeaseScope,\n"
        "    CoreShard,\n"
        "    DefaultProactor,\n"
        "    DisjointSpan,\n"
        "    FileReadAtSender,\n"
        "    FileSyncSender,\n"
        "    FileWriteAtSender,\n"
        "    Just,\n"
        "    OpKind,\n"
        "    RecvBufferedTimeoutSender,\n"
        "    RecvTimeoutSender,\n"
        "    ScopedInFlightOp,\n"
        "    ScopedIoLease,\n"
        "    SendBytes,\n"
        "    SendInt,\n"
        "    SendScalar,\n"
        "    SendString,\n"
        "    SleepSender,\n"
        "    StopCallbackNode,\n"
        "    StopTokenProvider,\n"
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


def test_clang_assemble_fiber_s_routines() raises:
    _verify_clang_assemble(
        "clang --target=arm64-apple-darwin",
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


def _is_asm_fn_label(trimmed: String, fn_name: String) -> Bool:
    return (
        trimmed.startswith('"')
        and trimmed.endswith('":')
        and fn_name in trimmed
    )


def _is_inline_asm_start(trimmed: String) -> Bool:
    return (
        trimmed == "; InlineAsm Start"
        or trimmed == "#APP"
        or trimmed == "//APP"
    )


def _assert_zero_asm_prologue(
    asm_txt: String, fn_name: String, context_label: String
) raises:
    var lines = asm_txt.split("\n")
    var found_fn = False
    var found_inline_asm = False
    var in_fn = False
    var prologue_insns = List[String]()

    for raw_line in lines:
        var trimmed = String(raw_line.strip())
        if not in_fn:
            if _is_asm_fn_label(trimmed, fn_name):
                found_fn = True
                in_fn = True
            continue

        if _is_inline_asm_start(trimmed):
            found_inline_asm = True
            break

        if trimmed.byte_length() == 0:
            continue

        if trimmed == ".cfi_endproc" or (
            trimmed.startswith('"') and trimmed.endswith('":')
        ):
            break

        if (
            trimmed.startswith(".")
            or trimmed.startswith(";")
            or trimmed.startswith("#")
            or trimmed.startswith("//")
        ):
            continue

        prologue_insns.append(trimmed)

    assert_true(
        found_fn,
        String(t"missing symbol '{fn_name}' in {context_label} ASM"),
    )
    assert_true(
        found_inline_asm,
        String(
            t"missing inline-asm start marker in '{fn_name}' ({context_label})"
        ),
    )
    if len(prologue_insns) > 0:
        var insn_list = String("")
        for i in range(len(prologue_insns)):
            if i > 0:
                insn_list += " | "
            insn_list += prologue_insns[i]
        raise Error(
            String(
                t"expected 0 compiler prologue instructions before inline asm"
                t" in '{fn_name}' ({context_label}), found"
                t" {len(prologue_insns)}: {insn_list}"
            )
        )


def _verify_naked_switch_zero_prologue(
    triple: String, opt_flag: String, extra_flags: String = ""
) raises:
    var driver_path = "/tmp/perno_cross_naked_prologue_driver.mojo"
    var out_asm = String(t"/tmp/perno_cross_naked_{triple}_{opt_flag}.s")
    var driver_src = String(
        "from std.memory import MutOpaquePointer, Pointer\n"
        "from perno.fiber.context import (\n"
        "    FiberContext,\n"
        "    USE_DIRECT_FIBER_ENTRY,\n"
        "    enter_new_fiber,\n"
        "    naked_switch_enabled,\n"
        "    restore_context,\n"
        "    switch_context,\n"
        ")\n"
        "\n"
        "def _naked_probe_entry(arg: MutOpaquePointer[MutUntrackedOrigin]):\n"
        "    _ = arg\n"
        "\n"
        "def main():\n"
        "    comptime assert naked_switch_enabled()\n"
        "    comptime assert USE_DIRECT_FIBER_ENTRY\n"
        "    var c1 = FiberContext()\n"
        "    var c2 = FiberContext()\n"
        "    var p1 = Pointer(to=c1).unsafe_origin_cast[MutUntrackedOrigin]()\n"
        "    var p2 = Pointer(to=c2).unsafe_origin_cast[MutUntrackedOrigin]()\n"
        "    switch_context(p1, p2)\n"
        "    enter_new_fiber(\n"
        "        p1,\n"
        "        UInt64(0),\n"
        "        _naked_probe_entry,\n"
        "        MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),\n"
        "    )\n"
        "    restore_context(p1)\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build --Werror -I . --target-triple {triple} {opt_flag}"
                t" {extra_flags} --emit=asm {driver_path} -o {out_asm}"
            )
        )
        assert_true(
            exists(out_asm),
            String(t"missing ASM output for {triple} ({opt_flag})"),
        )
        var asm_txt = _read_text(out_asm)
        var label = String(t"{triple} {opt_flag}")
        _assert_zero_asm_prologue(asm_txt, "_switch_context_impl", label)
        _assert_zero_asm_prologue(asm_txt, "_enter_new_fiber_impl", label)
        _assert_zero_asm_prologue(asm_txt, "_restore_context_impl", label)
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_asm)


def _verify_naked_switch_guard_fallback(
    triple: String, define_flag: String
) raises:
    var driver_path = "/tmp/perno_cross_guard_fallback_driver.mojo"
    var out_asm = String(t"/tmp/perno_cross_guard_{triple}.s")
    var driver_src = String(
        "from std.memory import MutOpaquePointer, Pointer\n"
        "from perno.fiber.context import (\n"
        "    FiberContext,\n"
        "    USE_DIRECT_FIBER_ENTRY,\n"
        "    enter_new_fiber,\n"
        "    naked_switch_enabled,\n"
        "    restore_context,\n"
        "    switch_context,\n"
        ")\n"
        "\n"
        "def _guard_probe_entry(arg: MutOpaquePointer[MutUntrackedOrigin]):\n"
        "    _ = arg\n"
        "\n"
        "def main():\n"
        "    comptime assert not naked_switch_enabled()\n"
        "    comptime assert not USE_DIRECT_FIBER_ENTRY\n"
        "    var c1 = FiberContext()\n"
        "    var c2 = FiberContext()\n"
        "    var p1 = Pointer(to=c1).unsafe_origin_cast[MutUntrackedOrigin]()\n"
        "    var p2 = Pointer(to=c2).unsafe_origin_cast[MutUntrackedOrigin]()\n"
        "    switch_context(p1, p2)\n"
        "    enter_new_fiber(\n"
        "        p1,\n"
        "        UInt64(0),\n"
        "        _guard_probe_entry,\n"
        "        MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),\n"
        "    )\n"
        "    restore_context(p1)\n"
    )

    try:
        with open(driver_path, "w") as f:
            f.write(driver_src)

        _ = _run_checked(
            String(
                t"mojo build --Werror -I . --target-triple {triple} -O2"
                t" {define_flag} --emit=asm {driver_path} -o {out_asm}"
            )
        )
        assert_true(
            exists(out_asm),
            String(t"missing guard fallback ASM for {triple} ({define_flag})"),
        )
    finally:
        _cleanup_file(driver_path)
        _cleanup_file(out_asm)


def test_naked_switch_zero_compiler_prologue_asm() raises:
    var triples: List[String] = [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
    ]
    comptime if CompilationTarget.is_macos() and CompilationTarget.is_arm():
        triples.append("arm64-apple-darwin")

    for triple in triples:
        _verify_naked_switch_zero_prologue(triple, "-O2")
        _verify_naked_switch_zero_prologue(triple, "-O3")

    # Explicit `=0` defines must NOT disable `_USE_NAKED_SWITCH`
    # (never check `is_defined` alone).
    _verify_naked_switch_zero_prologue(
        triples[0],
        "-O2",
        (
            "-D __SANITIZE_THREAD=0 -D PERNO_SANITIZE_THREAD=0"
            " -D PERNO_SANITIZE_UNDEFINED=0 -D PERNO_FIBER_FRAME_POINTER=0"
            " -D PERNO_FIBER_PAC=0 -D PERNO_FIBER_DISABLE_NAKED_SWITCH=0"
        ),
    )

    # Verify sanitizer/FP/PAC/override guards disable _USE_NAKED_SWITCH and
    # emit clean fallback ASM under --Werror across Linux & host targets.
    var guard_flags: List[String] = [
        "-D __SANITIZE_THREAD=1",
        "-D PERNO_SANITIZE_THREAD=1",
        "-D PERNO_SANITIZE_UNDEFINED=1",
        "-D PERNO_FIBER_FRAME_POINTER=1",
        "-D PERNO_FIBER_PAC=1",
        "-D PERNO_FIBER_DISABLE_NAKED_SWITCH=1",
        "-D PERNO_FIBER_DISABLE_NAKED_SWITCH=1 -D PERNO_FIBER_USE_ASM_ORACLE=1",
    ]
    for triple in triples:
        for flag in guard_flags:
            _verify_naked_switch_guard_fallback(triple, flag)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
