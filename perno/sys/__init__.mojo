"""Perno Level 0 OS ABI and architecture primitives.

Submodules:
- `arch`: Cache-line constants, CPU pause/yield, hardware counters, bitops, prefetch.
- `posix`: Virtual memory, clocks, errno, and OS-divergent signal ABI.
- `thread`: Apple Silicon P/E-core topology, XNU QoS steering, Linux affinity, POSIX threads.
- `socket`: OS-divergent socket structs, flags, and syscall wrappers.
- `linux_uring`: Linux 5.15-6.15+ io_uring UAPI structs and syscall wrappers.
- `linux_epoll`: Linux x86_64/arm64 epoll ABI and eventfd wrappers.
- `macos_kqueue`: Darwin kevent64_s, timespec_c, and kqueue/kevent64 wrappers.
- `random`: Thread-safe, zero-TLS OS CSPRNG (`arc4random_buf` / `getrandom`).
- `signal`: OS-native async signal delivery (`EVFILT_SIGNAL` / `signalfd` + self-pipe).
"""

from perno.sys.signal import (
    SFD_CLOEXEC,
    SFD_NONBLOCK,
    SIG_BLOCK,
    SIG_DFL,
    SIG_IGN,
    SIG_SETMASK,
    SIG_UNBLOCK,
    SIGHUP,
    SIGINT,
    SIGTERM,
    SIGUSR1,
    SIGUSR2,
    SignalSet,
    SignalWatcher,
    block_signals_current_thread,
    getpid,
    kill,
    pthread_kill,
    pthread_sigmask,
    sigaddset,
    sigemptyset,
    signalfd,
    signalfd_siginfo_t,
    unblock_signals_current_thread,
    verify_signal_abi,
)
