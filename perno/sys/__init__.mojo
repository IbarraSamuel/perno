"""Perno Level 0 OS ABI and architecture primitives.

Submodules:
- `arch`: Cache-line constants, CPU pause/yield, hardware counters, bitops, prefetch.
- `posix`: Virtual memory, clocks, errno, and OS-divergent signal ABI.
- `thread`: Apple Silicon P/E-core topology, XNU QoS steering, Linux affinity, POSIX threads.
- `socket`: OS-divergent socket structs, flags, and syscall wrappers.
- `linux_uring`: Linux 5.15-6.15+ io_uring UAPI structs and syscall wrappers.
- `linux_epoll`: Linux x86_64/arm64 epoll ABI and eventfd wrappers.
- `macos_kqueue`: Darwin kevent64_s, timespec_c, and kqueue/kevent64 wrappers.
- `windows_iocp`: Windows OVERLAPPED, OVERLAPPED_ENTRY, WSABUF, and Win32 IOCP bindings.
"""
