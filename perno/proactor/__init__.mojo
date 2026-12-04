"""Perno Level 4 proactor traits, concrete backends, and `DefaultProactor`."""

from std.sys import CompilationTarget

from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import (
    CompletionEvent,
    KernelCaps,
    Proactor,
    ProactorConfig,
    RingProfile,
    SimFaultConfig,
)
from perno.proactor.windows_iocp import WindowsIocpProactor

comptime DefaultProactor = KqueueProactor if CompilationTarget.is_macos() else (
    WindowsIocpProactor if CompilationTarget._os()
    == "windows" else IoUringProactor
)
