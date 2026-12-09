"""Perno Level 4 proactor traits, concrete backends, and `DefaultProactor`."""

from std.sys import CompilationTarget

from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.noop import NoopProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import (
    BlockingWorkFn,
    CompletionEvent,
    KernelCaps,
    Proactor,
    ProactorConfig,
    ProactorFileStat,
    RingProfile,
    SimFaultConfig,
)

comptime DefaultProactor = KqueueProactor if CompilationTarget.is_macos() else IoUringProactor
