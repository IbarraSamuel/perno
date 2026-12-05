"""Tier 3 Experimental (`perno.experimental`) — Evolving Diagnostics, Simulation,
and Kernel-Feature Previews (`Gap 13.8`).

Symbols in `perno.experimental` may change signatures between minor `0.x`
releases while stabilizing for promotion into Tier 1 (`perno`) or Tier 2
(`perno.spi`).
"""

from perno.fiber import (
    NO_WAIT_FD,
    PERNO_FIBER_SAVE_FP_CTRL,
    PERNO_FIBER_USE_ASM_ORACLE,
    FiberSnapshot,
    asan_fiber_hooks_enabled,
    fiber_state_name,
    guard_registry_active_count,
    guard_registry_chunk_count,
    op_kind_name,
    save_fp_ctrl,
    use_asm_oracle,
)
from perno.introspect import dump_executor_fibers
from perno.mem import DEFAULT_SLAB_STATS, ENABLE_SLAB_STATS
from perno.proactor import (
    IoUringProactor,
    KernelCaps,
    NoopProactor,
    RingProfile,
    SimFaultConfig,
    SimProactor,
)
from perno.proactor.linux_epoll import (
    LinuxProactorKind,
    probe_linux_proactor_kind,
)
from perno.proactor.linux_uring import UringTier
