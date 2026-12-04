"""Standalone `perno_gpu` package bridging Perno reactors to GPU pinned memory & events."""

from perno_gpu.domain import (
    EventQueryProvider,
    GpuCompletionBridge,
    GpuPollDropFn,
    GpuPollReadyFn,
    PendingGpuSlot,
    PinnedIoBuffer,
    PinnedMemProvider,
)
from perno_gpu.max_bridge import (
    MaxCompletionFlag,
    MaxFlagLoadFn,
    MaxGpuEventPoller,
    MaxHostBuffer,
    MaxPinnedIoBuffer,
    MaxReleaseHookFn,
)
