"""Perno Level 7b opt-in resilience combinators (Zero TLS, Real `StopToken` Cancellation).

Layer-0 zero-allocation P2300 Senders & `SenderAdaptor` pipe stages
(`perno.resilience.senders`):
- `RetryPolicy`, `Retry`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`,
  `Race`, `HedgedSelect`
- `FallbackStage`, `RecoverStage`, `TimeoutStage`, `AfterDelayStage`,
  `RaceStage`
- `fallback_to`, `recover_with`, `timeout_after`, `delay_by`, `race_with`,
  `hedged_with`
- `retry_sender`, `fallback_sender`, `recover_sender`, `timeout_sender`,
  `after_delay`, `race_sender`, `hedged_race_sender`, `hedged_select_sender`

Layer-1 monomorphized `Io` / `FiberIo` helpers (`perno.resilience.io`):
- `sleep_stoppable`, `retry`, `fallback`, `recover`, `timeout`,
  `timeout_sender_io`, `race`, `hedged_race`, `race_senders`,
  `hedged_race_senders`, `hedged_select`
"""

from perno.resilience.io import (
    fallback,
    hedged_race,
    hedged_race_senders,
    hedged_select,
    race,
    race_senders,
    recover,
    retry,
    sleep_stoppable,
    timeout,
    timeout_sender_io,
)
from perno.resilience.senders import (
    AfterDelay,
    AfterDelayOp,
    AfterDelayStage,
    Fallback,
    FallbackOp,
    FallbackStage,
    HedgedSelect,
    Race,
    RaceOp,
    RaceStage,
    Recover,
    RecoverOp,
    RecoverStage,
    Retry,
    RetryOp,
    RetryPolicy,
    Timeout,
    TimeoutOp,
    TimeoutStage,
    after_delay,
    delay_by,
    fallback_sender,
    fallback_to,
    hedged_race_sender,
    hedged_select_sender,
    hedged_with,
    race_sender,
    race_with,
    recover_sender,
    recover_with,
    retry_sender,
    timeout_after,
    timeout_sender,
)
