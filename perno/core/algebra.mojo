"""Layer-0 P2300 Sender operator algebra (`|`, `&`, `group(...)`, `pipe(...)`).

Provides cycle-free Level-2 re-exports of Perno's zero-allocation Layer-0
P2300 operator algebra:

- `ComposableSender`: Zero-overhead mixin trait adding `|` and associatively
  flattened `&` to any `Sender`.
- `SenderAdaptor`: Extensible RHS pipe-stage protocol for built-in and Option B
  combinators (e.g., `with_timeout`, `with_stop_token`, `perno.resilience`).
- `WhenAllFlat` / `WhenAllFlatOp` / `when_all`: Associatively flattened variadic
  parallel fan-out with linear `not Deinitable` value and `StopToken` support.
- `GroupSender` / `group`: Opaque zero-OpState-overhead wrapper opting into
  nested tuple output under `&`.
- `PipeSender` / `pipe`: Zero-OpState-overhead wrapper lifting plain `Sender`s
  into the `|` / `&` algebra.
- `ThenStage` / `then`, `LetValueStage` / `let_value`, `WithTimeoutStage` /
  `with_timeout`, `WithStopTokenStage` / `with_stop_token`.
"""

from perno.core.combinators import (
    ComposableSender,
    GroupSender,
    LetValueStage,
    PipeSender,
    SenderAdaptor,
    ThenStage,
    WhenAllFlat,
    WhenAllFlatOp,
    WithStopTokenStage,
    WithTimeoutStage,
    group,
    let_value,
    pipe,
    then,
    when_all,
    with_stop_token,
    with_timeout,
)
