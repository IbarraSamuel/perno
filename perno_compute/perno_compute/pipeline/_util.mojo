"""Internal low-level placement initialization and ASAP-pin helpers for `perno_compute.pipeline`."""

from std.memory import ImmOpaquePointer
from std.sys import inlined_assembly


@inline(.always)
def _uninit[T: AnyType](out value: T):
    """Marks an output slot initialized for placement writes (`unsafe_write`).

    Safety:
        Callers must initialize every field/element of `value` before reading or
        destroying it.
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(value))


@inline(.always)
def _pin_keep_alive(p: ImmOpaquePointer[MutUnsafeUntrackedOrigin]):
    """Compiler barrier keeping stack-pinned context alive past Heartbeat joins.
    """
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)
