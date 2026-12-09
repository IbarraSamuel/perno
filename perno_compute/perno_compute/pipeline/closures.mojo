"""Zero-allocation closure stage adapters for Perno compute pipelines.

Provides `ClosureStage` / `stage(...)` for borrowed `{imm}` capturing closures
that compose directly with `|` and `&` with zero heap allocations, plus
`OwnedClosureStage` / `owned_stage(...)` for value-owning closures.
"""

from std.memory import Pointer

from perno_compute.pipeline.stages import ComposableStage


struct ClosureStage[
    o: ImmOrigin,
    //,
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) -> Out,
](ComposableStage, Movable):
    """Borrowed wrapper turning any capturing closure into a `ComposableStage`.

    Stores an immutable pointer with origin `o` to the caller's closure value,
    supporting `{imm}` captures and plain `def` functions with zero copies and
    zero heap allocations.
    """

    comptime I = Self.In
    comptime O = Self.Out

    var func: Pointer[Self.F, Self.o]

    @inline(.always)
    def __init__(out self, ref[Self.o] func: Self.F):
        self.func = Pointer(to=func)

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.func[](arg)


def stage[
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) -> Out,
    o: ImmOrigin,
](ref[o] func: F) -> ClosureStage[o=o, In, Out, F]:
    """Lifts any capturing closure, thin `def`, or `lambda` into a zero-alloc `ComposableStage`.

    Infers `In` and `Out` automatically (`stage(f)`), while remaining
    backwards-compatible with explicit `stage[In, Out](f)` (`11.7`).
    """
    return ClosureStage[o=o, In, Out, F](func)


struct OwnedClosureStage[
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) -> Out,
](ComposableStage, Movable):
    """Value-owning wrapper turning a movable capturing closure into a `ComposableStage`.
    """

    comptime I = Self.In
    comptime O = Self.Out

    var func: Self.F

    @inline(.always)
    def __init__(out self, var func: Self.F):
        self.func = func^

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.func(arg)


def owned_stage[
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) -> Out,
](var func: F) -> OwnedClosureStage[In, Out, F]:
    """Lifts an owned capturing Mojo closure into a movable `ComposableStage`.
    """
    return OwnedClosureStage[In, Out, F](func^)
