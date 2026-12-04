from perno.core.combinators import Just
from perno.core.header import WorkerHandle
from perno.core.traits import Receiver


struct _NoopReceiver(Receiver):
    def __init__(out self):
        pass

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        _ = value^

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


def _attempt_move_opstate():
    var op = Just(Int(42)).connect(_NoopReceiver())
    var moved = op^
    _ = moved


def main():
    _attempt_move_opstate()
