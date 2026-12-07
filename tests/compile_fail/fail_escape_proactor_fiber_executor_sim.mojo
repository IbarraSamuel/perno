from perno.fiber.executor import FiberExecutor
from perno.proactor.sim import SimProactor


def _escape_fiber_executor_past_proactor():
    var sim = SimProactor(UInt64(1))
    var exec = FiberExecutor(sim)
    deinit(sim^)
    _ = exec.active_fibers


def main():
    _escape_fiber_executor_past_proactor()
