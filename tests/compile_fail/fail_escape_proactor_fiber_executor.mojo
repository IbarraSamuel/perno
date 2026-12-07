from perno.fiber.executor import FiberExecutor
from perno.proactor.sim import SimProactor
from perno.sched.worker import CoreShard


def _escape_fiber_executor_past_shard():
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)
    deinit(shard^)
    _ = exec.active_fibers


def main():
    _escape_fiber_executor_past_shard()
