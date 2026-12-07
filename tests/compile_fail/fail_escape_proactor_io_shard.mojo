from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor
from perno.sched.worker import CoreShard


def _escape_proactor_io_past_shard():
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var io = ProactorIo(shard)
    deinit(shard^)
    _ = io.supports_concurrency()


def main():
    _escape_proactor_io_past_shard()
