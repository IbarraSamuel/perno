from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _escape_proactor_io_past_proactor():
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    deinit(sim^)
    _ = io.supports_concurrency()


def main():
    _escape_proactor_io_past_proactor()
