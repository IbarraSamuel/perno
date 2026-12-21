from perno.io.tcp import TcpStream
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _drop_closing_write_half_without_consuming():
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var rd, wr = TcpStream.from_fd(Int32(3)).into_split()
    var guard_wr = wr^.closing(io)
    _ = guard_wr.half.fd
    _ = rd^


def main():
    _drop_closing_write_half_without_consuming()
