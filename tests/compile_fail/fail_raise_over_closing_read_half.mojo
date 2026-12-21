from perno.core.error import IoError
from perno.io.tcp import TcpStream
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _may_fail() raises IoError:
    raise IoError.AGAIN


def _raise_while_closing_read_half_live() raises IoError:
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var rd, wr = TcpStream.from_fd(Int32(3)).into_split()
    var guard_rd = rd^.closing(io)
    _may_fail()
    guard_rd^.close()
    _ = wr^


def main() raises:
    try:
        _raise_while_closing_read_half_live()
    except:
        pass
