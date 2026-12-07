from perno.core.error import IoError
from perno.io.tcp import TcpStream
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _may_fail() raises IoError:
    raise IoError.AGAIN


def _raise_while_closing_stream_live() raises IoError:
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var closing_guard = TcpStream.from_fd(Int32(3)).closing(io)
    _may_fail()
    closing_guard^.close()


def main() raises:
    try:
        _raise_while_closing_stream_live()
    except:
        pass
