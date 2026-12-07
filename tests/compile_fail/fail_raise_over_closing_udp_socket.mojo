from perno.core.error import IoError
from perno.io.traits import ProactorIo
from perno.io.udp import UdpSocket
from perno.proactor.sim import SimProactor


def _may_fail() raises IoError:
    raise IoError.AGAIN


def _raise_while_closing_udp_socket_live() raises IoError:
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var closing_guard = UdpSocket.from_fd(Int32(3)).closing(io)
    _may_fail()
    closing_guard^.__exit__()


def main() raises:
    try:
        _raise_while_closing_udp_socket_live()
    except:
        pass
