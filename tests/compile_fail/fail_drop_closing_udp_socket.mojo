from perno.io.traits import ProactorIo
from perno.io.udp import UdpSocket
from perno.proactor.sim import SimProactor


def _drop_closing_udp_socket_without_consuming():
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var closing_guard = UdpSocket.from_fd(Int32(3)).closing(io)
    _ = closing_guard.socket.fd


def main():
    _drop_closing_udp_socket_without_consuming()
