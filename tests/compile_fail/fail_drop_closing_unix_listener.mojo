from perno.io.traits import ProactorIo
from perno.io.unix import UnixListener
from perno.proactor.sim import SimProactor


def _drop_closing_unix_listener_without_consuming():
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var closing_guard = UnixListener.from_fd(Int32(3)).closing(io)
    _ = closing_guard.listener.fd


def main():
    _drop_closing_unix_listener_without_consuming()
