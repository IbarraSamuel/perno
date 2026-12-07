from perno.io.fs import File
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _drop_closing_file_without_consuming():
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var closing_guard = File.from_fd(Int32(3)).closing(io)
    _ = closing_guard.file.fd


def main():
    _drop_closing_file_without_consuming()
