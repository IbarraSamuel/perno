from perno import TcpStream
from perno.spi import EagerIo


def _immut_span_recv(mut io: EagerIo, mut stream: TcpStream) raises:
    var ro = StaticString("immutable-buffer").as_bytes()
    _ = stream.recv(io, ro)


def main():
    pass
