from perno import EagerIo, TcpStream


def _immut_span_recv(mut io: EagerIo, mut stream: TcpStream[Int32]) raises:
    var ro = StaticString("immutable-buffer").as_bytes()
    _ = stream.recv(io, ro)


def main():
    pass
