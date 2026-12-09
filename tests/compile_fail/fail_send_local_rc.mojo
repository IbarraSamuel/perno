from perno.mem import LocalRc
from perno.spi import Send


def _send_across_shards[T: Send](var x: T):
    _ = x^


def main():
    var rc = LocalRc[Int](42)
    _send_across_shards(rc^)
