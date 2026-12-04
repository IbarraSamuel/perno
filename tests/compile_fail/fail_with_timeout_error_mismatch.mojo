from perno.core.combinators import JustError, WithTimeout


def _mismatched_with_timeout():
    _ = WithTimeout(JustError[String, Int](String("boom")), UInt64(1_000_000))


def main():
    _mismatched_with_timeout()
