from perno.core.combinators import IoSelect, Just, JustError


def _mismatched_io_select():
    _ = IoSelect(Just(Int(1)), JustError[String, Int](String("boom")))


def main():
    _mismatched_io_select()
