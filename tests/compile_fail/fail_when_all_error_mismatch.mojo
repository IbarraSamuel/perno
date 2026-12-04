from perno.core.combinators import Just, JustError, WhenAll
from perno.core.error import IoError


def _mismatched_when_all():
    _ = WhenAll(Just(Int(1)), JustError[String, Int](String("boom")))


def main():
    _mismatched_when_all()
