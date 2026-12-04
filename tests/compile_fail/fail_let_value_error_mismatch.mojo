from perno.core.combinators import Just, JustError, LetValue


def _next(var x: Int) -> Just[Int]:
    return Just(x + 1)


def _mismatched_let_value():
    _ = LetValue(JustError[String, Int](String("boom")), _next)


def main():
    _mismatched_let_value()
