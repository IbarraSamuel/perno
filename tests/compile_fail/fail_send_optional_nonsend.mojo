from perno.core.traits import SendOptional


struct _NotSend(Movable):
    var x: Int

    def __init__(out self, x: Int):
        self.x = x


def main():
    var bad = SendOptional[_NotSend](_NotSend(1))
    _ = bad^
