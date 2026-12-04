from perno.core.traits import Send


struct LocalShardState(Movable):
    var count: Int

    def __init__(out self, count: Int):
        self.count = count


def _dispatch_cross_shard[T: Send](var payload: T):
    _ = payload^


def main():
    var local = LocalShardState(1)
    _dispatch_cross_shard(local^)
