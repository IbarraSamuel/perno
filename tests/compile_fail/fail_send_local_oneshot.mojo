from perno.core.traits import Send, SendInt
from perno.sync.channels import local_oneshot_channel


def _send_across_shards[T: Send](var x: T):
    _ = x^


def main():
    var tx, rx = local_oneshot_channel[SendInt]()
    _ = rx^
    _send_across_shards(tx^)
