"""Core thread-safety marker traits (`Send`, `Sync`) with zero internal dependencies."""


trait Send(Movable):
    """Marker trait for values safe to transfer across shard threads."""

    pass


trait Sync:
    """Marker trait for values safe to share across shard threads."""

    pass
