"""Shared guard enforcing `PERNO_REQUIRE_ALLOC_SPY=1` across `alloc_spy` tests."""

from std.os import getenv


def assert_alloc_spy_required(spy_active: Bool) raises:
    """Raises an explicit error when `PERNO_REQUIRE_ALLOC_SPY=1` and `alloc_spy` is inactive.
    """
    if getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1" and not spy_active:
        raise Error(
            "PERNO_REQUIRE_ALLOC_SPY=1 requires alloc_spy interposition, "
            "but alloc_spy symbols are not loaded"
        )
