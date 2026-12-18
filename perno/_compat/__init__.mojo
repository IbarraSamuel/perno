"""Internal Mojo 1.3.0 Compatibility Shim (`perno._compat`, `Gap 13.8`).

Centralizes version-sensitive Mojo 1.3.0 compiler/stdlib bindings and tested
toolchain version metadata so toolchain upgrades touch one isolated compatibility
layer.
"""

from std.builtin.rebind import downcast, rebind_var
from std.memory import forget_deinit
from std.sys.compile import optimization_level, sanitize_address

comptime PERNO_VERSION: StaticString = "0.2.0"
comptime TESTED_MOJO_MIN_VERSION: StaticString = "1.3.0"
comptime TESTED_MOJO_SNAPSHOT: StaticString = "1.3.0"
