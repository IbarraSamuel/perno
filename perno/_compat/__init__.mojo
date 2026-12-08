"""Internal Mojo Nightly Compatibility Shim (`perno._compat`, `Gap 13.8`).

Centralizes volatile Mojo nightly compiler/stdlib bindings and tested toolchain
version metadata so nightly upgrades touch one isolated compatibility layer.
"""

from std.builtin.rebind import downcast, rebind_var
from std.memory import forget_deinit
from std.sys.compile import optimization_level, sanitize_address

comptime PERNO_VERSION: StaticString = "0.1.0"
comptime TESTED_MOJO_MIN_VERSION: StaticString = "1.3.0.dev2026120718"
comptime TESTED_MOJO_SNAPSHOT: StaticString = "1.3.0.dev2026120718"
