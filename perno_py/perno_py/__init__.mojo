"""Option A isolated Python & C-ABI embedding bridge for Perno (`Gap 13.5`).

Zero Python dependencies exist in core `perno/`; this standalone package builds
a CPython extension module (`PyInit_perno_py`) using Mojo's `PythonModuleBuilder`
and `GILReleased`, plus `@export` C-ABI runtime shims (`perno_rt_create`,
`perno_rt_is_ready`, `perno_rt_shard_count`, `perno_rt_destroy`).
"""

from perno_py.bridge import (
    PernoRuntimeHandle,
    PyInit_perno_py,
    perno_rt_create,
    perno_rt_destroy,
    perno_rt_is_ready,
    perno_rt_shard_count,
)
