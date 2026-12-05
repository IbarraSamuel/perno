"""GIL-releasing Python extension module and C-ABI runtime shim for Perno (`Gap 13.5`).

Build as a Python extension shared library:
    `mojo build -O2 --emit shared-lib -I .. -I . perno_py/bridge.mojo -o perno_py.so`

Design invariants:
  - Core `perno/` remains 100% free of `std.python` dependencies (Option A).
  - Every blocking Perno `Runtime` call releases the CPython GIL via
    `std.python._cpython.GILReleased` so Python threads and `asyncio` loops
    never deadlock while Perno shards execute I/O or parallel compute.
  - Exposes C-ABI `@export` entrypoints (`perno_rt_*`) usable directly from C,
    Rust, or Python `ctypes`/`cffi` without requiring CPython headers.
"""

from std.ffi import c_int
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from perno.proactor import DefaultProactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime, RuntimeConfig


# ===-----------------------------------------------------------------------===#
# C-ABI Runtime Shim (`@export` `abi("C")`)
# ===-----------------------------------------------------------------------===#


struct _CRuntimeBox(Deinitable, not Movable):
    var rt: Runtime[DefaultProactor]
    var num_p: Int
    var running: Bool

    def __init__(out self, num_p_shards: Int, num_e_workers: Int):
        var p = num_p_shards if num_p_shards > 0 else 1
        var e = num_e_workers if num_e_workers > 0 else 0
        var cfg = RuntimeConfig(
            num_p_shards=p,
            num_e_workers=e,
            enable_ecore_offload=e > 0,
        )
        self.rt = Runtime[DefaultProactor](cfg)
        self.num_p = p
        self.running = False

    def start_safe(mut self) -> Bool:
        if self.running:
            return True
        try:
            self.rt.start()
            self.running = True
            return True
        except _:
            return False

    def stop_safe(mut self):
        if self.running:
            self.running = False
            self.rt.shutdown()

    def __deinit__(deinit self):
        if self.running:
            self.rt.shutdown()


@export
def perno_rt_create(
    num_p_shards: c_int, num_e_workers: c_int
) abi("C") -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
    """Allocates and starts a Perno `Runtime` handle callable from C/Python FFI.
    """
    var p = Int(num_p_shards) if Int(num_p_shards) > 0 else 1
    var e = Int(num_e_workers) if Int(num_e_workers) > 0 else 0
    var box_alloc = alloc(Layout[_CRuntimeBox](length=1))
    var box_ptr = box_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _mk_box() {imm p, imm e} -> _CRuntimeBox:
        return _CRuntimeBox(p, e)

    box_ptr.unsafe_write(init_with=_mk_box)
    if not box_ptr[].start_safe():
        box_ptr.unsafe_deinit_pointee()
        dealloc(box_alloc^)
        return None
    _ = box_alloc^.unsafe_leak()
    return Optional(box_ptr.unsafe_bitcast[NoneType]())


@export
def perno_rt_is_ready(
    handle: Optional[MutOpaquePointer[MutUntrackedOrigin]],
) abi("C") -> c_int:
    """Returns `1` when the C-ABI Perno `Runtime` is started and ready, else `0`.
    """
    if case .some(raw) = handle:
        var box = raw.unsafe_bitcast[_CRuntimeBox]()
        return c_int(1) if box[].running else c_int(0)
    return c_int(0)


@export
def perno_rt_shard_count(
    handle: Optional[MutOpaquePointer[MutUntrackedOrigin]],
) abi("C") -> c_int:
    """Returns the number of P-core reactor shards owned by `handle`."""
    if case .some(raw) = handle:
        var box = raw.unsafe_bitcast[_CRuntimeBox]()
        return c_int(box[].num_p)
    return c_int(0)


@export
def perno_rt_destroy(
    handle: Optional[MutOpaquePointer[MutUntrackedOrigin]],
) abi("C"):
    """Shuts down and frees a C-ABI Perno `Runtime` handle created by `perno_rt_create`.
    """
    if case .some(raw) = handle:
        var box_ptr = raw.unsafe_bitcast[_CRuntimeBox]()
        box_ptr[].stop_safe()
        box_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=box_ptr,
                layout=Layout[_CRuntimeBox](length=1),
            )
        )


# ===-----------------------------------------------------------------------===#
# Python Extension Handle (`PernoRuntimeHandle` + `GILReleased`)
# ===-----------------------------------------------------------------------===#


struct PernoRuntimeHandle(Defaultable, Deinitable, Movable, Writable):
    """Python-exposed handle to a multi-shard Perno `Runtime` (`Gap 13.5`).

    Releases the CPython GIL via `GILReleased` across startup, compute dispatch,
    and shutdown so concurrent Python threads never stall or deadlock.
    """

    var _box: Optional[MutPointer[_CRuntimeBox, MutUntrackedOrigin]]

    def __init__(out self):
        self._box = None

    def __init__(out self, num_p_shards: Int, num_e_workers: Int = 0) raises:
        var handle = perno_rt_create(c_int(num_p_shards), c_int(num_e_workers))
        if case .some(raw) = handle:
            self._box = Optional(raw.unsafe_bitcast[_CRuntimeBox]())
        else:
            self._box = None
            raise Error("PernoRuntimeHandle: failed to start Perno Runtime")

    def __init__(out self, *, deinit move: Self):
        self._box = move._box

    def __deinit__(deinit self):
        if case .some(bp) = self._box:
            perno_rt_destroy(Optional(bp.unsafe_bitcast[NoneType]()))

    def write_to(self, mut writer: Some[Writer]):
        if case .some(bp) = self._box:
            writer.write(
                "PernoRuntimeHandle(shards=",
                bp[].num_p,
                ", running=",
                bp[].running,
                ")",
            )
        else:
            writer.write("PernoRuntimeHandle(closed)")

    def _compute_triangle_sum(mut self, n: Int) raises -> Int64:
        if not Bool(self._box):
            raise Error("PernoRuntimeHandle is closed")
        var bp = self._box.value()
        if not bp[].running:
            raise Error("PernoRuntimeHandle is shut down")
        var count = n if n > 0 else 0
        var total: Int64 = 0
        var tp = Pointer(to=total).unsafe_origin_cast[MutUntrackedOrigin]()

        def _sum_task(mut ctx: ComputeCtx) {imm count, imm tp}:
            var acc: Int64 = 0
            for i in range(count):
                acc += Int64(i)
            tp[] = acc

        bp[].rt.compute(_sum_task)
        return total

    @staticmethod
    def py_init(
        out self: PernoRuntimeHandle,
        args: PythonObject,
        kwargs: PythonObject,
    ) raises:
        var num_p = 1
        var num_e = 0
        if len(args) >= 1:
            num_p = Int(py=args[0])
        if len(args) >= 2:
            num_e = Int(py=args[1])
        var py = Python()
        var handle: Optional[MutOpaquePointer[MutUntrackedOrigin]]
        with GILReleased(py):
            handle = perno_rt_create(c_int(num_p), c_int(num_e))
        if case .some(raw) = handle:
            self = PernoRuntimeHandle()
            self._box = Optional(raw.unsafe_bitcast[_CRuntimeBox]())
        else:
            raise Error("PernoRuntimeHandle: failed to start Perno Runtime")

    @staticmethod
    def py_is_ready(py_self: PythonObject) raises -> PythonObject:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        if case .some(bp) = self_ptr[]._box:
            return PythonObject(bp[].running)
        return PythonObject(False)

    @staticmethod
    def py_shard_count(py_self: PythonObject) raises -> PythonObject:
        var self_ptr = py_self.downcast_value_ptr[Self]()
        if case .some(bp) = self_ptr[]._box:
            return PythonObject(bp[].num_p)
        return PythonObject(0)

    @staticmethod
    def py_run_compute_sum(
        py_self: PythonObject, n_obj: PythonObject
    ) raises -> PythonObject:
        """Runs a Perno `Runtime.compute()` task with the CPython GIL released.
        """
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var n = Int(py=n_obj)
        var py = Python()
        var result: Int64 = 0
        with GILReleased(py):
            result = self_ptr[]._compute_triangle_sum(n)
        return PythonObject(Int(result))

    @staticmethod
    def py_shutdown(py_self: PythonObject) raises -> PythonObject:
        """Shuts down the underlying Perno `Runtime` with the CPython GIL released.
        """
        var self_ptr = py_self.downcast_value_ptr[Self]()
        var box_opt = self_ptr[]._box
        self_ptr[]._box = None
        if case .some(bp) = box_opt:
            var py = Python()
            with GILReleased(py):
                perno_rt_destroy(Optional(bp.unsafe_bitcast[NoneType]()))
        return Python.none()


def perno_version() raises -> PythonObject:
    return PythonObject("0.1.0")


@export
def PyInit_perno_py() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("perno_py")
        m.def_function[perno_version]("version")
        _ = (
            m.add_type[PernoRuntimeHandle]("PernoRuntimeHandle")
            .def_py_init[PernoRuntimeHandle.py_init]()
            .def_method[PernoRuntimeHandle.py_is_ready]("is_ready")
            .def_method[PernoRuntimeHandle.py_shard_count]("shard_count")
            .def_method[PernoRuntimeHandle.py_run_compute_sum](
                "run_compute_sum"
            )
            .def_method[PernoRuntimeHandle.py_shutdown]("shutdown")
        )
        return m.finalize()
    except e:
        abort(String("failed to create perno_py module: ", e))
