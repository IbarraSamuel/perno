from perno.core.error import IoError
from perno.io.fs import ClosingTempFile, File
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _drop_closing_temp_file_without_with() raises IoError:
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var tmp = ClosingTempFile(
        File.from_fd(Int32(3)), Int32(-1), String("a"), io
    )


def main() raises:
    try:
        _drop_closing_temp_file_without_with()
    except:
        pass
