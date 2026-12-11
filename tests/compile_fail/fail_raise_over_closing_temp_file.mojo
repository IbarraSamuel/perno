from perno.core.error import IoError
from perno.io.fs import ClosingTempFile, File
from perno.io.traits import ProactorIo
from perno.proactor.sim import SimProactor


def _may_fail() raises IoError:
    raise IoError.AGAIN


def _raise_while_closing_temp_file_live() raises IoError:
    var sim = SimProactor(UInt64(1))
    var io = ProactorIo(sim)
    var tmp = ClosingTempFile(
        File.from_fd(Int32(3)), Int32(-1), String("a"), io
    )
    _may_fail()
    tmp^.cleanup()


def main() raises:
    try:
        _raise_while_closing_temp_file_live()
    except:
        pass
