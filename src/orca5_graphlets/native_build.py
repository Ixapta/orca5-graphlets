"""Builds of the native engine, the CUDA unit and the sanitizer driver, all under TMPDIR."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

ENGINE_SOURCE = "orca5_simd_engine.cpp"


def _resolve_native_dir(module_file: Path | str | None = None) -> Path:
    """The checkout's native/ if there is one, else the _native/ that setup.py puts in wheels."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "_native"
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    for folder in (checkout, packaged):
        if (folder / ENGINE_SOURCE).is_file():
            return folder
    return checkout


NATIVE_DIR = _resolve_native_dir()
_WARNINGS = ("-Wall", "-Wextra", "-Wpedantic")
_SANITIZE = ("-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all", "-march=native")

_INT, _LONG, _POINTER = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p
_TILE_ARGS = (_POINTER, _INT, _INT, _INT, _POINTER, _POINTER)
TileFunction = ctypes.CFUNCTYPE(_INT, *_TILE_ARGS)


class ExecutionStatus(StrEnum):
    EXECUTED = "executed"
    COMPILED_NOT_EXECUTED = "compiled_not_executed"
    NOT_COMPILED = "not_compiled"


class EngineError(RuntimeError): ...


class EngineBuildError(EngineError): ...


class CompilerMissingError(EngineBuildError): ...


class BackendUnavailableError(EngineError):
    """CUDA cannot run here. `missing` names the absent part."""

    def __init__(self, missing: str, cuda_status: ExecutionStatus):
        super().__init__(f"backend cuda_int32 is unavailable: {missing} was not found ({cuda_status.value})")
        self.missing, self.cuda_status = missing, cuda_status


@dataclass(frozen=True, slots=True)
class BuildRecord:
    compiler_version: str
    flags: tuple[str, ...]
    source_hash: str
    warnings: str  # everything the compiler printed


@dataclass(frozen=True, slots=True)
class SanitizerReport:
    exit_status: int
    diagnostics: str  # stderr
    summary: str  # stdout
    record: BuildRecord
    leak_check: Literal["not_measured"] = "not_measured"

    @property
    def passed(self) -> bool:
        return self.exit_status == 0 and not self.diagnostics


@functools.cache
def _version(compiler: str) -> str:
    return subprocess.run((compiler, "--version"), capture_output=True, text=True, check=True).stdout.strip()


def _build(compiler: str, flags: tuple[str, ...], units: tuple[str, ...], name: str) -> tuple[Path, BuildRecord]:
    """Compile units side by side and link them, unless this content was built before."""
    sources = (*sorted(NATIVE_DIR.glob("*.hpp")), *(NATIVE_DIR / unit for unit in units))
    contents = [(path.name, path.read_bytes()) for path in sources]
    source_hash = hashlib.sha256(repr(contents).encode()).hexdigest()
    version = _version(compiler)
    key = hashlib.sha256(repr((compiler, version, flags, name, source_hash)).encode()).hexdigest()
    folder = Path(tempfile.gettempdir()) / f"ixapta-orca5-{os.getuid()}-{key[:24]}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.lstat().st_uid != os.getuid():
        raise EngineBuildError(f"build cache {folder} belongs to another user")
    target, log = folder / name, folder / "compiler.log"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as scratch:

            def start(output: str, *inputs: str) -> subprocess.Popen:
                command = (compiler, *flags, "-o", f"{scratch}/{output}", *inputs)
                return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            running = [start(f"{unit}.o", "-c", str(NATIVE_DIR / unit)) for unit in units]
            printed = "".join([process.communicate()[0] for process in running])
            if not any(process.returncode for process in running):
                printed += start(name, *(f"{scratch}/{unit}.o" for unit in units)).communicate()[0]
            if not Path(scratch, name).is_file():
                raise EngineBuildError(f"{compiler} could not build {name}:\n{printed[-4000:]}")
            log.write_text(printed)
            Path(scratch, name).replace(target)  # atomic, and last, for concurrent builders
    return target, BuildRecord(version, flags, source_hash, log.read_text())


def _host_compiler() -> str:
    found = shutil.which("g++")
    if found is None:
        raise CompilerMissingError("C++ compiler 'g++' was not found on PATH")
    return found


def build_engine(opt_level: int = 3) -> tuple[Path, BuildRecord]:
    """The CPU engine library, with every instruction set of this architecture."""
    flags = ("-std=c++20", f"-O{opt_level}", *_WARNINGS, "-fPIC", "-shared", "-pthread")
    return _build(_host_compiler(), flags, (ENGINE_SOURCE,), "orca5_simd.so")


def run_sanitizer_gate(opt_level: int = 1) -> SanitizerReport:
    """Build the standalone driver with sanitizers, and run it."""
    flags = ("-std=c++20", f"-O{opt_level}", "-g1", *_WARNINGS, *_SANITIZE, "-pthread")
    units = (ENGINE_SOURCE, "orca5_sanitizer_driver.cpp")
    driver, record = _build(_host_compiler(), flags, units, "orca5_sanitizer_driver")
    environment = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0"}
    done = subprocess.run((str(driver),), env=environment, capture_output=True, text=True, timeout=600)
    return SanitizerReport(done.returncode, done.stderr, done.stdout, record)


def load_engine() -> tuple[ctypes.CDLL, BuildRecord]:
    """The CPU engine with explicit signatures."""
    path, record = build_engine()
    library = ctypes.CDLL(str(path))
    library.orca5_compiled_isas.argtypes = library.orca5_supported_isas.argtypes = []
    library.orca5_partial_row_limit.argtypes = [_LONG]
    library.orca5_tile_counts_u32.argtypes = _TILE_ARGS
    results = (_POINTER, ctypes.POINTER(_INT))
    library.orca5_engine_count.argtypes = [_LONG, _POINTER, _POINTER, *(_INT,) * 5, TileFunction, *results]
    return library, record


def load_cuda_tiles(opt_level: int = 3) -> TileFunction:
    """Compile and load the CUDA tile kernel, or raise BackendUnavailableError."""
    compiler = shutil.which("nvcc")
    if compiler is None:
        raise BackendUnavailableError("CUDA compiler 'nvcc'", ExecutionStatus.NOT_COMPILED)
    flags = ("-std=c++20", f"-O{opt_level}", "-Xcompiler", "-fPIC", "-shared")
    path, _ = _build(compiler, flags, ("orca5_cuda_bitset.cu",), "orca5_cuda.so")
    library = ctypes.CDLL(str(path))
    if library.orca5_cuda_devices() < 1:
        raise BackendUnavailableError("CUDA device", ExecutionStatus.COMPILED_NOT_EXECUTED)
    return ctypes.cast(library.orca5_cuda_tile_counts, TileFunction)
