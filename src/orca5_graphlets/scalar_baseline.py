"""Scalar reference baselines: the in-repo C++ program and adapters for external tools."""

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from orca5_graphlets.graph_csr import CsrGraph
from orca5_graphlets.native_build import NATIVE_DIR
from orca5_graphlets.orbit_catalog import NUM_ORBITS

SOURCES = ("orca5_scalar_baseline.cpp", "orca5_equations.hpp")
_NUMBER = re.compile(r"-?\d+(\.\d*)?(e[+-]?\d+)?", re.ASCII)

# Entry j is the external column holding orbit_j; both tools already use this numbering.
IDENTITY_COLUMNS: tuple[int, ...] = tuple(range(NUM_ORBITS))


class BaselineKind(StrEnum):
    IN_REPO_ORCA_METHOD = "in_repo_orca_method"
    EXTERNAL_ORCA = "external_orca"
    EXTERNAL_EVOKE = "external_evoke"


class BaselineError(RuntimeError):
    """Base class for baseline failures."""


class BaselineToolMissingError(BaselineError):
    """A compiler or external executable is absent."""


class BaselineRunError(BaselineError):
    """A build or run was unsuccessful."""


class BaselineFormatError(BaselineError):
    """An orbit matrix, external output or column permutation is malformed."""


@dataclass(frozen=True, slots=True, eq=False)
class ScalarBaselineResult:
    orbits: np.ndarray
    kind: BaselineKind
    elapsed_ns: int  # in-repo: counting only; external: the whole process


@dataclass(frozen=True, slots=True)
class OrbitParity:
    mismatches: int
    first_vertex: int | None
    first_orbit: int | None


def compare_orbit_parity(expected: np.ndarray, actual: np.ndarray) -> OrbitParity:
    """Cell-by-cell comparison; the first mismatch is in (vertex, orbit) order."""
    for matrix in (expected, actual):
        if matrix.shape != (len(expected), NUM_ORBITS) or matrix.dtype != np.int64:
            raise BaselineFormatError(f"unexpected matrix: {matrix.dtype} {matrix.shape}")
    cells = np.argwhere(expected != actual)
    if not len(cells):
        return OrbitParity(0, None, None)
    return OrbitParity(len(cells), int(cells[0, 0]), int(cells[0, 1]))


def _run(command: Sequence[str], timeout: float, cwd: Path | None = None) -> str:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise BaselineRunError(f"{command[0]} exited with {done.returncode}: {done.stderr[-2000:]}")
    return done.stdout


def build_scalar_library(opt_level: int = 3, compiler: str = "g++") -> Path:
    """Compile the in-repo baseline into a private content-keyed directory under TMPDIR."""
    found = shutil.which(compiler)
    if found is None:
        raise BaselineToolMissingError(f"C++ compiler {compiler!r} was not found on PATH")
    flags = ("-std=c++20", f"-O{opt_level}", "-Wall", "-Wextra", "-fPIC", "-shared")
    content = [(NATIVE_DIR / name).read_bytes() for name in SOURCES]
    digest = hashlib.sha256(repr((found, _run((found, "--version"), 60.0), flags, content)).encode())
    folder = Path(tempfile.gettempdir()) / f"ixapta-orca5-{os.getuid()}-{digest.hexdigest()[:24]}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.stat().st_uid != os.getuid():
        raise BaselineRunError(f"build cache {folder} belongs to another user")
    library = folder / "orca5_scalar.so"
    if not library.is_file():
        partial = folder / f"{os.getpid()}-{time.monotonic_ns()}.so"
        _run((found, *flags, "-o", str(partial), str(NATIVE_DIR / SOURCES[0])), 300.0)
        partial.replace(library)  # atomic for concurrent builders
    return library


def _run_in_repo(graph: CsrGraph, opt_level: int) -> ScalarBaselineResult:
    count = ctypes.CDLL(str(build_scalar_library(opt_level))).orca5_scalar_count
    count.restype = ctypes.c_int
    as_i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    as_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    count.argtypes = [ctypes.c_int64, as_i64, as_i32, as_i64, ctypes.POINTER(ctypes.c_int64)]
    orbits = np.zeros((graph.num_vertices, NUM_ORBITS), np.int64)
    elapsed = ctypes.c_int64()
    status = count(graph.num_vertices, graph.indptr, graph.indices, orbits, ctypes.byref(elapsed))
    if status:
        reason = {-1: "degree above the int64-safe limit", -2: "out of memory"}
        raise BaselineRunError(reason.get(status, f"inexact division for orbit_{status}"))
    return ScalarBaselineResult(orbits, BaselineKind.IN_REPO_ORCA_METHOD, elapsed.value)


def serialize_external_input(graph: CsrGraph) -> str:
    """The input of both external tools: an 'n m' line, then each edge once."""
    rows = [(graph.num_vertices, graph.num_edges), *graph.edge_array().tolist()]
    return "".join(f"{u} {v}\n" for u, v in rows)


def parse_external_output(text: str, num_vertices: int, columns: Sequence[int] = IDENTITY_COLUMNS) -> np.ndarray:
    """Parse one row of 73 counts per vertex and reorder columns to orbit_0..orbit_72.

    ORCA prints integers; the EVOKE wrapper prints floats from a linear solve.
    """
    if sorted(columns) != list(range(NUM_ORBITS)):
        raise BaselineFormatError(f"column permutation must rearrange 0..{NUM_ORBITS - 1}")
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if len(rows) != num_vertices or any(len(row) != NUM_ORBITS for row in rows):
        raise BaselineFormatError(f"expected {num_vertices} rows of {NUM_ORBITS} counts")
    if not all(_NUMBER.fullmatch(token) for row in rows for token in row):
        raise BaselineFormatError("output holds a non-numeric token")
    if all(token.isdigit() for row in rows for token in row):
        counts = np.array([[int(token) for token in row] for row in rows], np.int64)
    else:
        values = np.array(rows, np.float64)
        nearest = np.rint(values)
        if (np.abs(values - nearest) > 1e-2).any() or (nearest < 0).any() or (nearest >= 2.0**53).any():
            raise BaselineFormatError("output holds a value that is not an exact count")
        counts = nearest.astype(np.int64)
    return counts.reshape(num_vertices, NUM_ORBITS)[:, list(columns)]


def run_scalar_baseline(
    graph: CsrGraph,
    kind: BaselineKind = BaselineKind.IN_REPO_ORCA_METHOD,
    *,
    opt_level: int = 3,
    executable: Path | str | None = None,
    columns: Sequence[int] = IDENTITY_COLUMNS,
    timeout: float = 3600.0,
) -> ScalarBaselineResult:
    """External kinds need ORCA's binary or a built EVOKE's wrappers/orbit_counts.py."""
    kind = BaselineKind(kind)
    if kind is BaselineKind.IN_REPO_ORCA_METHOD:
        return _run_in_repo(graph, opt_level)
    if executable is None or not Path(executable).is_file():
        raise BaselineToolMissingError(f"{kind.value} executable was not found: {executable}")
    executable = Path(executable).resolve()
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "wrappers"
        work.mkdir()
        source = work / "graph.in"
        source.write_text(serialize_external_input(graph), encoding="ascii")
        if kind is BaselineKind.EXTERNAL_ORCA:
            output = work / "orbits.out"
            command = (str(executable), "node", "5", str(source), str(output))
        else:
            # The wrapper calls ../exe/count_orbit_five and writes to its cwd.
            binaries = executable.parent.parent / "exe"
            if not (binaries / "count_orbit_five").is_file():
                raise BaselineToolMissingError(f"{kind.value}: no 'count_orbit_five' in {binaries}")
            (Path(scratch) / "exe").symlink_to(binaries)
            output = work / "induced_counts_out.txt"
            command = (sys.executable, str(executable), str(source), "5", "-c")
        begin = time.monotonic_ns()
        _run(command, timeout, work)
        elapsed = time.monotonic_ns() - begin
        if not output.is_file():
            raise BaselineRunError(f"{kind.value} wrote no output file")
        orbits = parse_external_output(output.read_text(encoding="ascii"), graph.num_vertices, columns)
    return ScalarBaselineResult(orbits, kind, elapsed)
