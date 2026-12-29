"""Exact 73-orbit counts from the native bit-parallel engine."""

import ctypes
import time
from dataclasses import dataclass

import numpy as np

from orca5_graphlets.engine_modes import ISA_CODES, BackendMode, EngineConfig, IsaMode, isas_in_mask
from orca5_graphlets.graph_csr import CsrGraph
from orca5_graphlets.native_build import (
    BuildRecord,
    EngineError,
    ExecutionStatus,
    TileFunction,
    load_cuda_tiles,
    load_engine,
)

# For the statuses -1, -2, ... of orca5_simd_engine.hpp.
_REASONS = ("degree above the int64-safe limit", "out of memory", "instruction set refused")
_REASONS += ("two independent K4 counts disagree", "no threads", "the CUDA tile kernel failed")


class InvalidCsrError(ValueError):
    """The arrays are not a sorted, symmetric CSR of a simple graph."""


class UnsupportedIsaError(EngineError): ...


class EngineRunError(EngineError): ...


@dataclass(frozen=True, slots=True)
class RunRecord:
    backend: BackendMode
    isa: IsaMode  # the one that ran, never `auto`
    threads: int
    elapsed_ns: int  # native call only
    isa_status: dict[IsaMode, ExecutionStatus]
    cuda_status: ExecutionStatus
    config: EngineConfig
    build: BuildRecord


@dataclass(frozen=True, slots=True, eq=False)
class SimdEngineResult:
    orbits: np.ndarray  # int64, C-contiguous, num_vertices x 73
    record: RunRecord


def validate_csr(graph: CsrGraph) -> None:
    """Check everything the native code relies on. Costs one sort of the arcs."""
    indptr, indices = graph.indptr, graph.indices
    for name, array, dtype in (("indptr", indptr, np.int64), ("indices", indices, np.int32)):
        good = isinstance(array, np.ndarray) and array.dtype == dtype and array.ndim == 1
        if not (good and array.flags.c_contiguous and array.flags.aligned):
            raise InvalidCsrError(f"{name} must be a contiguous one-dimensional {dtype.__name__} array")
    n = indptr.size - 1
    if not 0 <= n <= np.iinfo(np.int32).max:
        raise InvalidCsrError("indptr must hold one more entry than there are vertices")
    if indptr[0] != 0 or indptr[-1] != indices.size or (indptr[1:] < indptr[:-1]).any():
        raise InvalidCsrError("indptr must rise from 0 to the length of indices")
    if indices.size and (indices.min() < 0 or indices.max() >= n):
        raise InvalidCsrError(f"neighbour index outside 0..{n - 1}")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if (rows == indices).any():
        raise InvalidCsrError("self-loop")
    arcs = rows * n + indices
    if (arcs[1:] <= arcs[:-1]).any():
        raise InvalidCsrError("rows must be strictly increasing")
    if not np.array_equal(np.sort(indices.astype(np.int64) * n + rows), arcs):
        raise InvalidCsrError("an edge is present in one direction only")


def count_orbits_simd(graph: CsrGraph, config: EngineConfig = EngineConfig()) -> SimdEngineResult:
    """Count all 73 orbits at every vertex with exactly the requested backend and ISA."""
    validate_csr(graph)
    on_cuda = config.backend is BackendMode.CUDA_INT32
    tiles = load_cuda_tiles() if on_cuda else TileFunction()  # the latter is a null pointer
    library, build = load_engine()
    isa = IsaMode.SCALAR if config.backend is BackendMode.CPU_SCALAR else config.isa
    supported = isas_in_mask(library.orca5_supported_isas())
    if isa not in (IsaMode.AUTO, *supported):
        raise UnsupportedIsaError(f"isa {isa.value} is not executable here; supported: {', '.join(supported)}")

    n = graph.indptr.size - 1
    orbits = np.zeros((n, 73), np.int64)
    used, arrays = ctypes.c_int(), (graph.indptr.ctypes, graph.indices.ctypes)
    tuning = (config.threads, config.gallop_ratio, config.tile_bits, config.lpt_grain)
    start = time.perf_counter_ns()
    status = library.orca5_engine_count(n, *arrays, ISA_CODES[isa], *tuning, tiles, orbits.ctypes, used)
    elapsed = time.perf_counter_ns() - start
    if status:
        raise EngineRunError(_REASONS[-status - 1] if status < 0 else f"inexact division for orbit_{status}")

    (used_isa,) = isas_in_mask(1 << used.value)
    if isa not in (IsaMode.AUTO, used_isa):
        raise EngineRunError(f"isa {isa.value} was replaced by {used_isa.value}")
    compiled = isas_in_mask(library.orca5_compiled_isas())
    isa_status = dict.fromkeys(list(IsaMode)[1:], ExecutionStatus.NOT_COMPILED)
    isa_status |= dict.fromkeys(compiled, ExecutionStatus.COMPILED_NOT_EXECUTED)
    isa_status[used_isa] = ExecutionStatus.EXECUTED
    cuda = ExecutionStatus.EXECUTED if on_cuda else ExecutionStatus.NOT_COMPILED
    record = RunRecord(config.backend, used_isa, config.threads, elapsed, isa_status, cuda, config, build)
    return SimdEngineResult(orbits, record)
