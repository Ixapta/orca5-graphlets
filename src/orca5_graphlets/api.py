"""73-orbit counts for CSR arrays and edge lists."""

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import orca5_graphlets.simd_engine as simd
from orca5_graphlets.engine_modes import (
    ISA_CODES, BackendMode, EngineConfig, EngineConfigError, IsaMode, isas_in_mask,
)
from orca5_graphlets.graph_csr import CsrGraph, GraphInputError, build_csr_graph
from orca5_graphlets.native_build import EngineBuildError, load_engine

LibraryPath = Path | str | None  # None is the packaged engine
AUTO, CPU = IsaMode.AUTO, BackendMode.CPU_SIMD
_ARGUMENTS = (ctypes.c_int64, *(ctypes.c_void_p,) * 2, *(ctypes.c_int,) * 2, *(ctypes.c_void_p,) * 2)


@dataclass(frozen=True, slots=True)
class EngineInfo:
    version: str
    num_orbits: int
    max_degree: int
    compiled_isas: tuple[IsaMode, ...]
    supported_isas: tuple[IsaMode, ...]  # on this CPU


def _load(path: LibraryPath) -> ctypes.CDLL:
    try:
        library = load_engine()[0] if path is None else ctypes.CDLL(str(Path(path).resolve()))
        library.orca5_count_orbits_csr.argtypes = _ARGUMENTS
    except (OSError, AttributeError) as error:
        raise EngineBuildError(f"cannot load the engine: {error}") from error
    return library


def get_engine_info(*, library_path: LibraryPath = None) -> EngineInfo:
    library = _load(library_path)
    masks = library.orca5_compiled_isas(), library.orca5_supported_isas()
    return EngineInfo("0.1.0", 73, 80000, *map(isas_in_mask, masks))


def _as_graph(indptr: np.ndarray, indices: np.ndarray, num_vertices: int | None) -> CsrGraph:
    """The checked arrays, copied only to change a dtype."""
    for name, array in (("indptr", indptr), ("indices", indices)):
        good = isinstance(array, np.ndarray) and array.dtype in (np.int32, np.int64)
        if not (good and array.ndim == 1 and array.flags.c_contiguous):
            raise simd.InvalidCsrError(f"{name} must be a contiguous 1-D int32 or int64 array")
    if num_vertices not in (None, indptr.size - 1):
        raise simd.InvalidCsrError(f"indptr does not fit {num_vertices} vertices")
    narrow = indices.astype(np.int32, copy=False)
    if narrow is not indices and (narrow != indices).any():
        raise simd.InvalidCsrError("neighbour index outside int32")
    graph = CsrGraph(indptr.astype(np.int64, copy=False), narrow, 0, 0)
    simd.validate_csr(graph)
    return graph


def count_orbits_csr(
    indptr: np.ndarray, indices: np.ndarray, *, num_vertices: int | None = None, isa: IsaMode = AUTO,
    threads: int = 1, backend: BackendMode = CPU, library_path: LibraryPath = None,
) -> np.ndarray:
    """The (n, 73) int64 counts of a symmetric CSR with increasing rows and no self-loops."""
    EngineConfig(isa=isa, backend=backend)  # refuses invalid modes
    if type(threads) is not int or not 1 <= threads <= 64:
        raise EngineConfigError(f"threads must be an integer from 1 to 64, got {threads!r}")
    if backend is BackendMode.CUDA_INT32:
        raise EngineConfigError("cuda_int32 runs through count_orbits_simd")
    graph = _as_graph(indptr, indices, num_vertices)
    library = _load(library_path)
    isa = IsaMode.SCALAR if backend is BackendMode.CPU_SCALAR else isa
    if isa not in (AUTO, *isas_in_mask(library.orca5_supported_isas())):
        raise simd.UnsupportedIsaError(f"isa {isa.value} is not executable here")
    arrays, used = (graph.indptr.ctypes, graph.indices.ctypes), ctypes.c_int()
    orbits = np.empty((graph.num_vertices, 73), np.int64)
    settings = (ISA_CODES[isa], threads, orbits.ctypes, ctypes.byref(used))
    status = library.orca5_count_orbits_csr(graph.num_vertices, *arrays, *settings)
    if status:
        raise simd.EngineRunError(simd._REASONS[-status - 1] if status < 0 else f"inexact orbit_{status}")
    return orbits


def count_orbits_edges(
    num_vertices: int, edges: object, *, isa: IsaMode = AUTO, threads: int = 1,
    backend: BackendMode = CPU, library_path: LibraryPath = None,
) -> np.ndarray:
    """The same from (m, 2) vertex pairs, ignoring self-loops and repetitions."""
    graph = build_csr_graph(num_vertices, edges)
    return count_orbits_csr(
        graph.indptr, graph.indices, isa=isa, threads=threads, backend=backend, library_path=library_path
    )


def orbit_count(
    graph_or_edges: object, *, num_vertices: int | None = None, isa: IsaMode = AUTO, threads: int = 1,
    backend: BackendMode = CPU, library_path: LibraryPath = None,
) -> np.ndarray:
    """The same for a CsrGraph, a pair of arrays (indptr, indices), or edges with num_vertices."""
    chosen = {"isa": isa, "threads": threads, "backend": backend, "library_path": library_path}
    match graph_or_edges:
        case CsrGraph(indptr=ptr, indices=adj) | (np.ndarray(ndim=1) as ptr, np.ndarray(ndim=1) as adj):
            return count_orbits_csr(ptr, adj, num_vertices=num_vertices, **chosen)
    if num_vertices is None:
        raise GraphInputError("an edge list needs num_vertices")
    return count_orbits_edges(num_vertices, graph_or_edges, **chosen)
