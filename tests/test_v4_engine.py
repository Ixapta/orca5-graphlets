import subprocess
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

import orca5_graphlets as orca
from orca5_graphlets import BackendMode, IsaMode, build_engine, check_graphlet_identities
from orca5_graphlets import compute_orbits_bruteforce, compute_orbits_closed_form
from orca5_graphlets.benchmark_graphs import DegreeProfile, generate_synthetic
from orca5_graphlets.engine_modes import EngineConfigError
from orca5_graphlets.graph_csr import CsrGraph, GraphInputError, build_csr_graph
from orca5_graphlets.native_build import EngineBuildError
from orca5_graphlets.simd_engine import InvalidCsrError, UnsupportedIsaError

ANCHORS = [(0, []), (4, []), (7, [(0, v) for v in range(1, 7)]), (7, list(combinations(range(7), 2)))]
ANCHORS += [(5, [(v, (v + 1) % 5) for v in range(5)])]
PTR, ADJ = np.array([0, 1, 2]), np.array([1, 0])
INVALID = [
    (PTR / 1, ADJ, "contiguous"), (PTR, np.array([1, 9, 0])[::2], "contiguous"), (PTR[:0], ADJ, "one more"),
    (PTR, [2, 0], "outside"), (PTR, [2**32 + 1, 0], "outside"), (PTR, [0, 1], "loop"), ([0, 1, 1], [1], "one dir"),
    ([0, 2, 3, 4], [2, 1, 0, 0], "increasing"), ([0, 2, 4], [1, 1, 0, 0], "increasing"),
]


@pytest.fixture(scope="session")
def cmake_library(tmp_path_factory):
    source, build = Path(__file__).parents[1], tmp_path_factory.mktemp("cmake")
    subprocess.run(("cmake", "-S", source, "-B", build), check=True, capture_output=True)
    command = ("cmake", "--build", build, "--verbose")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        assert build_engine()[1].warnings == ""  # compiled meanwhile
        log = process.communicate()[0]
    assert process.returncode == 0 and "warning" not in log and " -m" not in log
    assert "CMAKE_BUILD_TYPE:STRING=Release" in (build / "CMakeCache.txt").read_text()
    return build / "liborca5_simd.so"


def count(graph: CsrGraph) -> np.ndarray:
    """The counts, the same whichever way they are asked for."""
    n, ptr, adj, edges = graph.num_vertices, graph.indptr, graph.indices, graph.edge_array()
    orbits = orca.count_orbits_csr(ptr, adj)
    assert orbits.shape == (n, 73) and orbits.dtype == np.int64 and orbits.flags.c_contiguous
    modes = product((1, 2, 4), orca.get_engine_info().supported_isas)
    runs = [orca.count_orbits_csr(ptr, adj, threads=threads, isa=isa) for threads, isa in modes]
    runs += [orca.count_orbits_csr(ptr.astype(kind), adj.astype(kind)) for kind in (np.int32, np.int64)]
    runs += [orca.orbit_count(graph), orca.orbit_count((ptr, adj)), orca.orbit_count(edges, num_vertices=n)]
    runs += [orca.count_orbits_edges(n, edges, backend=BackendMode.CPU_SCALAR), orca.count_orbits_simd(graph).orbits]
    assert {run.tobytes() for run in runs} == {orbits.tobytes()}
    found = check_graphlet_identities(graph, orbits)
    assert found.graphlets_passed == 29 and found.edge_base_passed and found.local_passed
    return orbits


def test_cmake_library(cmake_library, tmp_path):
    assert orca.get_engine_info(library_path=cmake_library) == orca.get_engine_info()
    for profile in DegreeProfile:
        graph = generate_synthetic(profile, 1000, 7).graph
        found = orca.count_orbits_csr(graph.indptr, graph.indices, threads=2, library_path=str(cmake_library))
        assert np.array_equal(found, count(graph))
    with pytest.raises(EngineBuildError):
        orca.get_engine_info(library_path=tmp_path / "absent.so")


def test_oracle_parity():
    graphs = [build_csr_graph(*anchor) for anchor in ANCHORS]
    for seed in range(8):
        kept = np.random.default_rng(seed).random(66) < (seed + 1) / 9
        graphs.append(build_csr_graph(12, np.array(list(combinations(range(12), 2)))[kept]))
    for graph in graphs:
        assert np.array_equal(count(graph), compute_orbits_bruteforce(graph))
    for graph in graphs + [generate_synthetic(profile, 160, 5).graph for profile in DegreeProfile]:
        assert np.array_equal(count(graph), compute_orbits_closed_form(graph))


@pytest.mark.parametrize(("indptr", "indices", "reason"), INVALID)
def test_invalid_csr(indptr, indices, reason):
    with pytest.raises(InvalidCsrError, match=reason):  # before any loading
        orca.count_orbits_csr(np.asarray(indptr), np.asarray(indices), library_path="absent.so")


def test_invalid_settings():
    info = orca.get_engine_info()
    assert (info.version, info.num_orbits, info.max_degree) == (orca.__version__, 73, 80000)
    assert set(info.supported_isas) <= set(info.compiled_isas)
    orca.count_orbits_csr(PTR, ADJ, threads=64)
    for bad in ({"threads": 0}, {"threads": 65}, {"isa": "avx2"}, {"backend": BackendMode.CUDA_INT32}):
        with pytest.raises(EngineConfigError):
            orca.count_orbits_csr(PTR, ADJ, **bad)
    for isa in set(IsaMode) - {IsaMode.AUTO, *info.supported_isas}:
        with pytest.raises(UnsupportedIsaError):
            orca.orbit_count((PTR, ADJ), isa=isa)
    with pytest.raises(InvalidCsrError):
        orca.orbit_count((PTR, ADJ), num_vertices=3)
    with pytest.raises(GraphInputError):
        orca.orbit_count([(0, 1)])
