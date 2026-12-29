import shutil
import tempfile
from itertools import combinations, product
from math import comb

import numpy as np
import pytest

import orca5_graphlets.engine_modes as modes
import orca5_graphlets.native_build as native
from orca5_graphlets.benchmark_graphs import DegreeProfile, generate_synthetic
from orca5_graphlets.engine_modes import BackendMode, EngineConfig, IsaMode, detect_supported_isas
from orca5_graphlets.graph_csr import CsrGraph, build_csr_graph
from orca5_graphlets.identities import check_graphlet_identities
from orca5_graphlets.native_build import build_engine, run_sanitizer_gate
from orca5_graphlets.oracle import compute_orbits_bruteforce, compute_orbits_closed_form
from orca5_graphlets.scalar_baseline import OrbitParity, compare_orbit_parity, run_scalar_baseline
from orca5_graphlets.simd_engine import InvalidCsrError, UnsupportedIsaError, count_orbits_simd

EXECUTED, COMPILED, NOT_COMPILED = native.ExecutionStatus
PATH = build_csr_graph(3, [(0, 1), (1, 2)])


def check(graph: CsrGraph, expected: np.ndarray, **settings) -> bytes:
    result = count_orbits_simd(graph, EngineConfig(**settings))
    orbits, record = result.orbits, result.record
    assert orbits.flags.c_contiguous and orbits.dtype == np.int64
    assert compare_orbit_parity(expected, orbits) == OrbitParity(0, None, None)
    found = check_graphlet_identities(graph, orbits)
    assert found.graphlets_passed == 29 and found.edge_base_passed and found.local_passed
    assert record.backend is record.config.backend and record.threads == record.config.threads
    assert record.isa is settings.get("isa", record.isa) and record.isa_status[record.isa] is EXECUTED
    assert list(record.isa_status.values()).count(EXECUTED) == 1 and record.cuda_status is NOT_COMPILED
    return orbits.tobytes()


def check_all_modes(graph: CsrGraph, expected: np.ndarray, **settings) -> set[bytes]:
    runs = {check(graph, expected, isa=isa, **settings) for isa in detect_supported_isas()}
    return runs | {check(graph, expected, backend=BackendMode.CPU_SCALAR, **settings)}


def test_build_record(monkeypatch):
    library, record = build_engine()
    assert library.is_relative_to(tempfile.gettempdir()) and (library, record) == build_engine(opt_level=3)
    assert {"-std=c++20", "-Wall", "-Wextra"} <= set(record.flags) and record.warnings == ""
    assert "g++" in record.compiler_version and len(record.source_hash) == 64
    monkeypatch.setenv("PATH", "")
    with pytest.raises(native.CompilerMissingError):
        build_engine()


def test_sanitizer_gate():
    report = run_sanitizer_gate()
    assert (report.exit_status, report.diagnostics, report.record.warnings) == (0, "", "")
    assert report.passed and report.summary.endswith("failures 0\n")
    assert {"-fsanitize=address,undefined", "-fno-omit-frame-pointer"} <= set(report.record.flags)
    assert report.leak_check == "not_measured"


def test_isa_selection_is_explicit():
    supported, record = detect_supported_isas(), count_orbits_simd(PATH).record
    assert supported[0] is IsaMode.SCALAR and record.isa is supported[-1]
    others = set(IsaMode) - {IsaMode.AUTO, *supported}
    assert others
    for isa in others:
        assert record.isa_status[isa] in (COMPILED, NOT_COMPILED)
        with pytest.raises(UnsupportedIsaError, match=isa.value):
            count_orbits_simd(PATH, EngineConfig(isa=isa))


@pytest.mark.parametrize("seed", range(12))
def test_bruteforce_parity(seed: int):
    rng, n = np.random.default_rng(seed), 7 + seed
    graph = build_csr_graph(n, [p for p in combinations(range(n), 2) if rng.random() < (seed + 1) / 13])
    check_all_modes(graph, compute_orbits_bruteforce(graph))


def test_every_labelled_five_vertex_graph():
    pairs = np.array(list(combinations(range(5), 2)))
    owner, kept = np.nonzero(np.arange(1024)[:, None] >> np.arange(10) & 1)
    edges = pairs[kept] + 5 * owner[:, None]
    parts = [build_csr_graph(320, edges[owner // 64 == i] - 320 * i) for i in range(16)]
    closed = np.concatenate([compute_orbits_closed_form(part) for part in parts])
    check_all_modes(build_csr_graph(5120, edges), closed)
    check_all_modes(build_csr_graph(0, []), np.zeros((0, 73), np.int64))


@pytest.mark.parametrize("profile", DegreeProfile)
def test_synthetic_parity(profile: DegreeProfile):
    small, large = (generate_synthetic(profile, n, 3).graph for n in (240, 2048))
    closed, baseline = compute_orbits_closed_form(small), run_scalar_baseline(large).orbits
    assert len(set.union(*(check_all_modes(large, baseline, threads=t) for t in (1, 2, 4, 8)))) == 1
    for ratio, bits, grain in product(modes.RANGES["gallop_ratio"], modes.TILE_BITS, modes.RANGES["lpt_grain"]):
        check_all_modes(small, closed, threads=2, gallop_ratio=ratio, tile_bits=bits, lpt_grain=grain)


def test_later_neighbourhood_above_256():
    pairs = list(combinations(range(260), 2))
    clique, analytic = build_csr_graph(260, pairs), np.zeros((260, 73), np.int64)
    analytic[:, [0, 3, 14, 72]] = [comb(259, k) for k in (1, 2, 3, 4)]
    for isa in detect_supported_isas():
        check(clique, analytic, threads=8, isa=isa)
    # Without a perfect matching: 130 pairs, of which p exclude the root.
    joined, p = build_csr_graph(260, [(u, v) for u, v in pairs if v - u != 130]), 129
    analytic[:, [0, 1, 2, 3, 8]] = [2 * p, 2 * p, p, 4 * comb(p, 2), p]
    analytic[:, [12, 13, 14, 68, 69]] = [4 * comb(p, 2), 2 * p * (p - 1), 8 * comb(p, 3), 2 * p * (p - 1), comb(p, 2)]
    analytic[:, [70, 71, 72]] = [8 * comb(p, 3), 4 * p * comb(p - 1, 2), 16 * comb(p, 4)]
    for bits in modes.TILE_BITS[:2]:  # the clique used 256
        check(joined, analytic, threads=8, tile_bits=bits)


def test_tile_kernel_at_32_bits():
    library, _ = native.load_engine()
    for row_bits in (32, 256, 4096, 80000):
        limit = library.orca5_partial_row_limit(row_bits)
        assert limit * row_bits <= 2**31 - 1 < (limit + 1) * row_bits
    n, words = 70, 8
    adjacency = np.pad(~np.eye(n, dtype=bool), ((0, 0), (0, 32 * words - n)))
    bits, bound = np.packbits(adjacency, axis=1, bitorder="little"), library.orca5_partial_row_limit(32 * words)
    for limit, status in ((0, 1), (bound + 1, 1), (1, 0), (7, 0), (bound, 0)):
        k4, k5 = np.zeros((2, n), np.int64)
        assert library.orca5_tile_counts_u32(bits.ctypes, n, words, limit, k4.ctypes, k5.ctypes) == status
        assert (k4 == 2 * comb(n - 1, 2) * (1 - status)).all() and (k5 == 3 * comb(n - 1, 3) * (1 - status)).all()


def test_cuda_never_falls_back(monkeypatch, tmp_path):
    config, compiler = EngineConfig(backend=BackendMode.CUDA_INT32), shutil.which("g++")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(native.BackendUnavailableError, match="nvcc") as missing:
        count_orbits_simd(PATH, config)
    assert missing.value.cuda_status is NOT_COMPILED
    # A stand-in compiler whose library reports that the host has no device.
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(f"""#!/bin/sh
[ "$1" = --version ] && exec echo stand-in
while [ "$1" != -o ]; do shift; done
echo 'extern "C" int orca5_cuda_devices() {{ return 0; }}' | {compiler} -shared -fPIC -x c++ -o "$2" -
""")
    nvcc.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    with pytest.raises(native.BackendUnavailableError, match="CUDA device") as missing:
        count_orbits_simd(PATH, config)
    assert missing.value.cuda_status is COMPILED


INVALID = [
    ([0, 1, 2], np.array([1, 0]), "int32"),
    ([0, 2, 3, 4], [2, 1, 0, 0], "increasing"),
    ([0, 1, 1], [1], "one direction"),
    ([0, 1, 2], [2, 0], "outside"),
    ([0, 1, 2], [-1, 0], "outside"),
    ([0, 1, 1], [0], "self-loop"),
    ([0, 3, 2], [1, 0], "rise"),
    ([], [], "one more"),
    (np.array([0, 1, 2], np.int32), [1, 0], "int64"),
]


@pytest.mark.parametrize(("indptr", "indices", "reason"), INVALID)
def test_invalid_csr_is_rejected_before_native_code(monkeypatch, indptr, indices, reason):
    monkeypatch.setenv("PATH", "")  # any native call would fail differently
    arrays = [np.array(a, getattr(a, "dtype", t)) for a, t in ((indptr, np.int64), (indices, np.int32))]
    with pytest.raises(InvalidCsrError, match=reason):
        count_orbits_simd(CsrGraph(*arrays, 0, 0))


def test_config_ranges():
    ranges = {"threads": (0, 65, True), "gallop_ratio": (0, 1025), "lpt_grain": (0, 4097), "tile_bits": (512,)}
    bad = [{name: value} for name, values in ranges.items() for value in values]
    bad += [{"isa": "avx2"}, {"backend": "cpu"}, {"backend": BackendMode.CPU_SCALAR, "isa": IsaMode.AVX2}]
    for settings in bad:
        with pytest.raises(modes.EngineConfigError):
            EngineConfig(**settings)
    assert [EngineConfig(threads=count).threads for count in (1, 16, 64)] == [1, 16, 64]
