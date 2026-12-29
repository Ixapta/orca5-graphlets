import gzip
import tempfile
from itertools import combinations, permutations
from math import comb

import numpy as np
import pytest

import orca5_graphlets.benchmark_graphs as bg
import orca5_graphlets.orbit_catalog as catalog
import orca5_graphlets.scalar_baseline as sb
from orca5_graphlets.graph_csr import CsrGraph, GraphInputError, build_csr_graph, degeneracy_order
from orca5_graphlets.identities import LocalEquation, check_graphlet_identities
from orca5_graphlets.oracle import compute_orbits_bruteforce, compute_orbits_closed_form
from orca5_graphlets.scalar_baseline import OrbitParity, compare_orbit_parity, run_scalar_baseline

EXACT = OrbitParity(0, None, None)
SNAP, TAB3, OGB = bg.EdgeListFormat
HEADER = b"#Interaction ID\tBioGRID ID Interactor A\tBioGRID ID Interactor B\n"


def random_graph(seed: int) -> CsrGraph:
    """Seeds 0..23 sweep 8 to 24 vertices and densities 1/25 to 24/25."""
    rng = np.random.default_rng(seed)
    n = 8 + seed * 7 % 17
    return build_csr_graph(n, [p for p in combinations(range(n), 2) if rng.random() < (seed + 1) / 25])


def complete(n: int, isolated: int = 0) -> CsrGraph:
    return build_csr_graph(n + isolated, list(combinations(range(n), 2)))


def assert_identities(graph: CsrGraph, orbits: np.ndarray):
    report = check_graphlet_identities(graph, orbits)
    assert report.graphlets_passed == len(report.graphlets) == 29
    assert report.edge_base_passed and report.passed
    assert report.local_failures == {equation: [] for equation in LocalEquation}


def exact_orbits(graph: CsrGraph) -> np.ndarray:
    closed = compute_orbits_closed_form(graph)
    assert closed.shape == (graph.num_vertices, 73) and closed.dtype == np.int64
    assert compare_orbit_parity(compute_orbits_bruteforce(graph), closed) == EXACT
    assert_identities(graph, closed)
    return closed


def assert_exact(graph: CsrGraph):
    assert compare_orbit_parity(exact_orbits(graph), run_scalar_baseline(graph).orbits) == EXACT


def test_catalog():
    # Pins the published numbering: tied-degree roles 47/48 and 51/52 differ in size.
    sizes = catalog.orbit_sizes()
    assert "".join(map(str, sizes)) == "2213223141212242211211412121121221511211211411112322123213122112212241235"
    assert {o for g in catalog.GRAPHLETS for o in g.orbits} == set(range(73))
    canonical = set()
    for g in catalog.GRAPHLETS:
        assert sum(sizes[o] for o in g.orbits) == g.num_vertices
        relabellings = permutations(range(g.num_vertices))
        canonical.add(min(tuple(sorted(tuple(sorted((p[u], p[v]))) for u, v in g.edges)) for p in relabellings))
    assert len(canonical) == len(catalog.GRAPHLETS) == 30


def test_all_1024_labelled_graphs():
    pairs, seen, rows, union = list(combinations(range(5), 2)), set(), [], []
    for mask in range(1024):
        graph = build_csr_graph(5, [pair for bit, pair in enumerate(pairs) if mask >> bit & 1])
        reached = {0}
        for _ in range(4):
            reached |= {int(w) for v in reached for w in graph.neighbors(v)}
        graphlet = catalog.classify_mask(mask, 5)
        assert (graphlet is not None) == (len(reached) == 5)
        seen.add(graphlet)
        rows.append(exact_orbits(graph))
        union.append(graph.edge_array() + 5 * mask)
    assert seen == {None, *range(9, 30)}
    native = run_scalar_baseline(build_csr_graph(5 * 1024, np.concatenate(union))).orbits
    assert compare_orbit_parity(np.concatenate(rows), native) == EXACT


@pytest.mark.parametrize("seed", range(24))
def test_random_graphs_and_degeneracy_order(seed: int):
    graph = random_graph(seed)
    assert_exact(graph)
    ranking = degeneracy_order(graph)
    position, vertices = ranking.position, range(graph.num_vertices)
    assert np.array_equal(ranking.order, degeneracy_order(graph).order)
    assert ranking.order[position].tolist() == list(vertices)
    assert max((position[graph.neighbors(v)] > position[v]).sum() for v in vertices) == ranking.degeneracy


@pytest.mark.parametrize("n", range(8))
def test_small_graphs_and_isolated_vertices(n: int):
    assert not compute_orbits_closed_form(complete(0, n)).any()
    for graph in (complete(0, n), complete(n), complete(n, 2)):
        assert_exact(graph)


def test_analytic_anchors():
    expected = np.zeros((9, 73), np.int64)
    expected[:, [0, 3, 14, 72]] = [comb(8, r) for r in (1, 2, 3, 4)]
    assert compare_orbit_parity(expected, compute_orbits_closed_form(complete(9))) == EXACT
    star = compute_orbits_closed_form(build_csr_graph(9, [(0, leaf) for leaf in range(1, 9)]))
    assert star[0, 23] == comb(8, 4) and (star[1:, 22] == comb(7, 3)).all()
    cycle = compute_orbits_closed_form(build_csr_graph(5, [(i, (i + 1) % 5) for i in range(5)]))
    assert (cycle[:, 34] == 1).all()
    assert degeneracy_order(complete(6)).degeneracy == 5


@pytest.mark.parametrize("orbit", range(73))
def test_single_cell_mutation_is_detected(orbit: int):
    graph = random_graph(11)
    orbits = compute_orbits_closed_form(graph)
    assert_identities(graph, orbits)
    orbits[orbit % graph.num_vertices, orbit] += 1
    report = check_graphlet_identities(graph, orbits)
    assert not report.passed
    assert (report.graphlets_passed, report.edge_base_passed) == ((28, True) if orbit else (29, False))


def test_relabelling_permutes_rows():
    graph = random_graph(9)
    perm = np.random.default_rng(5).permutation(graph.num_vertices)
    renamed = compute_orbits_closed_form(build_csr_graph(graph.num_vertices, perm[graph.edge_array()]))
    assert np.array_equal(renamed[perm], compute_orbits_closed_form(graph))


@pytest.mark.parametrize("profile", list(bg.DegreeProfile))
def test_scalar_baseline_on_synthetic_fixtures(profile: bg.DegreeProfile):
    fixture = bg.generate_synthetic(profile, 120, seed=3)
    assert fixture.provenance == "synthetic_degree_matched"
    assert abs(fixture.graph.degrees.mean() / fixture.target_mean_degree - 1) < 0.25
    closed, result = compute_orbits_closed_form(fixture.graph), run_scalar_baseline(fixture.graph)
    assert_identities(fixture.graph, closed)
    assert result.elapsed_ns > 0
    assert compare_orbit_parity(closed, result.orbits) == EXACT
    result.orbits[77, 41] += 1
    assert compare_orbit_parity(closed, result.orbits) == OrbitParity(1, 77, 41)


@pytest.mark.parametrize("encode", [bytes, gzip.compress])
@pytest.mark.parametrize(
    ("edge_format", "text", "num_vertices", "ids"),
    [
        (SNAP, b"# Nodes: 3\n10\t20\n20\t10\n20 30\n30 30\n", None, [10, 20, 30]),
        (TAB3, HEADER + b"1\t10\t20\n2\t20\t10\n3\t20\t30\n4\t30\t30\n", None, [10, 20, 30]),
        (OGB, b"0,1\n1,0\n1,2\n2,2\n", 4, [0, 1, 2, 3]),
    ],
)
def test_loaders(tmp_path, encode, edge_format, text, num_vertices, ids):
    path = tmp_path / "edges"
    path.write_bytes(encode(text))
    loaded = bg.load_edge_list(path, edge_format, num_vertices=num_vertices, expected_records=4)
    assert loaded.vertex_ids.tolist() == ids
    assert loaded.graph.edge_array().tolist() == [[0, 1], [1, 2]]
    assert (loaded.graph.self_loops_removed, loaded.graph.duplicates_removed) == (1, 1)


@pytest.mark.parametrize(
    ("edge_format", "text", "options", "error"),
    [
        (SNAP, b"1 2 3\n", {}, bg.MalformedRecordError),
        (OGB, b"1;2\n", {"num_vertices": 3}, bg.MalformedRecordError),
        (TAB3, b"a\tb\n1\t2\n", {}, bg.MalformedRecordError),
        (TAB3, HEADER + b"1\t10\n", {}, bg.MalformedRecordError),
        (SNAP, b"-1 2\n", {}, bg.VertexRangeError),
        (OGB, b"0,3\n", {"num_vertices": 3}, bg.VertexRangeError),
        (SNAP, b"1 2\n", {"expected_records": 2}, bg.CountMismatchError),
        (SNAP, b"1 2\n", {"expected_vertices": 3}, bg.CountMismatchError),
    ],
)
def test_loader_errors(tmp_path, edge_format, text, options, error):
    path = tmp_path / "edges"
    path.write_bytes(text)
    with pytest.raises(error):
        bg.load_edge_list(path, edge_format, **options)


def test_registry_counts_are_enforced(tmp_path):
    (tmp_path / "edges").write_text("0,1\n")
    with pytest.raises(bg.CountMismatchError):
        bg.load_benchmark(tmp_path / "edges", bg.BENCHMARK_REGISTRY["ogbn-arxiv"])
    with pytest.raises(GraphInputError):
        build_csr_graph(2, [(0, 2)])


def test_external_adapters_on_constructed_text():
    assert sb.serialize_external_input(build_csr_graph(3, [(2, 1), (0, 1)])) == "3 2\n0 1\n1 2\n"
    counts = np.arange(2 * 73).reshape(2, 73)
    integers = "\n".join(" ".join(map(str, row)) for row in counts)
    floats = "\n".join(" ".join(map(str, row)) for row in counts + 1e-6)
    columns = np.random.default_rng(1).permutation(73).tolist()
    for text in (integers, floats):
        assert np.array_equal(sb.parse_external_output(text, 2), counts)
        assert np.array_equal(sb.parse_external_output(text, 2, columns), counts[:, columns])
    for text in (integers + " 1", "0.5 " * 73, "nan " * 73, "-1 " * 73):
        with pytest.raises(sb.BaselineFormatError):
            sb.parse_external_output(text, len(text.splitlines()))
    with pytest.raises(sb.BaselineFormatError):
        sb.parse_external_output(integers, 2, [0] * 73)


@pytest.mark.parametrize("kind", [sb.BaselineKind.EXTERNAL_ORCA, sb.BaselineKind.EXTERNAL_EVOKE])
def test_missing_tools_are_named(tmp_path, kind):
    assert sb.build_scalar_library().is_relative_to(tempfile.gettempdir())
    with pytest.raises(sb.BaselineToolMissingError, match="absent-compiler"):
        sb.build_scalar_library(compiler="absent-compiler")
    for executable in (None, tmp_path / "absent-tool"):
        with pytest.raises(sb.BaselineToolMissingError, match=kind.value):
            run_scalar_baseline(complete(3), kind, executable=executable)
