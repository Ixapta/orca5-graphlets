import os
import subprocess
import sys
import tomllib
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import orca5_graphlets as orca
import orca5_graphlets.simd_engine as simd
from orca5_graphlets import (
    AdapterInputError, AddOrbitCounts73, CsrValidationMode, DirectionPolicy, IsaMode, OrbitFeatureScale,
    OrbitReturnFormat, OrcaFormatError, PyGFeatureMode, count_orbits_csr, count_orbits_igraph,
    count_orbits_networkx, count_orbits_pyg, count_orbits_scipy_csr, format_orca_output, parse_orca_input,
    run_orca_cli,
)
from orca5_graphlets.benchmark_graphs import DegreeProfile, generate_synthetic
from orca5_graphlets.engine_modes import EngineConfigError
from orca5_graphlets.graph_csr import CsrGraph, build_csr_graph

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
OPTIONAL = {"networkx", "scipy", "igraph", "torch", "torch_geometric"}
STRICT, CANONICALIZE = CsrValidationMode
REQUIRE, PROJECT = DirectionPolicy


class FakeNetworkX:
    def __init__(self, nodes, edges, directed):
        self.nodes, self.edges, self.is_directed = lambda: iter(nodes), lambda: iter(edges), lambda: directed


class FakeIgraph:
    def __init__(self, n, edges, directed):
        self.vcount, self.get_edgelist, self.is_directed = lambda: n, lambda: edges, lambda: directed


class PlainTensor:
    """Convertible to NumPy only after detach() and cpu(), and rebuilt by its constructor."""

    def __init__(self, array, stage="graph"):
        self._array, self._stage, self.shape = np.asarray(array), stage, np.shape(array)

    def __array__(self, *_args, **_kwargs):
        raise TypeError("implicit conversion")

    def detach(self):
        return type(self)(self._array, "device")

    def cpu(self):
        assert self._stage == "device"
        return type(self)(self._array, "host")

    def numpy(self):
        assert self._stage == "host"
        return self._array


class CastingTensor(PlainTensor):
    """Like PyTorch: the constructor would lose the dtype, new_tensor needs one."""

    dtype = property(lambda self: self._array.dtype)
    long = lambda self: CastingTensor(self._array.astype(np.int64))  # noqa: E731
    float = lambda self: CastingTensor(self._array.astype(np.float32))  # noqa: E731
    double = lambda self: CastingTensor(self._array.astype(np.float64))  # noqa: E731

    def __getitem__(self, key):
        return CastingTensor(self._array[key])

    def new_tensor(self, array, dtype):
        return CastingTensor(np.array(array, dtype=dtype))


WRAPPERS = {"numpy": np.asarray, "plain": PlainTensor, "casting": CastingTensor}


def unwrap(value):
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


def csr(indptr, indices, shape=None, **extra):
    n = len(indptr) - 1
    return SimpleNamespace(indptr=indptr, indices=indices, shape=shape or (n, n), **extra)


@pytest.fixture(scope="module")
def graph() -> CsrGraph:
    """Skewed degrees, and three isolated vertices at the end."""
    edges = generate_synthetic(DegreeProfile.HEAVY_TAILED_PPI, 120, 3).graph.edge_array()
    return build_csr_graph(123, edges)


@pytest.fixture(scope="module")
def expected(graph) -> np.ndarray:
    return count_orbits_csr(graph.indptr, graph.indices)


def assert_exact(graph: CsrGraph, found: np.ndarray, expected: np.ndarray) -> None:
    assert found.dtype == np.int64 and found.shape == (graph.num_vertices, 73)
    assert np.count_nonzero(found != expected) == 0
    report = orca.check_graphlet_identities(graph, found)
    assert report.graphlets_passed == 29 and report.edge_base_passed and report.local_passed


def messy(graph: CsrGraph) -> np.ndarray:
    """The same edges shuffled, half of them reversed, with repetitions and self-loops."""
    rng, edges = np.random.default_rng(1), graph.edge_array()
    edges[::2] = edges[::2, ::-1]
    return rng.permutation(np.concatenate((edges, edges[:40], edges[:40, ::-1], [[5, 5], [122, 122]])))


@pytest.mark.parametrize("pointer", [np.int64, np.int32])
def test_scipy_strict_is_zero_copy(graph, expected, pointer, monkeypatch):
    seen, validate = [], simd.validate_csr
    monkeypatch.setattr(simd, "validate_csr", lambda used: (seen.append(used), validate(used)))
    matrix = csr(graph.indptr.astype(pointer), graph.indices, format="csr")
    assert_exact(graph, count_orbits_scipy_csr(matrix, threads=2), expected)
    (used,) = seen  # the arrays whose addresses reach the engine
    assert used.indices is matrix.indices
    assert (used.indptr is matrix.indptr) == (pointer is np.int64)


def test_scipy_canonicalize(graph, expected):
    rows, columns = messy(graph).T
    by_row = np.argsort(rows, kind="stable")
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=123)))).astype(np.int32)
    spare = np.append(columns[by_row], [7, 7]).astype(np.int32)  # SciPy permits unused capacity
    matrix = csr(indptr, spare)
    assert_exact(graph, count_orbits_scipy_csr(matrix, validation=CANONICALIZE), expected)
    with pytest.raises(AdapterInputError):
        count_orbits_scipy_csr(matrix)


PTR, ADJ = np.array([0, 1, 2]), np.array([1, 0], np.int32)
BAD_CSR = [
    (csr(np.array([0, 1, 1]), ADJ[:1]), "one direction", STRICT),
    (csr(PTR, ADJ[::-1].copy()), "self-loop", STRICT),
    (csr(np.array([0, 2, 4]), np.array([1, 1, 0, 0], np.int32)), "increasing", STRICT),
    (csr(np.array([0, 2, 3, 4]), np.array([2, 1, 0, 0], np.int32)), "increasing", STRICT),
    (csr(PTR, np.array([1, 9, 0], np.int32)[::2]), "contiguous", STRICT),
    (csr(PTR, ADJ, shape=(3, 3)), "3", STRICT), (csr(PTR, ADJ, shape=(3, 3)), "3 rows", CANONICALIZE),
    (csr(np.array([0, 3, 2]), ADJ), "rise", CANONICALIZE), (csr(PTR, ADJ + 1), "outside", CANONICALIZE),
    *((bad, reason, mode) for mode in CsrValidationMode for bad, reason in (
        (csr(PTR, ADJ, shape=(2, 3)), "square"), (csr(PTR, ADJ, shape=(2,)), "square"),
        (csr(PTR, ADJ, format="csc"), "csc"), (np.eye(2), "not a CSR"),
    )),
]


@pytest.mark.parametrize(("matrix", "reason", "mode"), BAD_CSR)
def test_scipy_rejections(matrix, reason, mode):
    with pytest.raises(AdapterInputError, match=reason):
        count_orbits_scipy_csr(matrix, validation=mode)


def test_networkx(graph, expected):
    order = np.random.default_rng(2).permutation(123).tolist()
    labels = [("t", v) if v % 3 else f"node-{v}" for v in range(123)]
    nodes = [labels[v] for v in order]
    edges = [(labels[u], labels[v]) for u, v in messy(graph).tolist()]
    undirected, directed = (FakeNetworkX(nodes, edges, flag) for flag in (False, True))
    assert np.array_equal(count_orbits_networkx(undirected), expected[order])
    assert_exact(graph, count_orbits_networkx(undirected, nodelist=iter(labels)), expected)
    by_node = count_orbits_networkx(undirected, return_format=OrbitReturnFormat.NODE_DICT)
    assert list(by_node) == nodes
    assert all(np.array_equal(by_node[label], expected[v]) for v, label in enumerate(labels))
    with pytest.raises(AdapterInputError, match="directed"):
        count_orbits_networkx(directed)
    assert_exact(graph, count_orbits_networkx(directed, nodelist=labels, direction_policy=PROJECT), expected)
    del undirected.is_directed  # optional
    assert_exact(graph, count_orbits_networkx(undirected, nodelist=labels), expected)
    for nodelist in (labels[1:], labels[1:] + labels[1:2], [*labels, "absent"], [*labels[1:], []]):
        with pytest.raises(AdapterInputError):
            count_orbits_networkx(undirected, nodelist=nodelist)
    for bad in (object(), FakeNetworkX([0], [(0, 1)], False)):
        with pytest.raises(AdapterInputError):
            count_orbits_networkx(bad)
    with pytest.raises(ValueError, match="DirectionPolicy"):
        count_orbits_networkx(undirected, direction_policy="any")
    assert count_orbits_networkx(FakeNetworkX([], [], False)).shape == (0, 73)


def test_igraph(graph, expected):
    edges = [tuple(edge) for edge in messy(graph).tolist()]
    assert_exact(graph, count_orbits_igraph(FakeIgraph(123, edges, False)), expected)
    with pytest.raises(AdapterInputError, match="directed"):
        count_orbits_igraph(FakeIgraph(123, edges, True))
    assert_exact(graph, count_orbits_igraph(FakeIgraph(123, edges, True), direction_policy=PROJECT), expected)
    assert not count_orbits_igraph(FakeIgraph(4, [], False)).any()
    for bad in (object(), FakeIgraph(2, [(0, 2)], False)):
        with pytest.raises(AdapterInputError):
            count_orbits_igraph(bad)


def test_pyg(graph, expected):
    arcs = messy(graph).T
    both = np.concatenate((arcs, arcs[::-1]), axis=1)
    for wrap in (*WRAPPERS.values(), np.ndarray.tolist):
        assert_exact(graph, count_orbits_pyg(SimpleNamespace(edge_index=wrap(arcs), num_nodes=123)), expected)
    sized_by_x = SimpleNamespace(edge_index=both, num_nodes=None, x=PlainTensor(np.zeros((123, 1))))
    assert_exact(graph, count_orbits_pyg(sized_by_x, direction_policy=REQUIRE), expected)
    pair = SimpleNamespace(edge_index=[[0, 1], [1, 2]])
    assert count_orbits_pyg(pair)[:, 0].tolist() == [1, 2, 1]
    with pytest.raises(AdapterInputError, match="directed"):
        count_orbits_pyg(pair, direction_policy=REQUIRE)
    assert count_orbits_pyg(SimpleNamespace(edge_index=[[], []])).shape == (0, 73)
    for bad in (None, [[0, 1]], [[0, 1], [1]], [[0.5], [1.0]], [[0], [-1]]):
        with pytest.raises(AdapterInputError):
            count_orbits_pyg(SimpleNamespace(edge_index=bad, num_nodes=3))
    with pytest.raises(AdapterInputError):
        count_orbits_pyg(object())


@pytest.mark.parametrize(("mode", "scale", "wrap"), product(PyGFeatureMode, OrbitFeatureScale, WRAPPERS.values()))
def test_add_orbit_counts(graph, expected, mode, scale, wrap):
    wanted = {
        OrbitFeatureScale.RAW_INT64: expected,
        OrbitFeatureScale.FLOAT32: expected.astype(np.float32),
        OrbitFeatureScale.LOG1P_FLOAT32: np.log1p(expected).astype(np.float32),
    }[scale]
    x = np.random.default_rng(4).random((123, 5), np.float32)
    data = SimpleNamespace(edge_index=wrap(graph.edge_array().T), x=wrap(x), num_nodes=123)
    before, kind = data.x, type(wrap(x))
    assert AddOrbitCounts73(mode, scale, "gsn")(data) is data
    assert type(data.gsn) is type(data.x) is kind
    features, new_x = unwrap(data.gsn), unwrap(data.x)
    assert features.dtype == wanted.dtype and np.array_equal(features, wanted)
    match mode:
        case PyGFeatureMode.APPEND_TO_X:
            assert np.array_equal(new_x, np.concatenate((x, wanted), axis=1))
            assert new_x.dtype == (np.float64 if scale is OrbitFeatureScale.RAW_INT64 else np.float32)
        case PyGFeatureMode.REPLACE_X:
            assert new_x.dtype == wanted.dtype and np.array_equal(new_x, wanted)
        case PyGFeatureMode.SET_ATTR_ONLY:
            assert data.x is before


def test_add_orbit_counts_defaults(graph, expected):
    wanted = np.log1p(expected).astype(np.float32)
    data = AddOrbitCounts73()(SimpleNamespace(edge_index=PlainTensor(graph.edge_array().T), num_nodes=123))
    assert type(data.x) is type(data.orbit_counts) is PlainTensor
    assert np.array_equal(unwrap(data.x), wanted) and np.array_equal(unwrap(data.orbit_counts), wanted)
    flat = SimpleNamespace(edge_index=[[0], [1]], x=np.ones(2, np.float32))
    assert AddOrbitCounts73()(flat).x.shape == (2, 74)
    short = SimpleNamespace(edge_index=[[0], [1]], num_nodes=3, x=np.ones((2, 1)))
    with pytest.raises(AdapterInputError, match="does not fit"):
        AddOrbitCounts73()(short)
    assert not hasattr(short, "orbit_counts")
    with pytest.raises(AdapterInputError, match="directed"):
        AddOrbitCounts73(direction_policy=REQUIRE)(flat)
    with pytest.raises(EngineConfigError):
        AddOrbitCounts73(threads=0)(flat)
    with pytest.raises(ValueError, match="PyGFeatureMode"):
        AddOrbitCounts73(feature_mode="other")


def test_cli_round_trip(graph, expected, tmp_path):
    source, target = tmp_path / "in.txt", tmp_path / "out.txt"
    edges = graph.edge_array()
    source.write_text(f"123 {len(edges)}\n" + "".join(f"{v} {u}\n" for u, v in edges.tolist()))
    target.write_text("old")
    assert run_orca_cli(["node", "5", str(source), str(target)]) == 0
    text = target.read_text()
    assert text == "".join(" ".join(str(int(cell)) for cell in row) + "\n" for row in expected)
    assert text.splitlines()[-1] == " ".join(["0"] * 73)  # isolated
    assert_exact(graph, np.array([line.split(" ") for line in text.splitlines()], np.int64), expected)
    parsed = parse_orca_input(source.read_text())
    assert np.array_equal(parsed.indptr, graph.indptr) and np.array_equal(parsed.indices, graph.indices)
    for isa in (IsaMode.AUTO, *orca.detect_supported_isas()):
        target.unlink()
        assert run_orca_cli(["node", "5", str(source), str(target), "--threads", "2", "--isa", isa.value]) == 0
        assert target.read_text() == text
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    command = (sys.executable, "-B", "-m", "orca5_graphlets.orca_cli", "node", "5", source, link)
    target.write_text("old")
    subprocess.run(command, check=True, env=ENVIRONMENT, cwd=tmp_path)
    assert link.is_symlink() and target.read_text() == text
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.txt", "link.txt", "out.txt"]


BAD_TEXT = [
    ("", "line 1"), ("3\n", "line 1"), ("3 1 0\n0 1\n", "line 1"), ("\n3 1\n0 1\n", "line 1"), ("3 x\n", "line 1"),
    ("-3 0\n", "line 1"), ("3000000000 0\n", "int32"), ("3 2\n0 1\n", "declares 2"), ("3 1\n0 1\n1 2\n", "declares 1"),
    ("3 2\n0 1\n1 3\n", "line 3: node ids"), ("0 1\n0 0\n", "node ids"), ("3 1\n0 -1\n", "line 2"),
    ("3 1\n0 1.0\n", "line 2"), ("3 1\n0 1_0\n", "line 2"), ("3 1\n0 1 2\n", "two"), ("3 1\n0\n", "two"),
    ("3 2\n0 1\n1 2 0\n", "malformed"), (f"3 1\n0 {10**30}\n", "malformed"), ("3 1\n1 1\n", "self-loops"),
    ("3 2\n0 1\n1 0\n", "duplicate"), ("3 2\n0 1\n0 1\n", "duplicate"),
]


@pytest.mark.parametrize(("text", "reason"), BAD_TEXT)
def test_cli_rejects_malformed_input(text, reason, tmp_path, capsys):
    with pytest.raises(OrcaFormatError, match=reason):
        parse_orca_input(text)
    source, target = tmp_path / "in.txt", tmp_path / "out.txt"
    source.write_text(text)
    assert run_orca_cli(["node", "5", str(source), str(target)]) == 1
    assert reason in capsys.readouterr().err and not target.exists()


def test_cli_rejects_wrong_use(tmp_path, capsys):
    source, target = tmp_path / "in.txt", tmp_path / "out.txt"
    source.write_text("2 1\r\n0 1\r\n\n")
    files, absent = [str(source), str(target)], str(tmp_path / "absent" / "file")
    for arguments, status, reason in (
        (["edge", "5", *files], 2, "mode 'edge' is not supported"),
        (["node", "4", *files], 2, "size '4' is not supported"),
        (["node", "6", *files], 2, "size '6' is not supported"),
        (["node", "5", files[0]], 2, "required"), ([], 2, "required"),
        (["node", "5", *files, "--isa", "other"], 2, "--isa"), (["node", "5", *files, "--threads", "x"], 2, "int"),
        (["node", "5", *files, "--threads", "0"], 1, "threads"), (["node", "5", absent, files[1]], 1, "absent"),
        (["node", "5", files[0], absent], 1, "absent"), (["node", "5", files[0], str(tmp_path)], 1, "directory"),
    ):
        assert run_orca_cli(arguments) == status
        assert reason in capsys.readouterr().err and not target.exists()
    assert run_orca_cli(["node", "5", *files]) == 0
    assert target.read_text() == ("1" + " 0" * 72 + "\n") * 2


def test_orca_text_limits():
    assert parse_orca_input("0 0").num_vertices == 0 and format_orca_output(np.empty((0, 73), np.int64)) == ""
    assert parse_orca_input("4 0\n").degrees.tolist() == [0] * 4
    for bad in (np.zeros((2, 72), np.int64), np.zeros((2, 73)), np.full((1, 73), -1)):
        with pytest.raises(ValueError, match="matrix|negative"):
            format_orca_output(bad)


def test_package_and_metadata():
    assert set(orca.__all__) <= set(dir(orca)) and {"adapters", "orca_cli"} <= set(orca.__all__)
    script = f"import sys, orca5_graphlets; raise SystemExit(len({OPTIONAL!r} & set(sys.modules)))"
    subprocess.run((sys.executable, "-B", "-c", script), check=True, env=ENVIRONMENT)
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert manifest["project"]["license"] == "MIT" and "scripts" not in manifest["project"]
    assert not [line for line in manifest["project"].get("classifiers", []) if "License" in line]
    assert (ROOT / "LICENSE").read_text().startswith("MIT License\n")
