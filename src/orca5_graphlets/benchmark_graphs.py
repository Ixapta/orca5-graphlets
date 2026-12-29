"""Edge-list loaders, published benchmark counts, and seeded offline fixtures."""

import gzip
import math
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from orca5_graphlets.graph_csr import CsrGraph, build_csr_graph

_GZIP_MAGIC = b"\x1f\x8b"
_TAB3_COLUMNS = ("BioGRID ID Interactor A", "BioGRID ID Interactor B")


class EdgeListError(ValueError):
    """Base class for loading failures."""


class MalformedRecordError(EdgeListError):
    """A line does not match the declared format."""


class VertexRangeError(EdgeListError):
    """A vertex id is negative or not below the declared vertex count."""


class CountMismatchError(EdgeListError):
    """The file disagrees with an expected raw count."""


class EdgeListFormat(StrEnum):
    SNAP_TEXT = "snap_text"  # two whitespace-separated ids, '#' comment lines
    BIOGRID_TAB3 = "biogrid_tab3"  # tab-separated with a header line
    OGB_CSV = "ogb_csv"  # two comma-separated ids, no header


class Provenance(StrEnum):
    EDGE_LIST_FILE = "edge_list_file"
    SYNTHETIC_DEGREE_MATCHED = "synthetic_degree_matched"


@dataclass(frozen=True, slots=True, eq=False)
class LoadedGraph:
    graph: CsrGraph
    vertex_ids: np.ndarray  # vertex_ids[v] is the id used in the file for vertex v
    raw_records: int  # data records before symmetrization
    provenance: Provenance


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    name: str
    source: str
    edge_format: EdgeListFormat
    directed: bool
    num_vertices: int
    num_records: int  # as published, before symmetrization
    release: str = "fixed"


_SNAP, _OGB = EdgeListFormat.SNAP_TEXT, EdgeListFormat.OGB_CSV
BENCHMARK_REGISTRY: dict[str, BenchmarkSpec] = {
    spec.name: spec
    for spec in (
        BenchmarkSpec("com-DBLP", "SNAP", _SNAP, False, 317_080, 1_049_866),
        BenchmarkSpec("com-Amazon", "SNAP", _SNAP, False, 334_863, 925_872),
        BenchmarkSpec("soc-Epinions", "SNAP", _SNAP, True, 75_879, 508_837),
        BenchmarkSpec("snap-web-graph", "SNAP", _SNAP, True, 875_713, 5_105_039),
        BenchmarkSpec("cit-Patents", "SNAP", _SNAP, True, 3_774_768, 16_518_948),
        BenchmarkSpec("ogbn-arxiv", "OGB", _OGB, True, 169_343, 1_166_243),
        BenchmarkSpec("ogbn-proteins", "OGB", _OGB, False, 132_534, 61_859_140),
    )
}


class BiogridOrganism(StrEnum):
    HUMAN = "BioGRID-Human"
    YEAST = "BioGRID-Yeast"


def biogrid_spec(organism: BiogridOrganism, release: str, num_vertices: int, num_records: int) -> BenchmarkSpec:
    """BioGRID counts change with every release, so the caller pins both."""
    tab3 = EdgeListFormat.BIOGRID_TAB3
    return BenchmarkSpec(organism.value, "BioGRID", tab3, False, num_vertices, num_records, release)


def _lines(path: Path) -> Iterator[tuple[int, str]]:
    """Numbered non-blank lines; gzip is recognised from content."""
    with path.open("rb") as probe:
        opener = gzip.open if probe.read(2) == _GZIP_MAGIC else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                yield number, line.rstrip("\r\n")


def _fields(path: Path, edge_format: EdgeListFormat) -> Iterator[tuple[int, list[str]]]:
    """The two id fields of every data record."""
    lines = _lines(path)
    match edge_format:
        case EdgeListFormat.SNAP_TEXT:
            yield from ((number, line.split()) for number, line in lines if not line.startswith("#"))
        case EdgeListFormat.OGB_CSV:
            yield from ((number, line.split(",")) for number, line in lines)
        case EdgeListFormat.BIOGRID_TAB3:
            _, header_line = next(lines, (0, ""))
            header = header_line.split("\t")
            if any(name not in header for name in _TAB3_COLUMNS):
                raise MalformedRecordError(f"{path}: TAB3 header lacks an interactor id column")
            left, right = (header.index(name) for name in _TAB3_COLUMNS)
            for number, line in lines:
                row = line.split("\t")
                if len(row) != len(header):
                    raise MalformedRecordError(f"{path}:{number}: column count differs from header")
                yield number, [row[left], row[right]]


def load_edge_list(
    path: Path | str,
    edge_format: EdgeListFormat,
    *,
    num_vertices: int | None = None,
    expected_vertices: int | None = None,
    expected_records: int | None = None,
) -> LoadedGraph:
    """Read an edge list whose format the caller declares.

    With ``num_vertices`` ids must lie in 0..num_vertices-1 and are kept; without it,
    distinct ids are renumbered in increasing order. Expected counts are raw counts.
    """
    path = Path(path)
    edge_format = EdgeListFormat(edge_format)
    if edge_format is EdgeListFormat.OGB_CSV and num_vertices is None:
        raise VertexRangeError("OGB files omit isolated vertices, so num_vertices is required")
    flat = array("q")
    for number, fields in _fields(path, edge_format):
        ids = [field.strip() for field in fields]
        digits = [text.removeprefix("-") for text in ids]
        if len(ids) != 2 or not all(t.isascii() and t.isdigit() and len(t) <= 18 for t in digits):
            raise MalformedRecordError(f"{path}:{number}: expected two integer ids, got {fields!r:.80}")
        for value in map(int, ids):
            if value < 0 or (num_vertices is not None and value >= num_vertices):
                raise VertexRangeError(f"{path}:{number}: vertex id {value} is out of range")
            flat.append(value)
    edges = np.array(flat, np.int64).reshape(-1, 2)
    if num_vertices is None:
        vertex_ids, compact = np.unique(edges, return_inverse=True)
        edges = compact.reshape(-1, 2)
    else:
        vertex_ids = np.arange(num_vertices)
    for label, expected, actual in (
        ("records", expected_records, len(edges)),
        ("vertices", expected_vertices, vertex_ids.size),
    ):
        if expected is not None and expected != actual:
            raise CountMismatchError(f"{path}: expected {expected} raw {label}, found {actual}")
    graph = build_csr_graph(vertex_ids.size, edges)
    return LoadedGraph(graph, vertex_ids, len(edges), Provenance.EDGE_LIST_FILE)


def load_benchmark(path: Path | str, spec: BenchmarkSpec) -> LoadedGraph:
    """Load a dataset file and require its published raw counts."""
    return load_edge_list(
        path,
        spec.edge_format,
        num_vertices=spec.num_vertices if spec.edge_format is EdgeListFormat.OGB_CSV else None,
        expected_vertices=spec.num_vertices,
        expected_records=spec.num_records,
    )


class DegreeProfile(StrEnum):
    HEAVY_TAILED_PPI = "heavy_tailed_ppi"
    COMMUNITY_COAUTHORSHIP = "community_coauthorship"
    SPARSE_CITATION = "sparse_citation"
    DENSE_CORE_PROTEIN = "dense_core_protein"


# Mean background degree, its power-law exponent, then dense blocks: size, number, density.
_PROFILES = {
    DegreeProfile.HEAVY_TAILED_PPI: (8.0, 2.4, 1, 0, 0.0),
    DegreeProfile.COMMUNITY_COAUTHORSHIP: (1.5, 3.0, 8, math.inf, 0.7),
    DegreeProfile.SPARSE_CITATION: (4.0, 3.0, 1, 0, 0.0),
    DegreeProfile.DENSE_CORE_PROTEIN: (6.0, 2.6, 32, 1, 0.75),
}


@dataclass(frozen=True, slots=True, eq=False)
class SyntheticGraph:
    """An offline fixture. Never report it as a result on the dataset it resembles."""

    graph: CsrGraph
    profile: DegreeProfile
    seed: int
    target_mean_degree: float  # expectation of the sampled model
    provenance: Provenance = Provenance.SYNTHETIC_DEGREE_MATCHED


def generate_synthetic(profile: DegreeProfile, num_vertices: int, seed: int) -> SyntheticGraph:
    """Sample independent edges around a power-law degree target plus dense blocks."""
    profile = DegreeProfile(profile)
    mean_degree, exponent, block_size, blocks, density = _PROFILES[profile]
    if num_vertices < 2:
        raise ValueError("a synthetic fixture needs at least 2 vertices")
    vertex = np.arange(num_vertices)
    weight = (vertex + 2.0) ** (-1.0 / (exponent - 1.0))
    weight *= mean_degree / weight.mean()
    probability = np.minimum(np.outer(weight, weight) / weight.sum(), 1.0)
    block = vertex // block_size
    inside = (block[:, None] == block) & (block < blocks)
    probability[inside] = np.maximum(probability[inside], density)
    probability = np.triu(probability, 1)
    rng = np.random.default_rng(seed)
    edges = np.argwhere(rng.random(probability.shape) < probability)
    relabel = rng.permutation(num_vertices)  # hide the weight order from vertex ids
    graph = build_csr_graph(num_vertices, relabel[edges])
    return SyntheticGraph(graph, profile, seed, 2.0 * float(probability.sum()) / num_vertices)
