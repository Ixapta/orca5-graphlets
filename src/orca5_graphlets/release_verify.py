"""Offline release verification and reproducible five-node orbit benchmarks."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from orca5_graphlets.adapters import (
    AddOrbitCounts73, OrbitFeatureScale, count_orbits_igraph, count_orbits_networkx, count_orbits_scipy_csr,
)
from orca5_graphlets.api import orbit_count
from orca5_graphlets.benchmark_graphs import (
    DegreeProfile, EdgeListFormat, Provenance, generate_synthetic, load_edge_list,
)
from orca5_graphlets.engine_modes import EngineConfig, IsaMode, detect_supported_isas
from orca5_graphlets.graph_csr import CsrGraph, build_csr_graph
from orca5_graphlets.identities import check_graphlet_identities
from orca5_graphlets.oracle import compute_orbits_closed_form
from orca5_graphlets.orca_cli import format_orca_output, parse_orca_input, run_orca_cli
from orca5_graphlets.scalar_baseline import (
    BaselineKind, compare_orbit_parity, parse_external_output, run_scalar_baseline, serialize_external_input,
)
from orca5_graphlets.simd_engine import count_orbits_simd

_OPT_LEVEL = 3  # Both native builders use g++; the packaged engine uses level 3 by default.
_SEED = 73


class RegressionSuiteMode(StrEnum):
    FAST_GATE = "fast_gate"
    FULL_SUITE = "full_suite"


class ReproMode(StrEnum):
    OFFLINE_SYNTHETIC = "offline_synthetic"
    REAL_DATASET = "real_dataset"


@dataclass(frozen=True, slots=True)
class RegressionCheckRow:
    name: str
    reference: str
    num_vertices: int
    num_edges: int
    mismatches: int
    graphlets_passed: int
    edge_base_passed: bool
    local_passed: bool
    sha256: str
    threaded_sha256: str
    forced_isa_sha256: tuple[tuple[IsaMode, str], ...]

    @property
    def bit_exact(self) -> bool:
        return all(digest == self.sha256 for digest in (
            self.threaded_sha256, *(digest for _, digest in self.forced_isa_sha256),
        ))

    def to_dict(self) -> dict:
        return {**asdict(self), "bit_exact": self.bit_exact, "forced_isa_sha256": dict(self.forced_isa_sha256)}


@dataclass(frozen=True, slots=True)
class RegressionGateReport:
    mode: RegressionSuiteMode
    threads: int
    rows: tuple[RegressionCheckRow, ...]
    mismatches: int
    graphlets_passed: int
    bit_exact: bool
    adapter_mismatches: int
    orca_cli_passed: bool
    engine_median_ms: float
    scalar_median_ms: float
    speedup_vs_scalar: float
    min_speedup_vs_scalar: float
    passed: bool

    def to_dict(self) -> dict:
        return {**asdict(self), "rows": [row.to_dict() for row in self.rows]}


@dataclass(frozen=True, slots=True)
class ReproGraphRow:
    name: str
    provenance: Provenance
    num_vertices: int
    num_edges: int
    graphlets_passed: int
    edge_base_passed: bool
    local_passed: bool
    sha256: str
    mismatches: int
    executed_isa: IsaMode
    engine_1t_ms: float
    engine_threads_ms: float
    scalar_ms: float
    speedup_1t_vs_scalar: float
    speedup_threads_vs_scalar: float
    orca_status: str
    orca_ms: float | None
    speedup_threads_vs_orca: float | None
    evoke_status: str
    evoke_ms: float | None
    speedup_threads_vs_evoke: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReproBenchmarkReport:
    mode: ReproMode
    threads: int
    repetitions: int
    rows: tuple[ReproGraphRow, ...]
    passed: bool

    def to_dict(self) -> dict:
        return {**asdict(self), "rows": [row.to_dict() for row in self.rows]}


def _digest(orbits: np.ndarray) -> str:
    return sha256(orbits.astype("<i8", copy=False).tobytes(order="C")).hexdigest()


def _mismatches(expected: np.ndarray, actual: np.ndarray) -> int:
    return compare_orbit_parity(expected, actual).mismatches


def _measure(
    graph: CsrGraph, configs: tuple[EngineConfig, ...], repetitions: int, expected: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[float, ...], int, IsaMode]:
    """Warm each native counter, then alternate call order and check every result."""
    def scalar():
        result = run_scalar_baseline(graph, opt_level=_OPT_LEVEL)
        return result.orbits, result.elapsed_ns, IsaMode.SCALAR

    def engine(config):
        result = count_orbits_simd(graph, config)
        return result.orbits, result.record.elapsed_ns, result.record.isa

    counters = (scalar, *(partial(engine, config) for config in configs))
    samples = [[] for _ in counters]
    order = tuple(range(len(counters)))
    mismatches = 0
    used = IsaMode.SCALAR
    for step in range(repetitions + 1):
        for index in order if step % 2 == 0 else order[::-1]:
            orbits, elapsed, isa = counters[index]()
            if expected is None:
                expected = orbits
            mismatches += _mismatches(expected, orbits)
            if step:
                samples[index].append(max(elapsed, 1))
            if index == len(configs):
                measured, used = orbits, isa
    return measured, tuple(median(times) / 1e6 for times in samples), mismatches, used


def _synthetic(size: int = 512, seed: int = _SEED):
    return tuple(generate_synthetic(profile, size, seed) for profile in (
        DegreeProfile.DENSE_CORE_PROTEIN, DegreeProfile.HEAVY_TAILED_PPI,
    ))


def _adapter_parity(graph: CsrGraph, expected: np.ndarray) -> tuple[int, bool]:
    n, edges = graph.num_vertices, graph.edge_array()
    def undirected():
        return False

    fixtures = (
        (count_orbits_scipy_csr, SimpleNamespace(
            shape=(n, n), format="csr", indptr=graph.indptr, indices=graph.indices,
        )),
        (count_orbits_networkx, SimpleNamespace(nodes=lambda: range(n), edges=edges.tolist,
                                                is_directed=undirected)),
        (count_orbits_igraph, SimpleNamespace(vcount=lambda: n, get_edgelist=edges.tolist,
                                             is_directed=undirected)),
    )
    mismatches = sum(_mismatches(expected, count(data)) for count, data in fixtures)
    data = SimpleNamespace(num_nodes=n, edge_index=edges.T)
    transformed = AddOrbitCounts73(scale=OrbitFeatureScale.RAW_INT64)(data)
    mismatches += _mismatches(expected, transformed.orbit_counts)
    mismatches += _mismatches(expected, transformed.x)

    source = serialize_external_input(graph)
    parsed = parse_orca_input(source)
    same_graph = (
        np.array_equal(graph.indptr, parsed.indptr)
        and np.array_equal(graph.indices, parsed.indices)
    )
    with TemporaryDirectory() as scratch:
        input_path, output_path = Path(scratch, "graph.in"), Path(scratch, "orbits.out")
        input_path.write_text(source, encoding="ascii")
        status = run_orca_cli(["node", "5", str(input_path), str(output_path)])
        same_output = False
        if status == 0:
            output = output_path.read_text(encoding="ascii")
            same_output = (
                _mismatches(expected, parse_external_output(output, n)) == 0
                and output == format_orca_output(expected)
            )
    return mismatches, same_graph and same_output


def verify_package_regression(
    mode: RegressionSuiteMode = RegressionSuiteMode.FAST_GATE,
    *,
    threads: int = 2,
    min_speedup_vs_scalar: float = 1.5,
    engine_fn: Callable[..., np.ndarray] | None = None,
) -> RegressionGateReport:
    """Gate correctness and compute speed. An injected counter takes orbit_count's arguments."""
    mode = RegressionSuiteMode(mode)
    threaded = EngineConfig(threads=threads)
    if not (isfinite(min_speedup_vs_scalar) and min_speedup_vs_scalar > 0):
        raise ValueError("min_speedup_vs_scalar must be finite and positive")

    count = orbit_count if engine_fn is None else engine_fn
    small = build_csr_graph(8, [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (3, 6), (5, 6)])
    small_expected = compute_orbits_closed_form(small)
    fixtures = [("triangle_and_cycle", small, "closed_form", small_expected)]
    for fixture in _synthetic():
        graph = fixture.graph
        fixtures.append((fixture.profile.value, graph, "compiled_scalar", run_scalar_baseline(graph).orbits))
    if mode is RegressionSuiteMode.FULL_SUITE:
        for fixture in _synthetic(768, _SEED + 1):
            graph = fixture.graph
            fixtures.append((
                f"{fixture.profile.value}_expanded", graph, "compiled_scalar", run_scalar_baseline(graph).orbits,
            ))

    supported = detect_supported_isas()
    rows = []
    for name, graph, reference, expected in fixtures:
        single = count(graph, threads=1, isa=IsaMode.AUTO)
        parallel = count(graph, threads=threads, isa=IsaMode.AUTO)
        mismatches = _mismatches(expected, single) + _mismatches(expected, parallel)
        forced = []
        for isa in supported:
            matrix = count(graph, threads=1, isa=isa)
            mismatches += _mismatches(expected, matrix)
            forced.append((isa, _digest(matrix)))
        # Negative counts are invalid even if all executions agree on them.
        identity = check_graphlet_identities(graph, single) if np.all(single >= 0) else None
        rows.append(RegressionCheckRow(
            name, reference, graph.num_vertices, graph.num_edges, mismatches,
            identity.graphlets_passed if identity else 0,
            identity is not None and identity.edge_base_passed,
            identity is not None and identity.local_passed,
            _digest(single), _digest(parallel), tuple(forced),
        ))

    adapter_mismatches, cli_passed = _adapter_parity(small, small_expected)
    _, dense, _, dense_expected = fixtures[1]
    repetitions = 3 if mode is RegressionSuiteMode.FAST_GATE else 7
    _, (scalar_ms, engine_ms), timing_mismatches, _ = _measure(dense, (threaded,), repetitions, dense_expected)
    mismatches = sum(row.mismatches for row in rows) + adapter_mismatches + timing_mismatches
    graphlets = min(row.graphlets_passed for row in rows)
    bit_exact = IsaMode.SCALAR in supported and all(row.bit_exact for row in rows)
    speedup = scalar_ms / engine_ms
    passed = (
        mismatches == 0 and graphlets == 29 and bit_exact and cli_passed
        and all(row.edge_base_passed and row.local_passed for row in rows)
        and speedup >= min_speedup_vs_scalar
    )
    return RegressionGateReport(
        mode, threads, tuple(rows), mismatches, graphlets, bit_exact, adapter_mismatches, cli_passed,
        engine_ms, scalar_ms, speedup, min_speedup_vs_scalar, passed,
    )


def _external(graph, expected, kind, executable, repetitions):
    if executable is None:
        return "not_measured", None, 0
    samples = []
    mismatches = 0
    for _ in range(repetitions):
        result = run_scalar_baseline(graph, kind, executable=executable)
        samples.append(max(result.elapsed_ns, 1))
        mismatches += _mismatches(expected, result.orbits)
    return "measured", median(samples) / 1e6, mismatches


def run_repro_benchmark(
    mode: ReproMode = ReproMode.OFFLINE_SYNTHETIC,
    *,
    dataset_path: Path | str | None = None,
    edge_format: EdgeListFormat | str | None = None,
    orca_bin: Path | str | None = None,
    evoke_wrapper: Path | str | None = None,
    threads: int = 4,
    repetitions: int = 3,
    num_vertices: int | None = None,
) -> ReproBenchmarkReport:
    """Time native counting and optional external processes on identical canonical CSR input."""
    mode = ReproMode(mode)
    configs = EngineConfig(), EngineConfig(threads=threads)
    if not (type(repetitions) is int and repetitions >= 1):
        raise ValueError("repetitions must be a positive integer")
    if mode is ReproMode.OFFLINE_SYNTHETIC:
        if any(value is not None for value in (dataset_path, edge_format, num_vertices)):
            raise ValueError("dataset arguments require real_dataset mode")
        fixtures = [(fixture.profile.value, fixture.graph, fixture.provenance) for fixture in _synthetic()]
    else:
        if not (dataset_path is not None and edge_format is not None):
            raise ValueError("real_dataset mode requires a dataset path and edge format")
        loaded = load_edge_list(dataset_path, EdgeListFormat(edge_format), num_vertices=num_vertices)
        fixtures = [(Path(dataset_path).name, loaded.graph, loaded.provenance)]

    rows = []
    for name, graph, provenance in fixtures:
        measured, (scalar_ms, one_ms, many_ms), mismatches, isa = _measure(graph, configs, repetitions)
        identity = check_graphlet_identities(graph, measured)
        orca_status, orca_ms, orca_diff = _external(
            graph, measured, BaselineKind.EXTERNAL_ORCA, orca_bin, repetitions,
        )
        evoke_status, evoke_ms, evoke_diff = _external(
            graph, measured, BaselineKind.EXTERNAL_EVOKE, evoke_wrapper, repetitions,
        )
        rows.append(ReproGraphRow(
            name, provenance, graph.num_vertices, graph.num_edges, identity.graphlets_passed,
            identity.edge_base_passed, identity.local_passed, _digest(measured),
            mismatches + orca_diff + evoke_diff, isa, one_ms, many_ms, scalar_ms,
            scalar_ms / one_ms, scalar_ms / many_ms,
            orca_status, orca_ms, orca_ms / many_ms if orca_ms is not None else None,
            evoke_status, evoke_ms, evoke_ms / many_ms if evoke_ms is not None else None,
        ))
    passed = all(
        row.mismatches == 0 and row.graphlets_passed == 29 and row.edge_base_passed and row.local_passed
        for row in rows
    )
    return ReproBenchmarkReport(mode, threads, repetitions, tuple(rows), passed)


def format_repro_markdown(report: ReproBenchmarkReport) -> str:
    """Format median milliseconds and checked orbit provenance as a Markdown table."""
    headings = (
        "Graph", "Provenance", "Vertices", "Edges", "Identities", "Mismatches", "ISA", "1T ms",
        f"{report.threads}T ms", "Scalar ms", "ORCA ms", "EVOKE ms", "Scalar / engine", "SHA-256",
    )

    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    def external(status, elapsed):
        return status if elapsed is None else f"{elapsed:.3f}"

    lines = [line(headings), line(["---"] * len(headings))]
    for row in report.rows:
        name = row.name.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        lines.append(line((
            name, row.provenance, row.num_vertices, row.num_edges, f"{row.graphlets_passed}/29",
            row.mismatches, row.executed_isa, f"{row.engine_1t_ms:.3f}", f"{row.engine_threads_ms:.3f}",
            f"{row.scalar_ms:.3f}", external(row.orca_status, row.orca_ms),
            external(row.evoke_status, row.evoke_ms), f"{row.speedup_threads_vs_scalar:.2f}x", row.sha256,
        )))
    return "\n".join(lines)


def write_report(path: Path, document: dict[str, object]) -> None:
    """Replace the file in one step; readers see the old content or the new, never a part."""
    with TemporaryDirectory(dir=path.parent) as scratch:
        partial = Path(scratch, path.name)
        with partial.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=1, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(path)
