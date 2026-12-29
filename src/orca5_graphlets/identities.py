"""Identities every correct |V| x 73 orbit matrix satisfies.

They are necessary, not sufficient: compensating errors can keep column sums intact.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from orca5_graphlets.graph_csr import CsrGraph
from orca5_graphlets.orbit_catalog import GRAPHLETS, NUM_ORBITS, orbit_sizes


class OrbitMatrixError(ValueError):
    """The matrix has the wrong shape or dtype, or a negative entry."""


class LocalEquation(StrEnum):
    """Per-vertex equations; d is the degree and C the binomial coefficient."""

    DEGREE = "orbit_0 = d"
    CENTRED_PAIRS = "orbit_2 + orbit_3 = C(d,2)"
    TWO_STEP_WALKS = "orbit_1 + 2*orbit_3 = sum over neighbours u of (d(u)-1)"
    CENTRED_TRIPLES = "sum of 4-vertex orbits of degree 3 = C(d,3)"
    CENTRED_QUADRUPLES = "sum of 5-vertex orbits of degree 4 = C(d,4)"


DEGREE_3_ORBITS = (7, 11, 13, 14)
DEGREE_4_ORBITS = (23, 33, 42, 44, 55, 58, 61, 67, 69, 71, 72)


@dataclass(frozen=True, slots=True)
class GraphletIdentity:
    """Column sums and orbit sizes of one graphlet; every ratio must be the same integer."""

    graphlet: int
    column_sums: tuple[int, ...]
    sizes: tuple[int, ...]

    @property
    def passed(self) -> bool:
        ratios = {divmod(total, size) for total, size in zip(self.column_sums, self.sizes, strict=True)}
        return len(ratios) == 1 and next(iter(ratios))[1] == 0


@dataclass(frozen=True, slots=True)
class IdentityReport:
    graphlets: tuple[GraphletIdentity, ...]  # G1..G29
    orbit_0_sum: int
    num_edges: int
    local_failures: dict[LocalEquation, list[int]]  # failing vertices, per equation

    @property
    def graphlets_passed(self) -> int:
        return sum(check.passed for check in self.graphlets)

    @property
    def edge_base_passed(self) -> bool:
        return self.orbit_0_sum == 2 * self.num_edges

    @property
    def local_passed(self) -> bool:
        return not any(self.local_failures.values())

    @property
    def passed(self) -> bool:
        return self.graphlets_passed == len(self.graphlets) and self.edge_base_passed and self.local_passed


def _binomial(n: np.ndarray, k: int) -> np.ndarray:
    result = np.ones_like(n)
    for i in range(k):
        result = result * np.maximum(n - i, 0) // (i + 1)
    return result


def check_graphlet_identities(graph: CsrGraph, orbits: np.ndarray) -> IdentityReport:
    """Evaluate the 29 graphlet identities, the edge identity and the local equations."""
    if orbits.shape != (graph.num_vertices, NUM_ORBITS) or orbits.dtype != np.int64:
        raise OrbitMatrixError(f"unexpected matrix: {orbits.dtype} {orbits.shape}")
    if (orbits < 0).any():
        raise OrbitMatrixError("negative orbit count")

    sizes = orbit_sizes()
    sums = orbits.sum(axis=0).tolist()
    graphlets = tuple(
        GraphletIdentity(g.index, tuple(sums[o] for o in g.orbits), tuple(sizes[o] for o in g.orbits))
        for g in GRAPHLETS[1:]
    )

    degree = graph.degrees
    owner = np.repeat(np.arange(graph.num_vertices), degree)
    two_step = np.zeros(graph.num_vertices, np.int64)
    np.add.at(two_step, owner, degree[graph.indices] - 1)
    sides = {
        LocalEquation.DEGREE: (orbits[:, 0], degree),
        LocalEquation.CENTRED_PAIRS: (orbits[:, 2] + orbits[:, 3], _binomial(degree, 2)),
        LocalEquation.TWO_STEP_WALKS: (orbits[:, 1] + 2 * orbits[:, 3], two_step),
        LocalEquation.CENTRED_TRIPLES: (orbits[:, DEGREE_3_ORBITS].sum(axis=1), _binomial(degree, 3)),
        LocalEquation.CENTRED_QUADRUPLES: (orbits[:, DEGREE_4_ORBITS].sum(axis=1), _binomial(degree, 4)),
    }
    local = {equation: np.flatnonzero(left != right).tolist() for equation, (left, right) in sides.items()}
    return IdentityReport(graphlets, sums[0], graph.num_edges, local)
