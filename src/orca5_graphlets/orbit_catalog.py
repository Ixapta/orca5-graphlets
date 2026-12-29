"""The 30 connected graphlets on 2 to 5 vertices and their 73 vertex orbits.

Edge lists and roles are typed in, in the published ORCA numbering; automorphism
groups, orbit sizes and labelled-graph tables are derived by exhaustive permutation.
"""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, permutations

import numpy as np

NUM_ORBITS = 73


class CatalogError(ValueError):
    """The typed-in catalog contradicts its own automorphism structure."""


@dataclass(frozen=True, slots=True)
class Graphlet:
    index: int
    num_vertices: int
    edges: tuple[tuple[int, int], ...]
    roles: tuple[int, ...]  # roles[v] is the orbit number of vertex v

    @property
    def orbits(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.roles)))


# One row per graphlet: edges as vertex-digit pairs, then the orbit of vertex 0, 1, ...
_ROWS = (
    ("01", (0, 0)),
    ("01 12", (1, 2, 1)),
    ("01 02 12", (3, 3, 3)),
    ("01 12 23", (4, 5, 5, 4)),
    ("01 02 03", (7, 6, 6, 6)),
    ("01 12 23 03", (8, 8, 8, 8)),
    ("01 02 12 03", (11, 10, 10, 9)),
    ("01 02 03 12 13", (13, 13, 12, 12)),
    ("01 02 03 12 13 23", (14, 14, 14, 14)),
    ("01 12 23 34", (15, 16, 17, 16, 15)),
    ("01 02 03 34", (21, 19, 19, 20, 18)),
    ("01 02 03 04", (23, 22, 22, 22, 22)),
    ("01 02 12 03 14", (26, 26, 25, 24, 24)),
    ("01 02 12 03 34", (30, 29, 29, 28, 27)),
    ("01 02 12 03 04", (33, 32, 32, 31, 31)),
    ("01 12 23 34 04", (34, 34, 34, 34, 34)),
    ("01 12 23 03 04", (38, 37, 36, 37, 35)),
    ("01 02 03 12 13 04", (42, 41, 40, 40, 39)),
    ("01 02 12 03 04 34", (44, 43, 43, 43, 43)),
    ("01 02 03 12 13 24", (48, 48, 47, 46, 45)),
    ("02 03 04 12 13 14", (50, 50, 49, 49, 49)),
    ("01 12 23 03 04 14", (53, 53, 51, 51, 52)),
    ("01 02 03 04 12 13 14", (55, 55, 54, 54, 54)),
    ("01 02 03 12 13 23 04", (58, 57, 57, 57, 56)),
    ("01 02 03 04 12 23 34", (61, 59, 60, 60, 59)),
    ("01 02 03 12 13 24 34", (64, 64, 63, 63, 62)),
    ("01 02 03 12 13 23 04 14", (67, 67, 66, 66, 65)),
    ("01 02 03 04 12 23 34 14", (69, 68, 68, 68, 68)),
    ("01 02 03 04 12 13 14 23 24", (71, 71, 71, 70, 70)),
    ("01 02 03 04 12 13 14 23 24 34", (72, 72, 72, 72, 72)),
)

GRAPHLETS: tuple[Graphlet, ...] = tuple(
    Graphlet(i, len(roles), tuple((int(e[0]), int(e[1])) for e in text.split()), roles)
    for i, (text, roles) in enumerate(_ROWS)
)


def _permuted_mask(graphlet: Graphlet, perm: tuple[int, ...]) -> int:
    """Adjacency bitmask after relabelling; bits follow combinations(range(n), 2)."""
    edges = {frozenset((perm[u], perm[v])) for u, v in graphlet.edges}
    return sum(1 << bit for bit, pair in enumerate(combinations(range(len(perm)), 2)) if frozenset(pair) in edges)


@cache
def automorphisms(graphlet: Graphlet) -> tuple[tuple[int, ...], ...]:
    """Every vertex permutation that preserves the edge set."""
    identity = tuple(range(graphlet.num_vertices))
    target = _permuted_mask(graphlet, identity)
    return tuple(p for p in permutations(identity) if _permuted_mask(graphlet, p) == target)


@cache
def orbit_sizes() -> tuple[int, ...]:
    """Size of each orbit, as |Aut| divided by the stabilizer size."""
    sizes: dict[int, int] = {}
    for graphlet in GRAPHLETS:
        group = automorphisms(graphlet)
        for v, role in enumerate(graphlet.roles):
            images = {p[v] for p in group}
            same_role = {u for u, r in enumerate(graphlet.roles) if r == role}
            if images != same_role:
                raise CatalogError(f"G{graphlet.index}: role {role} is not an automorphism orbit")
            sizes[role] = len(group) // sum(p[v] == v for p in group)
    return tuple(sizes[o] for o in range(NUM_ORBITS))


@cache
def role_table(num_vertices: int) -> np.ndarray:
    """Map each labelled-graph bitmask to per-vertex orbits; -1 marks disconnected graphs."""
    table = np.full((1 << (num_vertices * (num_vertices - 1) // 2), num_vertices), -1, np.int64)
    for graphlet in GRAPHLETS:
        if graphlet.num_vertices != num_vertices:
            continue
        for perm in permutations(range(num_vertices)):
            row = np.empty(num_vertices, np.int64)
            row[list(perm)] = graphlet.roles
            table[_permuted_mask(graphlet, perm)] = row
    table.setflags(write=False)
    return table


def classify_mask(mask: int, num_vertices: int) -> int | None:
    """Graphlet index of a labelled graph given as a bitmask, or None if disconnected."""
    orbit = int(role_table(num_vertices)[mask, 0])
    return next((g.index for g in GRAPHLETS if orbit in g.roles), None)
