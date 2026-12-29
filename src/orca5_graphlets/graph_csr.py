"""Immutable CSR container for simple undirected graphs, and smallest-last ordering."""

import heapq
from dataclasses import dataclass

import numpy as np


class GraphInputError(ValueError):
    """An edge list cannot be turned into a graph."""


@dataclass(frozen=True, slots=True, eq=False)
class CsrGraph:
    """Symmetric adjacency with sorted rows; arrays are read-only."""

    indptr: np.ndarray  # int64, length num_vertices + 1
    indices: np.ndarray  # int32, sorted within each row
    self_loops_removed: int
    duplicates_removed: int

    @property
    def num_vertices(self) -> int:
        return self.indptr.size - 1

    @property
    def num_edges(self) -> int:
        return self.indices.size // 2

    @property
    def degrees(self) -> np.ndarray:
        return np.diff(self.indptr)

    def neighbors(self, vertex: int) -> np.ndarray:
        return self.indices[self.indptr[vertex] : self.indptr[vertex + 1]]

    def edge_array(self) -> np.ndarray:
        """Each undirected edge once as an int64 row (u, v) with u < v."""
        rows = np.repeat(np.arange(self.num_vertices), self.degrees)
        keep = rows < self.indices
        return np.column_stack((rows[keep], self.indices[keep])).astype(np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class DegeneracyOrder:
    order: np.ndarray  # order[i] is the vertex at position i
    position: np.ndarray  # inverse permutation of order
    degeneracy: int


def build_csr_graph(num_vertices: int, edges: object) -> CsrGraph:
    """Symmetrize records, dropping self-loops, then repeated or reversed records."""
    if not 0 <= num_vertices <= np.iinfo(np.int32).max:
        raise GraphInputError(f"num_vertices {num_vertices} is outside the int32 id range")
    raw = np.asarray(edges)
    if raw.size == 0:
        raw = np.empty((0, 2), np.int64)
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in "iu":
        raise GraphInputError(f"edges must be integers of shape (m, 2), got {raw.dtype} {raw.shape}")
    if raw.size and (raw.min() < 0 or raw.max() >= num_vertices):
        raise GraphInputError(f"vertex id outside 0..{num_vertices - 1}")
    pairs = raw.astype(np.int64)
    low, high = pairs.min(axis=1), pairs.max(axis=1)
    proper = low != high
    keys = np.unique(low[proper] * num_vertices + high[proper])
    low, high = np.divmod(keys, max(num_vertices, 1))
    src, dst = np.concatenate((low, high)), np.concatenate((high, low))
    by_row = np.lexsort((dst, src))
    indptr = np.zeros(num_vertices + 1, np.int64)
    np.cumsum(np.bincount(src, minlength=num_vertices), out=indptr[1:])
    indices = dst[by_row].astype(np.int32)
    indptr.setflags(write=False)
    indices.setflags(write=False)
    kept = int(proper.sum())
    return CsrGraph(indptr, indices, len(pairs) - kept, kept - keys.size)


def degeneracy_order(graph: CsrGraph) -> DegeneracyOrder:
    """Smallest-last order: repeatedly remove the lowest (remaining degree, vertex id)."""
    n = graph.num_vertices
    remaining = graph.degrees.tolist()
    heap = [(d, v) for v, d in enumerate(remaining)]
    heapq.heapify(heap)
    position = np.full(n, -1, np.int64)
    order = np.empty(n, np.int64)
    placed = degeneracy = 0
    while heap:
        degree, v = heapq.heappop(heap)
        if position[v] >= 0 or degree != remaining[v]:
            continue  # stale heap entry
        position[v], order[placed] = placed, v
        placed += 1
        degeneracy = max(degeneracy, degree)
        for u in graph.neighbors(v).tolist():
            if position[u] < 0:
                remaining[u] -= 1
                heapq.heappush(heap, (remaining[u], u))
    return DegeneracyOrder(order, position, degeneracy)
