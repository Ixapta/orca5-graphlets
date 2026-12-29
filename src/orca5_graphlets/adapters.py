"""73-orbit counts for the graph objects of SciPy, NetworkX, igraph and PyTorch Geometric.

The objects are used through their methods and attributes only; none of these libraries is imported.
"""

import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from orca5_graphlets.api import count_orbits_csr, count_orbits_edges
from orca5_graphlets.engine_modes import IsaMode
from orca5_graphlets.graph_csr import GraphInputError
from orca5_graphlets.simd_engine import InvalidCsrError


class AdapterInputError(ValueError):
    """The graph object is malformed, or of an unsupported kind."""


class CsrValidationMode(StrEnum):
    STRICT_VALIDATE = "strict_validate"  # use the arrays as they are, or refuse them
    CANONICALIZE = "canonicalize"  # symmetrize, sort, drop self-loops and repetitions


class DirectionPolicy(StrEnum):
    REQUIRE_UNDIRECTED = "require_undirected"
    UNDIRECTED_PROJECTION = "undirected_projection"  # an arc in either direction is an edge


class OrbitReturnFormat(StrEnum):
    ARRAY = "array"
    NODE_DICT = "node_dict"


class PyGFeatureMode(StrEnum):
    APPEND_TO_X = "append_to_x"
    REPLACE_X = "replace_x"
    SET_ATTR_ONLY = "set_attr_only"


class OrbitFeatureScale(StrEnum):
    RAW_INT64 = "raw_int64"
    FLOAT32 = "float32"
    LOG1P_FLOAT32 = "log1p_float32"


def _count(counter: Callable[..., np.ndarray], *graph: object, **settings: object) -> np.ndarray:
    try:
        return counter(*graph, **settings)
    except (InvalidCsrError, GraphInputError) as error:
        raise AdapterInputError(str(error)) from error


def _call(graph: object, name: str) -> object:
    method = getattr(graph, name, None)
    if not callable(method):
        raise AdapterInputError(f"{type(graph).__name__} object has no method {name}()")
    return method()


def _refuse_directed(directed: object, policy: DirectionPolicy) -> None:
    if DirectionPolicy(policy) is DirectionPolicy.REQUIRE_UNDIRECTED and directed:
        raise AdapterInputError("the graph is directed; DirectionPolicy.UNDIRECTED_PROJECTION ignores directions")


def _is_tensor(value: object) -> bool:
    return hasattr(value, "detach")


def _to_numpy(value: object, name: str) -> np.ndarray:
    try:
        return value.detach().cpu().numpy() if _is_tensor(value) else np.asarray(value)
    except (TypeError, ValueError) as error:
        raise AdapterInputError(f"{name} is not convertible to an array: {error}") from error


def _csr_edges(n: int, indptr: object, indices: object) -> np.ndarray:
    """The stored entries as (row, column) pairs."""
    ptr, columns = _to_numpy(indptr, "indptr"), _to_numpy(indices, "indices")
    if ptr.shape != (n + 1,) or columns.ndim != 1 or ptr.dtype.kind not in "iu":
        raise AdapterInputError(f"indptr and indices do not fit {n} rows")
    ptr = ptr.astype(np.int64, copy=False)
    if ptr[0] != 0 or ptr[-1] > columns.size or (ptr[1:] < ptr[:-1]).any():
        raise AdapterInputError("indptr must rise from 0 to at most the length of indices")
    return np.column_stack((np.repeat(np.arange(n), np.diff(ptr)), columns[: ptr[-1]]))


def count_orbits_scipy_csr(
    matrix: object, *, validation: CsrValidationMode = CsrValidationMode.STRICT_VALIDATE,
    isa: IsaMode = IsaMode.AUTO, threads: int = 1,
) -> np.ndarray:
    """The (n, 73) int64 counts of a square CSR adjacency matrix.

    Every stored entry is an edge whatever its value, so call `eliminate_zeros()` before if needed.
    STRICT_VALIDATE never copies int32 indices.
    """
    missing = [name for name in ("shape", "indptr", "indices") if not hasattr(matrix, name)]
    if missing:
        raise AdapterInputError(f"{type(matrix).__name__} object is not a CSR matrix: no {', '.join(missing)}")
    kind = getattr(matrix, "format", "csr")
    if kind != "csr":
        raise AdapterInputError(f"matrix is in {kind} format; convert it with tocsr()")
    shape = tuple(matrix.shape)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise AdapterInputError(f"an adjacency matrix must be square, got shape {shape}")
    n, indptr, indices = int(shape[0]), matrix.indptr, matrix.indices
    if CsrValidationMode(validation) is CsrValidationMode.CANONICALIZE:
        return _count(count_orbits_edges, n, _csr_edges(n, indptr, indices), isa=isa, threads=threads)
    return _count(count_orbits_csr, indptr, indices, num_vertices=n, isa=isa, threads=threads)


def count_orbits_networkx(
    graph: object, *, nodelist: Iterable[object] | None = None,
    direction_policy: DirectionPolicy = DirectionPolicy.REQUIRE_UNDIRECTED,
    return_format: OrbitReturnFormat = OrbitReturnFormat.ARRAY, isa: IsaMode = IsaMode.AUTO, threads: int = 1,
) -> np.ndarray | dict[object, np.ndarray]:
    """Counts with rows in the order of `nodelist`, or else of `graph.nodes()`.

    `nodelist` must hold every node once. Self-loops and parallel edges are ignored.
    """
    return_format = OrbitReturnFormat(return_format)
    _refuse_directed(hasattr(graph, "is_directed") and _call(graph, "is_directed"), direction_policy)
    nodes = list(_call(graph, "nodes"))
    order = nodes if nodelist is None else list(nodelist)
    try:
        row = {node: position for position, node in enumerate(order)}
        complete = len(row) == len(order) and row.keys() == set(nodes)
    except TypeError as error:
        raise AdapterInputError(f"node labels must be hashable: {error}") from error
    if not complete:
        raise AdapterInputError("nodelist must hold every node of the graph exactly once")
    try:
        edges = [(row[u], row[v]) for u, v in _call(graph, "edges")]
    except (KeyError, TypeError) as error:
        raise AdapterInputError(f"edges() must yield pairs of nodes: {error!r}") from error
    orbits = _count(count_orbits_edges, len(order), edges, isa=isa, threads=threads)
    return dict(zip(order, orbits, strict=True)) if return_format is OrbitReturnFormat.NODE_DICT else orbits


def count_orbits_igraph(
    graph: object, *, direction_policy: DirectionPolicy = DirectionPolicy.REQUIRE_UNDIRECTED,
    isa: IsaMode = IsaMode.AUTO, threads: int = 1,
) -> np.ndarray:
    """Counts with rows in the order of igraph's vertex ids. Self-loops and parallel edges are ignored."""
    _refuse_directed(_call(graph, "is_directed"), direction_policy)
    edges = _to_numpy(_call(graph, "get_edgelist"), "get_edgelist()")
    return _count(count_orbits_edges, _call(graph, "vcount"), edges, isa=isa, threads=threads)


def _num_nodes(data: object, edge_index: np.ndarray) -> int:
    declared, x = getattr(data, "num_nodes", None), getattr(data, "x", None)
    if declared is not None:
        return operator.index(declared)
    if x is not None:
        return x.shape[0] if hasattr(x, "shape") else len(x)
    return int(edge_index.max()) + 1 if edge_index.size else 0


def count_orbits_pyg(
    data: object, *, direction_policy: DirectionPolicy = DirectionPolicy.UNDIRECTED_PROJECTION,
    isa: IsaMode = IsaMode.AUTO, threads: int = 1,
) -> np.ndarray:
    """The (num_nodes, 73) int64 counts of `data.edge_index`, a (2, E) array, tensor or pair of rows.

    REQUIRE_UNDIRECTED demands both directions of every edge. Self-loops and repetitions are ignored.
    """
    edge_index = getattr(data, "edge_index", None)
    if edge_index is None:
        raise AdapterInputError(f"{type(data).__name__} object has no edge_index")
    arcs = _to_numpy(edge_index, "edge_index")
    if arcs.ndim != 2 or arcs.shape[0] != 2:
        raise AdapterInputError(f"edge_index must have shape (2, E), got {arcs.shape}")
    n = _num_nodes(data, arcs)
    keys = [np.unique(source.astype(np.int64) * n + target) for source, target in (arcs, arcs[::-1])]
    _refuse_directed(not np.array_equal(*keys), direction_policy)
    return _count(count_orbits_edges, n, arcs.T, isa=isa, threads=threads)


# Tensor methods that cast to the dtypes which features can have.
_CASTS = {"int64": "long", "float32": "float", "float64": "double"}


def _wrap_like(template: object, array: np.ndarray) -> object:
    """The array as the same kind of object as the template, on the same device."""
    if not _is_tensor(template):
        return array
    if hasattr(template, "new_tensor"):
        dtype = getattr(template[:0], _CASTS[array.dtype.name])().dtype
        return template.new_tensor(array, dtype=dtype)
    return type(template)(array)


@dataclass(slots=True)
class AddOrbitCounts73:
    """A transform that adds the scaled 73 orbit counts of each node to a PyTorch Geometric `Data`.

    The features go to `data.<attr_name>` in every mode, and also to `data.x` unless the mode is
    SET_ATTR_ONLY. Appending follows NumPy's type promotion: float32 `x` and features stay float32.
    """

    feature_mode: PyGFeatureMode = PyGFeatureMode.APPEND_TO_X
    scale: OrbitFeatureScale = OrbitFeatureScale.LOG1P_FLOAT32
    attr_name: str = "orbit_counts"
    direction_policy: DirectionPolicy = DirectionPolicy.UNDIRECTED_PROJECTION
    isa: IsaMode = IsaMode.AUTO
    threads: int = 1

    def __post_init__(self) -> None:
        self.feature_mode = PyGFeatureMode(self.feature_mode)
        self.scale = OrbitFeatureScale(self.scale)
        self.direction_policy = DirectionPolicy(self.direction_policy)

    def _scaled(self, orbits: np.ndarray) -> np.ndarray:
        match self.scale:
            case OrbitFeatureScale.RAW_INT64:
                return orbits
            case OrbitFeatureScale.FLOAT32:
                return orbits.astype(np.float32)
            case OrbitFeatureScale.LOG1P_FLOAT32:
                return np.log1p(orbits).astype(np.float32)

    def __call__(self, data: object) -> object:
        """Update `data` in place and return it."""
        orbits = count_orbits_pyg(
            data, direction_policy=self.direction_policy, isa=self.isa, threads=self.threads
        )
        features, x = self._scaled(orbits), getattr(data, "x", None)
        template = data.edge_index if x is None else x
        combined = features
        if self.feature_mode is PyGFeatureMode.APPEND_TO_X and x is not None:
            old = _to_numpy(x, "x")
            old = old[:, None] if old.ndim == 1 else old
            if old.ndim != 2 or len(old) != len(features):
                raise AdapterInputError(f"x of shape {old.shape} does not fit {len(features)} nodes")
            combined = np.concatenate((old, features), axis=1)
        setattr(data, self.attr_name, _wrap_like(template, features))
        if self.feature_mode is not PyGFeatureMode.SET_ATTR_ONLY:
            data.x = _wrap_like(template, combined)
        return data
