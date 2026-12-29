"""Two independent exact oracles for the |V| x 73 induced orbit degree matrix.

``compute_orbits_bruteforce`` classifies every vertex subset through a table of
labelled graphs. ``compute_orbits_closed_form`` accumulates per-vertex raw sums over
connected four-vertex subgraphs and solves a triangular integer system. They share
the graph type only, and both hold dense |V| x |V| tables.
"""

from collections.abc import Iterator
from itertools import batched, combinations

import numpy as np

from orca5_graphlets.graph_csr import CsrGraph
from orca5_graphlets.orbit_catalog import role_table

ORBITS = 73
MAX_DEGREE = 80_000  # keeps C(d, 4) and its running products inside int64
_SUBSET_BATCH = 1 << 17
_WALK_BATCH = 1 << 20


class OracleArithmeticError(ArithmeticError):
    """A division that must be exact left a remainder."""


class DegreeLimitError(OverflowError):
    """A vertex degree is too large for int64 orbit counts."""


def compute_orbits_bruteforce(graph: CsrGraph) -> np.ndarray:
    """Classify every subset of 2 to 5 vertices by its adjacency bitmask."""
    n = graph.num_vertices
    counts = np.zeros(n * ORBITS, np.int64)
    edge_bit = np.zeros((n, n), np.int64)
    for u, v in graph.edge_array():
        edge_bit[u, v] = edge_bit[v, u] = 1
    for size in (2, 3, 4, 5):
        table = role_table(size)
        for block in batched(combinations(range(n), size), _SUBSET_BATCH):
            subsets = np.array(block, np.int64)
            masks = np.zeros(len(subsets), np.int64)
            for bit, (i, j) in enumerate(combinations(range(size), 2)):
                masks |= edge_bit[subsets[:, i], subsets[:, j]] << bit
            roles = table[masks]
            connected = roles[:, 0] >= 0
            cells = subsets[connected] * ORBITS + roles[connected]
            counts += np.bincount(cells.ravel(), minlength=counts.size)
    return counts.reshape(n, ORBITS)


# "j/q+k*c" states raw_j = q * orbit_j + c * orbit_k (q and c default to 1). For j in 4..71
# raw_j(x) sums, over connected induced subgraphs H containing x in a fixed role
# and over a fixed kind of subset S of H, the number of vertices outside H that
# are adjacent to all of S. Exceptions: 7, 22 and 23 count star centres directly.
_SYSTEM = """
1+3*2 2+3 3/2 4+8*2+9*2+12*2 5+8*2+10+12*2 6/2+9*2+10+12*2 7+11+13+14 8/2+12*2 9/2+12*2
10+12*2+13*2+14*6 11+13*2+14*3 12+14*3 13/2+14*6 14 15+27*2+34*2+35*2+45*2+51+52*2+59
16+29+34*2+36*2+46*2+51+52*2+59 17/2+30*2+34*2+37+48+51+53+60 18/2+24+27*2+36*2+45*2+46*2+51+59
19+24+29+35*2+45*2+46*2+52*2+59 20/2+26+28*2+37+47*2+48+51+60 21/2+26+30*2+38*2+47*2+48+53+60
22+31+32+39+40+41+43+54*2+55+56+57+59+60+65*2+66*2+67+68+70*3+71*2+72*4 23+33+42+44+55+58+61+67+69+71+72
24+39*2+45*2+51+56*6+59+62*4+65*4 25/2+40+48+52*2+57*2+59+64*2+66*2 26+41*2+48+53+57*2+60+64*2+66*2
27/2+45*2+51+59 28+43+51+59+62*2+65*2 29+43*2+52*2+53+59+60+64*2+66*2 30+44*4+53+61*2+63+67
31+39*2+43+56*3+59+65*2 32/2+40+41*2+43*2+57*2+59+60+66*2 33/2+42*2+44*4+58*3+61*2+67 34/2+51+52*2+59
35/2+45*2+52*2+59 36+50*3+51+62*2+63*2+68 37+49*4+51+53+62*4+63*2+64*2+68*2 38+50*3+53+63*2+64+68
39/2+56*6+59+65*4 40+54*4+59+60+65*4+66*2+68*2+70*6 41+55*3+60+67*2+68+71*2
42+55*3+61*2+67*2+69*4+71*2 43/2+59+60+66*2 44/4+61*2+67 45+56*3+62*2+65*2 46+59+63+65*2+68*2+70*3
47+60+63+66+68*2+70*3 48+60+61*2+64*2+67*2+68*2+69*8+71*4 49/2+62*2+64+68 50/3+63*2+68
51+62*4+63*2+68*2 52/2+59+64*2+66*2 53+63*2+64*2+68*2 54/2+65*2+66+70*3 55/3+67*2+71*2 56/3+65*2
57+66*2+67+70*3+71*4+72*12 58+67+71*2+72*4 59+65*4+68*2+70*6 60+67*2+68*2+71*4 61/2+67*2+69*8+71*4
62/2+68 63+68*2+70*3 64+68+69*4+71*2 65/2+70*3 66+70*3+71*2+72*12 67+71*4+72*12 68/2+70*6 69/4+71*2
70+72*4 71/2+72*12 72
"""


def _parse_system(text: str) -> dict[int, tuple]:
    system = {}
    for equation in text.split():
        head, *terms = equation.split("+")
        orbit, _, divisor = head.partition("/")
        pairs = (term.partition("*") for term in terms)
        system[int(orbit)] = int(divisor or 1), tuple((int(k), int(c or 1)) for k, _, c in pairs)
    return system


_EQUATIONS = _parse_system(_SYSTEM)


def _exact_div(values: np.ndarray, divisor: int, label: str) -> np.ndarray:
    quotient, remainder = np.divmod(values, divisor)
    if remainder.any():
        raise OracleArithmeticError(f"{label}: inexact division by {divisor}")
    return quotient


def _choose(n: np.ndarray, k: int) -> np.ndarray:
    result = np.ones_like(n)
    for i in range(k):
        result = _exact_div(result * np.maximum(n - i, 0), i + 1, f"C(d,{k})")
    return result


def _back_substitute(raw: np.ndarray, orbits: np.ndarray, high: int, low: int) -> None:
    for j in range(high, low - 1, -1):
        divisor, terms = _EQUATIONS[j]
        value = raw[j].copy()
        for k, coefficient in terms:
            value -= coefficient * orbits[k]
        orbits[j] = _exact_div(value, divisor, f"orbit_{j}")


def _expand(sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row index and within-row offset for rows repeated ``sizes`` times."""
    row = np.repeat(np.arange(sizes.size), sizes)
    return row, np.arange(row.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)


def _walk_batches(graph: CsrGraph, tails: np.ndarray, heads: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
    """All walks a-b-c-d with a != c and b != d, in bounded batches."""
    degree, indptr = graph.degrees, graph.indptr
    sizes = degree[tails] * degree[heads]
    cuts = np.flatnonzero(np.diff(np.cumsum(sizes) // _WALK_BATCH)) + 1
    for arcs in np.split(np.arange(tails.size), cuts):
        row, offset = _expand(sizes[arcs])
        b, c = tails[arcs[row]], heads[arcs[row]]
        i, j = np.divmod(offset, degree[c])
        a, d = heads[indptr[b] + i], heads[indptr[c] + j]
        keep = (a != c) & (b != d)
        yield a[keep], b[keep], c[keep], d[keep]


def compute_orbits_closed_form(graph: CsrGraph) -> np.ndarray:
    """Solve the 73-orbit system from degrees, codegrees and small-clique counts."""
    n = graph.num_vertices
    deg = graph.degrees.astype(np.int64)
    if n and deg.max() > MAX_DEGREE:
        raise DegreeLimitError(f"degree {deg.max()} exceeds {MAX_DEGREE}")
    raw = np.zeros((ORBITS, n), np.int64)
    orbits = np.zeros((ORBITS, n), np.int64)
    u, v = np.repeat(np.arange(n), deg), graph.indices.astype(np.int64)
    adjacent = np.zeros((n, n), bool)
    adjacent[u, v] = True
    as_float = adjacent.astype(np.float64)
    codeg = np.rint(as_float @ as_float).astype(np.int64)  # common neighbours of each pair
    packed = np.zeros((n, (n + 63) // 64 * 8), np.uint8)
    packed[:, : (n + 7) // 8] = np.packbits(adjacent, axis=1)
    words = packed.view(np.uint64)

    def common(*vertices):
        """Row-wise number of common neighbours."""
        rows = words[vertices[0]]
        for vertex in vertices[1:]:
            rows = rows & words[vertex]
        return np.bitwise_count(rows).sum(axis=1, dtype=np.int64)

    def add(at, sums):
        for orbit, values in sums.items():
            np.add.at(raw[orbit], at, values)

    add(u, {1: deg[v] - 1, 3: codeg[u, v], 22: _choose(deg[v] - 1, 3)})
    orbits[0] = deg
    raw[2], raw[7], raw[23] = _choose(deg, 2), _choose(deg, 3), _choose(deg, 4)
    _back_substitute(raw, orbits, 3, 1)

    # Walks x-h-w: induced paths with x at an end, and triangles.
    row, offset = _expand(deg[v])
    x, h = u[row], v[row]
    w = v[graph.indptr[h] + offset]
    path, triangle = (x != w) & ~adjacent[x, w], adjacent[x, w]
    e, f, g = x[path], h[path], w[path]
    add(e, {4: deg[g] - 1, 6: deg[f] - 2, 8: codeg[e, g] - 1, 9: codeg[f, g]})
    e, f, g = x[triangle], h[triangle], w[triangle]
    add(e, {10: deg[f] - 2, 13: codeg[e, f] - 1})
    add(e[f < g], {12: codeg[f, g][f < g] - 1})

    for walk in _walk_batches(graph, u, v):
        a, b, c, d = walk
        ac, bd, ad = adjacent[a, c], adjacent[b, d], adjacent[a, d]

        # Induced path e-f-g-k, met once from each end.
        e, f, g, k = (s[~ac & ~bd & ~ad & (a != d)] for s in walk)
        add(e, {
            15: deg[k] - 1, 18: deg[g] - 2, 19: deg[f] - 2, 27: codeg[g, k], 34: codeg[e, k],
            35: codeg[f, k] - 1
        })
        add(f, {17: deg[e] - 1, 20: deg[g] - 2})

        # Induced 4-cycle e-f-g-k; e meets it in both directions.
        e, f, g, k = (s[~ac & ~bd & ad] for s in walk)
        add(e, {37: deg[f] - 2, 51: codeg[f, g], 53: codeg[e, f]})
        e, f, g, k = (s[f < k] for s in (e, f, g, k))
        add(e, {36: deg[g] - 2, 49: codeg[f, k] - 2, 50: codeg[e, g] - 2, 62: common(f, g, k)})

        # Paw: tail e on hub f of triangle f-g-k; g and k are interchangeable.
        e, f, g, k = (s[~ac & bd & ~ad] for s in walk)
        add(e, {24: deg[g] - 2, 39: codeg[f, g] - 1})
        add(g, {25: deg[k] - 2, 29: deg[e] - 1, 32: deg[f] - 3, 43: codeg[e, f], 52: codeg[e, k] - 1})
        e, f, g, k = (s[g < k] for s in (e, f, g, k))
        add(f, {30: deg[e] - 1, 44: codeg[e, f]})
        add(e, {31: deg[f] - 3, 45: codeg[g, k] - 1, 56: common(f, g, k)})

        # Diamond: rims e and g, hubs f and k.
        diamond = [s[~ac & bd & ad] for s in walk]
        e, f, g, k = diamond
        add(e, {40: deg[f] - 3, 59: codeg[f, g] - 1, 68: common(e, f, g) - 1})
        add(f, {48: deg[e] - 2, 60: codeg[e, k] - 1, 61: codeg[e, f] - 1})
        e, f, g, k = (s[diamond[1] < diamond[3]] for s in diamond)
        add(e, {46: deg[g] - 2, 54: codeg[f, k] - 2, 63: codeg[e, g] - 2, 65: common(f, g, k)})
        e, f, g, k = (s[diamond[0] < diamond[2]] for s in diamond)
        add(f, {41: deg[k] - 3, 55: codeg[f, k] - 2, 64: codeg[e, g] - 2, 69: common(e, f, g) - 1})

        # K4 rooted at e: one row per distinguished f and unordered pair g-k.
        e, f, g, k = (s[ac & bd & ad & (c < d)] for s in walk)
        add(e, {57: deg[f] - 3, 66: codeg[g, k] - 2, 67: codeg[e, f] - 2, 71: common(e, g, k) - 1})
        e, f, g, k = (s[f < g] for s in (e, f, g, k))
        add(e, {14: np.ones_like(e), 70: common(f, g, k) - 1, 72: common(e, f, g, k)})

    # Sums whose outside vertex attaches to the root alone factor as orbit * (d - used).
    raw[5], raw[11] = orbits[1] * (deg - 1), orbits[3] * (deg - 2)
    _back_substitute(raw, orbits, 14, 4)
    factored = {16: (4, 1), 21: (5, 2), 26: (10, 2), 28: (9, 1), 33: (11, 3)}
    factored |= {38: (8, 2), 42: (13, 3), 47: (12, 2), 58: (14, 3)}
    for j, (base, used) in factored.items():
        raw[j] = orbits[base] * (deg - used)
    raw[72] = _exact_div(raw[72], 4, "K5 count")  # each K5 was met through 4 of its K4
    _back_substitute(raw, orbits, 72, 15)
    return np.ascontiguousarray(orbits.T)
