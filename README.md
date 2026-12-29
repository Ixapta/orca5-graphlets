<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# orca5-graphlets

An **Ixapta** open-source library to compute exact induced graphlet degree vectors on simple undirected graphs.
Each vertex gets 73 signed 64-bit counts in ORCA orbit order for connected
graphlets on two through five vertices. The bit-parallel C++20 engine
dispatches at runtime to AVX2, AVX-512, NEON, or scalar code. The project
uses the [MIT license](LICENSE).

## Setup from a checkout

Check out the repository with Git and run the examples from its root. Both
the examples and the offline release test require Python 3.12+, NumPy 2.0+,
and `g++` with C++20 support. The first CPU call compiles the engine into a
content-keyed temporary cache controlled by `TMPDIR`.

The offline release test builds a local wheel that bundles the native sources
and installs it into a temporary directory. From outside the checkout, the
test imports the installed package and exercises the CPU engine.

```sh
python -m pip install 'numpy>=2.0'
export PYTHONPATH=src
```

For optional INT32 CUDA tiles, call `count_orbits_simd` with
`EngineConfig(backend=BackendMode.CUDA_INT32)`. This uses
`native_build.load_cuda_tiles` to compile and load the tile implementation
in `native/orca5_cuda_bitset.cu`. It requires `nvcc` and a CUDA device.

## Python

```python
import numpy as np
from orca5_graphlets import count_orbits_csr, count_orbits_edges, orbit_count

edges = [(0, 1), (1, 2), (2, 0)]
counts = orbit_count(edges, num_vertices=4, threads=2)
assert counts.shape == (4, 73)
np.testing.assert_array_equal(counts, count_orbits_edges(4, edges))

indptr = np.array([0, 2, 4, 6, 6], dtype=np.int64)
indices = np.array([1, 2, 0, 2, 0, 1], dtype=np.int32)
np.testing.assert_array_equal(counts, count_orbits_csr(indptr, indices))
```

Vertex IDs are zero-based. Edge-list calls discard loops and merge duplicate
undirected edges. CSR input requires symmetric, strictly sorted rows without
loops. Include isolated vertices in the declared vertex count or CSR offsets.

## Graph library adapters

Install the optional packages used in each example.

```python
import networkx as nx
from orca5_graphlets import count_orbits_networkx

graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "a")])
counts = count_orbits_networkx(graph, nodelist=["a", "b", "c"])
```

```python
from scipy.sparse import csr_matrix
from orca5_graphlets import count_orbits_scipy_csr

adjacency = csr_matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
adjacency.eliminate_zeros()
counts = count_orbits_scipy_csr(adjacency)
```

```python
from igraph import Graph
from orca5_graphlets import count_orbits_igraph

graph = Graph(n=4, edges=[(0, 1), (1, 2), (2, 0)])
counts = count_orbits_igraph(graph)
```

PyTorch Geometric can use orbit counts as Graph Substructure Network (GSN)
features. The transform stores float32 `log1p` counts in `data.orbit_counts`
and appends them to `data.x` by default. Use `OrbitFeatureScale.RAW_INT64`
for exact integer features.

```python
import torch
from torch_geometric.data import Data
from orca5_graphlets import AddOrbitCounts73

data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]), num_nodes=4)
data = AddOrbitCounts73()(data)
assert data.x.shape == (4, 73)
```

## ORCA-compatible CLI

Provide an `n m` header followed by `m` zero-based undirected edges. The
output contains one row of 73 space-separated counts per vertex.

```sh
printf '4 3\n0 1\n1 2\n0 2\n' > input.in
python -m orca5_graphlets.orca_cli node 5 input.in output.out
```

## Standalone CMake library

```sh
cmake -B build && cmake --build build
```

Python can load the shared library explicitly. This example uses its Linux filename.

```python
from orca5_graphlets import count_orbits_edges

counts = count_orbits_edges(3, [(0, 1), (1, 2)], library_path="build/liborca5_simd.so")
```

Native callers can link `orca5_simd` and use the C ABI declared in
`native/orca5_simd_engine.hpp`. The CMake install target includes the
public headers and shared library.

## Reference source-build benchmarks

The C++20 bit-parallel source build ran on AMD EPYC Milan
(Zen 3, 16 vCPUs) with GCC 12.2. Comparisons used canonicalized SNAP and
BioSNAP networks, ORCA commit `e146a8b`, and EVOKE commit `6470b7b`.
EVOKE timings measure its pure C++ compute as a lower bound.

The ranges cover SNAP ca-GrQc, ca-HepTh, facebook_combined, ca-AstroPh,
email-Enron, cit-HepPh, and com-DBLP, plus BioSNAP PP-Pathways (human PPI).

| Threads | Speedup vs ORCA 1T | Speedup vs EVOKE at the same thread count |
| --- | ---: | ---: |
| 1 | 16.3–461.3× | 4.1–73.0× |
| 16 | 49.8–3,676× | 7.8–195.5× |

| Dataset | Source | EVOKE 16T | orca5-graphlets 16T | Reported speedup vs EVOKE | Peak RSS, orca5-graphlets / EVOKE |
| --- | --- | ---: | ---: | ---: | ---: |
| PP-Pathways | BioSNAP | 43.85 s | 224.3 ms | 195.5× | |
| facebook_combined | SNAP | 10.37 s | 54.2 ms | 191.2× | |
| com-DBLP | SNAP | 5.32 s | 248.8 ms | 21.4× | 405.1 MB / 1,509 MB |

A separate AVX-512 VPOPCNTDQ run recorded 38.5 ms for facebook_combined
and 175.9 ms for PP-Pathways. Verification recorded zero mismatches
across 2,768,598 orbit cells compared against ORCA, 29/29 graphlet conservation
identities, bit-exact results at 1, 8, and 16 threads and across scalar,
AVX2, and AVX-512, and clean ASan/UBSan runs.

## Reproduce on the packaged engine

```sh
PYTHONPATH=src python benchmarks/verify_package_regression.py
PYTHONPATH=src python benchmarks/repro_vs_orca_evoke.py
```

Each command accepts an optional `--json-out` path. The gate checks exact orbit
parity, conservation identities and local equations, thread and ISA determinism,
adapter and CLI parity, and a 1.5× median speedup floor against the compiled
clean-room scalar reference. Offline fixture rows carry the
`synthetic_degree_matched` provenance label. External comparisons are
`not_measured` unless the corresponding tool is provided.

Benchmark a local __edge list__ with the following command. The optional
ORCA executable uses the `node 5` interface. The optional EVOKE wrapper uses
the upstream `wrappers/orbit_counts.py` layout with `exe/count_orbit_five` built.

```sh
PYTHONPATH=src python benchmarks/repro_vs_orca_evoke.py --mode real_dataset --dataset PP-Pathways.txt --format snap_text --orca-bin ./orca --evoke-wrapper ./evoke/wrappers/orbit_counts.py --json-out timing.json
```

The loader also supports `biogrid_tab3` and `ogb_csv`. Supply
`--num-vertices` with OGB CSV to preserve isolated vertices. Native timings
cover counting after warm-up. External timings cover subprocess wall time,
including startup and file I/O. The historical EVOKE figures use a
compute-only timing boundary.

## Caveats

- Setup overhead can dominate on small sparse graphs such as ca-HepTh.
- Serial smallest-last peeling limits thread scaling on graphs such as
  com-DBLP, which has about 317,000 vertices.
- The `kMaxDegree = 80,000` limit guards the engine's int64 arithmetic.
- The offline gate exercises the optional adapters through duck-typed
  protocols without importing their optional dependencies.
- Published SNAP and BioSNAP figures are tied to the reference source build
  and hardware. The reproduction commands measure your checkout.
