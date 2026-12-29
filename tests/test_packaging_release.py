"""Exercise the offline wheel from a cold CPU cache, then reuse its engine for CSR parity."""

import base64
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tomllib
import zipfile
from email import message_from_bytes
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

from orca5_graphlets.api import count_orbits_csr, count_orbits_edges
from orca5_graphlets.engine_modes import EngineConfigError
from orca5_graphlets.graph_csr import GraphInputError, build_csr_graph
from orca5_graphlets.oracle import compute_orbits_bruteforce, compute_orbits_closed_form
from orca5_graphlets.simd_engine import InvalidCsrError

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "orca5_graphlets"
INFO = f"{PACKAGE}-0.1.0.dist-info"
SEED = 80573
BOUNDARIES = [63, 64, 65, 127, 128, 129, 255, 256, 257]


def _run(tmp_path, command, **overrides):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(
        HOME=str(tmp_path), TMPDIR=str(tmp_path), XDG_CACHE_HOME=str(tmp_path / "cache"),
        PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_CONFIG_FILE=os.devnull,
        PIP_NO_CACHE_DIR="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
    )
    env.update(overrides)
    try:
        return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True,
                              text=True, check=True, timeout=35).stdout
    except subprocess.CalledProcessError as error:
        error.add_note(error.stdout + error.stderr)
        raise


# Only the temporary tools interpreter has pip and its vendored wheel builder.
builder_source = r"""
import runpy
import shutil
import sys
import tomllib
from pathlib import Path

from pip._vendor.distlib.wheel import Wheel

ROOT, stage, dist = map(Path, sys.argv[1:])
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
package = project["name"].replace("-", "_")
package_dir = stage / package
package_dir.mkdir(parents=True)
for module in (ROOT / "src" / package).glob("*.py"):
    shutil.copy2(module, package_dir)
helpers = runpy.run_path(str(ROOT / "setup.py"), run_name="setup_helpers")
helpers["copy_native_sources"](ROOT, package_dir / "_native")

stem = f"{package}-{project['version']}"
info = stage / f"{stem}.dist-info"
info.mkdir()
pkg_info = [
    "Metadata-Version: 2.1",
    f"Name: {project['name']}",
    f"Version: {project['version']}",
    f"Summary: {project['description']}",
    f"License: {project['license']}",
    f"Requires-Python: {project['requires-python']}",
    *(f"Requires-Dist: {req}" for req in project["dependencies"]),
]
(info / "METADATA").write_text("\n".join(pkg_info) + "\n\n", encoding="utf-8")
shutil.copy2(ROOT / "LICENSE", info)
dist.mkdir()
wheel = Wheel(str((dist / f"{stem}-py3-none-any.whl").resolve()))
wheel.build({"purelib": str(stage)}, tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
            wheel_version=(1, 0))
"""


def _inspect_wheel(wheel_path):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    modules = list((ROOT / "src" / PACKAGE).glob("*.py"))
    native = [p for p in (ROOT / "native").iterdir() if p.suffix in {".cpp", ".hpp", ".cu"}]
    assert len(modules) == 14 and len(native) == 13
    assert (ROOT / "native/orca5_cuda_bitset.cu") in native
    payload = {f"{PACKAGE}/{p.name}": p for p in modules}
    payload.update({f"{PACKAGE}/_native/{p.name}": p for p in [*native, ROOT / "CMakeLists.txt"]})
    payload[f"{INFO}/LICENSE"] = ROOT / "LICENSE"
    record = f"{INFO}/RECORD"
    with zipfile.ZipFile(wheel_path) as archive:
        # Exact names also exclude traversal, absolute paths, binaries and build products.
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert set(names) == payload.keys() | {record, f"{INFO}/WHEEL", f"{INFO}/METADATA"}
        for name, source in payload.items():
            assert archive.read(name) == source.read_bytes(), name

        pkg_info = message_from_bytes(archive.read(f"{INFO}/METADATA"))
        assert not pkg_info.defects and pkg_info.get_all("Metadata-Version") == ["2.1"]
        assert pkg_info.get_all("Name") == [project["name"]] == ["orca5-graphlets"]
        assert pkg_info.get_all("Version") == [project["version"]] == ["0.1.0"]
        assert pkg_info.get_all("Summary") == [project["description"]]
        assert pkg_info.get_all("License") == [project["license"]] == ["MIT"]
        assert pkg_info.get_all("Requires-Python") == [project["requires-python"]] == [">=3.12"]
        assert pkg_info.get_all("Requires-Dist") == project["dependencies"] == ["numpy>=2.0"]
        manifest_info = message_from_bytes(archive.read(f"{INFO}/WHEEL"))
        assert manifest_info.get_all("Wheel-Version") == ["1.0"]
        assert manifest_info.get_all("Root-Is-Purelib") == ["true"]
        assert manifest_info.get_all("Tag") == ["py3-none-any"]

        wheel_record = list(csv.reader(archive.read(record).decode().splitlines(), strict=True))
        assert sorted(row[0] for row in wheel_record) == sorted(names)
        for name, digest, size in wheel_record:
            if name == record:
                assert digest == size == ""
            else:
                data = archive.read(name)
                checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
                assert digest == "sha256=" + checksum.decode() and size == str(len(data)), name
    return payload


def _build_and_install(tmp_path):
    tools = tmp_path / "tools"
    _run(tmp_path, [sys.executable, "-I", "-B", "-m", "venv", str(tools)])
    tools_python = tools / "bin/python"
    stage, dist = tmp_path / "stage", tmp_path / "dist"
    _run(tmp_path, [str(tools_python), "-I", "-B", "-c", builder_source, str(ROOT), str(stage), str(dist)])
    wheel_path, = dist.iterdir()
    assert wheel_path.name == f"{PACKAGE}-0.1.0-py3-none-any.whl"
    payload = _inspect_wheel(wheel_path)
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    installed = tmp_path / "installed"
    assert not installed.exists()
    _run(tmp_path, [
        str(tools_python), "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "install", "--no-index", "--no-deps", "--no-cache-dir", "--no-compile", "--no-build-isolation",
        "--target", str(installed), str(wheel_path),
    ])
    assert installed.resolve().parent == tmp_path.resolve()
    for name, source in payload.items():
        assert (installed / name).read_bytes() == source.read_bytes(), name
    assert (installed / INFO / "INSTALLER").read_text().strip() == "pip"
    receipt = json.loads((installed / INFO / "direct_url.json").read_text())
    assert receipt["url"] == wheel_path.as_uri()
    assert receipt["archive_info"]["hashes"]["sha256"] == digest
    return installed, wheel_path, digest


smoke_source = r"""
import json
import re
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import orca5_graphlets as package
from orca5_graphlets import api, native_build
from orca5_graphlets.graph_csr import build_csr_graph
from orca5_graphlets.oracle import compute_orbits_bruteforce

installed = Path(sys.argv[1]).resolve()
assert installed.parent == Path.cwd() and Path(sys.path[0]).resolve() == installed
package_dir = installed / "orca5_graphlets"
for module, filename in ((package, "__init__.py"), (api, "api.py"), (native_build, "native_build.py")):
    assert Path(module.__file__).resolve() == package_dir / filename
assert package.__version__ == "0.1.0"
assert native_build.NATIVE_DIR.resolve() == package_dir / "_native"

graphs = [
    build_csr_graph(3, [(0, 1), (1, 2)]),
    build_csr_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    build_csr_graph(5, list(combinations(range(5), 2))),
    build_csr_graph(6, [(0, 1), (1, 2), (2, 0), (2, 3), (2, 4)]),
]
cases = [(g, compute_orbits_bruteforce(g)) for g in graphs]
barrier = threading.Barrier(4, timeout=10)

def check(actual, expected):
    assert actual.flags.c_contiguous and actual.dtype == np.int64 and (actual >= 0).all()
    np.testing.assert_array_equal(actual, expected, strict=True)

def worker(graph, expected):
    ptr, adj = graph.indptr.copy(), graph.indices.copy()
    completed = mismatches = 0
    barrier.wait()
    for _ in range(8):
        actual = package.count_orbits_csr(ptr, adj, threads=1)
        mismatches += int(np.count_nonzero(actual != expected))
        check(actual, expected)
        np.testing.assert_array_equal(ptr, graph.indptr, strict=True)
        np.testing.assert_array_equal(adj, graph.indices, strict=True)
        completed += 1
    return dict(thread=threading.get_ident(), calls=completed, mismatches=mismatches)

cache = Path(tempfile.gettempdir()).resolve()
assert cache == Path.cwd() / "engine" and not any(cache.iterdir())
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(worker, *case) for case in cases]
    workers = [future.result() for future in futures]
assert len({w["thread"] for w in workers}) == 4
assert sum(w["calls"] for w in workers) == 32

# The workers must already have published the target before the cache lookup.
target, = cache.rglob("orca5_simd.so")
published = target.stat()
assert target.is_file() and published.st_size > 0
assert re.fullmatch(r"ixapta-orca5-\d+-[0-9a-f]{24}", target.parent.name)
library, _ = native_build.build_engine()
assert library.resolve() == target and target.parent.parent == cache
info = package.get_engine_info()
assert (info.version, info.num_orbits, info.max_degree) == ("0.1.0", 73, 80000)
assert isinstance(info.supported_isas, tuple) and info.supported_isas

edges = [(0, 1), (1, 2), (2, 0)]
graph = build_csr_graph(4, edges)
expected = np.zeros((4, 73), np.int64)
expected[:3, 0] = 2
expected[:3, 3] = 1
check(package.count_orbits_edges(4, edges), expected)
check(package.count_orbits_csr(graph.indptr, graph.indices), expected)
check(package.orbit_count(edges, num_vertices=4), expected)
cached = target.stat()
assert (cached.st_ino, cached.st_mtime_ns) == (published.st_ino, published.st_mtime_ns)
assert set(cache.rglob("*")) == {target.parent, target, target.with_name("compiler.log")}
print(json.dumps(dict(package_origin=str(Path(package.__file__).resolve()),
                      library_origin=str(library.resolve()), workers=workers,
                      search_paths=[str(Path(p).resolve()) for p in sys.path])))
"""


def _installed_smoke(tmp_path, installed):
    cache = tmp_path / "engine"
    cache.mkdir()
    assert not any(cache.iterdir())
    result = json.loads(_run(
        tmp_path, [sys.executable, "-B", "-P", "-s", "-c", smoke_source, str(installed)],
        PYTHONPATH=str(installed), TMPDIR=str(cache),
    ))
    assert str((ROOT / "src").resolve()) not in result["search_paths"]
    assert Path(result["package_origin"]) == installed.resolve() / PACKAGE / "__init__.py"
    library = Path(result["library_origin"])
    assert library.is_relative_to(cache.resolve()) and library.stat().st_size > 0
    assert list(cache.rglob("*.so")) == [library]
    return result


def _check_valid(n, edges, library):
    """Check both APIs and return the orbit columns exercised by this graph."""
    original = np.array(edges, dtype=np.int64).reshape(-1, 2)
    pairs = original.copy()
    graph = build_csr_graph(n, pairs)
    np.testing.assert_array_equal(pairs, original, strict=True)
    simple = sorted({tuple(sorted((u, v))) for u, v in edges if u != v})
    loops = sum(u == v for u, v in edges)
    assert graph.self_loops_removed == loops
    assert graph.duplicates_removed == len(edges) - loops - len(simple)
    assert graph.edge_array().tolist() == [list(pair) for pair in simple]
    if n == 0:
        assert graph.indptr.tolist() == [0] and graph.indices.tolist() == []
    expected = compute_orbits_bruteforce(graph) if n <= 8 else compute_orbits_closed_form(graph)

    def check(actual):
        assert actual.shape == (n, 73) and actual.dtype == np.int64
        assert actual.flags.c_contiguous and (actual >= 0).all()
        np.testing.assert_array_equal(actual, expected, strict=True)

    for _ in range(2):
        check(count_orbits_edges(n, pairs, library_path=library))
        np.testing.assert_array_equal(pairs, original, strict=True)
    for ptr_type, adj_type in product((np.int32, np.int64), repeat=2):
        ptr, adj = graph.indptr.astype(ptr_type), graph.indices.astype(adj_type)
        before_ptr, before_adj = ptr.copy(), adj.copy()
        for _ in range(2):
            check(count_orbits_csr(ptr, adj, num_vertices=n, library_path=library))
            np.testing.assert_array_equal(ptr, before_ptr, strict=True)
            np.testing.assert_array_equal(adj, before_adj, strict=True)
    return expected.any(axis=0)


def _check_rejections(missing, seeded, rng):
    assert not missing.exists()
    rejected = 0

    def reject(ptr, adj, n=None):
        nonlocal rejected
        before_ptr, before_adj = ptr.copy(), adj.copy()
        with pytest.raises(InvalidCsrError):
            count_orbits_csr(ptr, adj, num_vertices=n, library_path=missing)
        np.testing.assert_array_equal(ptr, before_ptr, strict=True)
        np.testing.assert_array_equal(adj, before_adj, strict=True)
        rejected += 1

    for ptr, adj in [
        ([], []),                          # no offsets
        ([1, 1, 2], [1, 0]),              # nonzero start
        ([0, 2, 1, 2], [1, 0]),           # descending offsets
        ([0, 1, 1], [1, 0]),              # incorrect final offset
        ([0, 1, 2], [-1, 0]),
        ([0, 1, 2], [2, 0]),
        ([0, 1, 2], [2**32 + 1, 0]),      # would narrow to a valid neighbor
        ([0, 1, 2], [1 - 2**32, 0]),
        ([0, 2, 4, 6], [2, 1, 0, 2, 0, 1]),  # unsorted but symmetric
        ([0, 2, 4], [1, 1, 0, 0]),        # duplicates in both directions
        ([0, 1, 2, 2], [1, 2]),           # asymmetric
        ([0, 1], [0]),                     # self-loop
    ]:
        reject(np.array(ptr, np.int64), np.array(adj, np.int64))

    ptr, adj = np.array([0, 1, 2], np.int64), np.array([1, 0], np.int32)
    for malformed in (ptr[None, :], ptr.astype(float), np.repeat(ptr, 2)[::2]):
        reject(malformed, adj)
    for malformed in (adj[:, None], adj.astype(float), np.repeat(adj, 2)[::2]):
        reject(ptr, malformed)
    reject(ptr, adj, n=3)

    # Corrupt one position in each seeded graph, including edgeless graphs.
    controls = rejected
    for i, (n, edges) in enumerate(seeded):
        graph = build_csr_graph(n, edges)
        offsets, neighbors = graph.indptr.copy(), graph.indices.astype(np.int64)
        if not neighbors.size or i % 4 == 0:
            offsets[-1] += i + 1
        else:
            j = rng.randrange(neighbors.size)
            if i % 4 == 1:
                neighbors[j] = -1 - i
            elif i % 4 == 2:
                neighbors[j] = n + i
            else:
                neighbors[j] += (i + 1) << 32
        reject(offsets, neighbors)
    assert rejected - controls == len(seeded) >= 32

    bad_vertices, bad_threads = (-1, 2), (0, 65, True)
    for vertex in bad_vertices:
        with pytest.raises(GraphInputError):
            count_orbits_edges(2, [(0, vertex)], library_path=missing)
    for threads in bad_threads:
        with pytest.raises(EngineConfigError):
            count_orbits_csr(ptr, adj, threads=threads, library_path=missing)
    assert not missing.exists()
    return rejected, rejected + len(bad_vertices) + len(bad_threads)


def test_packaging_release(tmp_path):
    before = set(tmp_path.iterdir())
    assert not tmp_path.resolve().is_relative_to(ROOT)
    installed, wheel_path, digest = _build_and_install(tmp_path)
    smoke = _installed_smoke(tmp_path, installed)
    library = Path(smoke["library_origin"])
    workers = smoke["workers"]
    assert len(workers) == len({w["thread"] for w in workers}) == 4
    assert all(w["calls"] == 8 and w["mismatches"] == 0 for w in workers)

    rng = random.Random(SEED)
    seeded = [
        (n, [edge for edge in combinations(range(n), 2) if rng.random() < density])
        for n in range(2, 9) for density in (0.1, 0.25, 0.4, 0.6, 0.75, 0.9)
    ]
    assert len({(n, tuple(edges)) for n, edges in seeded}) >= 32
    covered = np.zeros(73, dtype=bool)
    valid = 0
    for n, edges in seeded:
        covered |= _check_valid(n, edges, library)
        valid += 1
    assert covered.all(), np.flatnonzero(~covered)

    triangle = [(0, 1), (1, 2), (0, 2)]
    controls = [
        (0, []), (1, []), (6, []), (6, [(0, 1), (2, 3), (3, 4)]),
        (3, triangle), (5, list(combinations(range(5), 2))),
        (4, triangle + [(3, 3), (0, 1), (2, 1), (2, 0)]),
    ]
    for n, edges in controls:
        _check_valid(n, edges, library)
        valid += 1
    sizes = []
    for n in BOUNDARIES:
        # A cycle across the last vertex, a triangle at the wrap and a long chord.
        edges = [(i, (i + 1) % n) for i in range(n)] + [(1, n - 1), (0, n // 2)]
        _check_valid(n, edges, library)
        sizes.append(n)
        valid += 1

    rejected_csr, rejected = _check_rejections(tmp_path / "absent.so", seeded, rng)
    _check_valid(2, [(0, 1)], library)
    valid += 1

    bundle = list((installed / PACKAGE / "_native").iterdir())
    assert len(bundle) == 14
    created = set(tmp_path.iterdir()) - before
    manifest_info = {
        "wheel_filename": wheel_path.name,
        "wheel_sha256": digest,
        "installed_package_origin": smoke["package_origin"],
        "native_bundle_count": len(bundle),
        "native_library_origin": str(library),
        "seed": SEED,
        "seeded_cases": len(seeded),
        "orbit_columns_covered": int(covered.sum()),
        "valid_cases": valid,
        "rejected_csr_cases": rejected_csr,
        "rejected_cases": rejected,
        "boundary_sizes": sizes,
        "workers": workers,
        "worker_count": len(workers),
        "concurrent_calls": sum(w["calls"] for w in workers),
        "mismatches": sum(w["mismatches"] for w in workers),
        "state_delta_observed": {installed, wheel_path.parent, library.parent.parent} <= created,
    }
    witness = tmp_path / "packaging_release_witness.json"
    assert not witness.exists()
    witness.write_text(json.dumps(manifest_info, indent=2), encoding="utf-8")
    observed = json.loads(witness.read_text(encoding="utf-8"))
    assert observed == manifest_info and observed["state_delta_observed"] is True
    assert observed["wheel_sha256"] == hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    assert observed["valid_cases"] == len(controls) + len(seeded) + len(BOUNDARIES) + 1
    assert observed["rejected_csr_cases"] == len(seeded) + 19
    assert observed["boundary_sizes"] == BOUNDARIES
    assert observed["concurrent_calls"] == 32 and observed["mismatches"] == 0
