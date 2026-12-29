import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import orca5_graphlets as package
from orca5_graphlets import (
    RegressionSuiteMode, ReproMode, format_repro_markdown, run_repro_benchmark, verify_package_regression,
)
from orca5_graphlets.benchmark_graphs import DegreeProfile, generate_synthetic

ROOT = Path(__file__).resolve().parents[1]
NATIVE_FILES = {path for path in (ROOT / "native").iterdir() if path.suffix in (".hpp", ".cpp", ".cu")}
BUNDLED = {path.name: path.read_bytes() for path in (*NATIVE_FILES, ROOT / "CMakeLists.txt")}


def test_thread_limit_is_64():
    for threads in (1, 16, 64):
        assert package.EngineConfig(threads=threads).threads == threads
    for threads in (0, 65, True):
        with pytest.raises(package.engine_modes.EngineConfigError):
            package.EngineConfig(threads=threads)

    graph = generate_synthetic(next(iter(DegreeProfile)), 300, 7).graph
    expected = package.run_scalar_baseline(graph).orbits
    assert expected.any()
    for threads in (16, 64):
        actual = package.count_orbits_simd(graph, package.EngineConfig(threads=threads)).orbits
        assert np.array_equal(actual, expected)

    report = run_repro_benchmark(ReproMode.OFFLINE_SYNTHETIC, threads=16, repetitions=1)
    assert report.passed is True and report.threads == 16 and report.rows
    assert all(row.mismatches == 0 for row in report.rows)


class FakeBuildPy:
    """The parts of setuptools' build_py that BuildPyWithNative extends."""

    def __init__(self, build_lib):
        self.build_lib, self.module = str(build_lib), Path(build_lib, "orca5_graphlets", "__init__.py")

    def run(self):
        self.module.parent.mkdir(parents=True)
        self.module.touch()

    def get_outputs(self, include_bytecode=1):
        return [str(self.module)]


def test_build_py_bundles_native_sources(tmp_path):
    # Not "__main__", so setuptools is not imported.
    helpers = runpy.run_path(str(ROOT / "setup.py"), run_name="setup_helpers")
    assert {path.name for path in helpers["collect_native_sources"](ROOT)} == set(BUNDLED)
    copied = helpers["copy_native_sources"](ROOT, tmp_path / "plain")
    assert {Path(path).name: Path(path).read_bytes() for path in copied} == BUNDLED
    with pytest.raises(FileNotFoundError):
        helpers["collect_native_sources"](tmp_path)

    command = helpers["make_build_py_class"](FakeBuildPy)(tmp_path / "lib")
    command.run()
    bundle = command.module.parent / "_native"
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == BUNDLED
    outputs = command.get_outputs()
    assert len(outputs) == len(set(outputs))
    assert set(outputs) == {str(command.module), *(str(path) for path in bundle.iterdir())}
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "CMakeLists.txt" in manifest and "recursive-include native *" in manifest


def test_native_dir_resolution(tmp_path):
    native_build = package.native_build
    assert native_build.NATIVE_DIR == native_build._resolve_native_dir() == ROOT / "native"
    assert package.scalar_baseline.NATIVE_DIR == native_build.NATIVE_DIR

    module = tmp_path.resolve() / "lib" / "site-packages" / "orca5_graphlets" / "native_build.py"
    checkout, packaged = module.parents[2] / "native", module.parent / "_native"
    assert native_build._resolve_native_dir(module) == checkout  # neither exists
    shutil.copytree(ROOT / "native", packaged)
    assert native_build._resolve_native_dir(str(module)) == packaged
    shutil.copytree(ROOT / "native", checkout)
    assert native_build._resolve_native_dir(module) == checkout


def test_fast_regression_and_negative_control():
    report = verify_package_regression(RegressionSuiteMode.FAST_GATE)
    assert report.passed is True, report.to_dict()
    assert report.mismatches == report.adapter_mismatches == 0
    assert report.graphlets_passed == 29
    assert report.bit_exact and report.orca_cli_passed
    assert report.speedup_vs_scalar >= 1.5
    supported = set(package.detect_supported_isas())
    for row in report.rows:
        assert row.edge_base_passed and row.local_passed
        assert row.sha256 == row.threaded_sha256
        assert set(dict(row.forced_isa_sha256)) == supported
        assert all(digest == row.sha256 for _, digest in row.forced_isa_sha256)

    injected = 0

    def corrupt_one_cell(graph, **settings):
        nonlocal injected
        orbits = package.orbit_count(graph, **settings)
        if injected == 0:
            orbits[0, 0] += 1
            injected += 1
        return orbits

    negative = verify_package_regression(RegressionSuiteMode.FAST_GATE, engine_fn=corrupt_one_cell)
    assert injected == 1
    assert negative.passed is False
    assert negative.mismatches == 1
    assert negative.bit_exact is False


def test_offline_reproduction():
    report = run_repro_benchmark(ReproMode.OFFLINE_SYNTHETIC, repetitions=1)
    assert report.passed is True
    assert report.rows
    for row in report.rows:
        assert row.provenance == "synthetic_degree_matched"
        assert row.orca_status == row.evoke_status == "not_measured"
        assert row.orca_ms is None and row.evoke_ms is None
        assert row.graphlets_passed == 29 and row.mismatches == 0
        assert re.fullmatch(r"[a-f0-9]{64}", row.sha256)
        assert min(row.engine_1t_ms, row.engine_threads_ms, row.scalar_ms) > 0
    table = format_repro_markdown(report)
    lines = table.splitlines()
    assert len(lines) == len(report.rows) + 2
    assert all(line.count("|") == lines[0].count("|") for line in lines)
    assert table.count("not_measured") == 2 * len(report.rows)
    assert json.loads(json.dumps(report.to_dict())) == report.to_dict()


def test_packaging_files_and_examples():
    for name in ("README.md", "LICENSE", "CMakeLists.txt", "benchmarks/repro_vs_orca_evoke.py",
                 "benchmarks/verify_package_regression.py"):
        assert (ROOT / name).is_file()
    assert not (ROOT / "benchmarks" / "__init__.py").exists()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("PP-Pathways", "facebook_combined", "com-DBLP"):
        assert f"| {name} |" in readme
    for symbol in ("orbit_count", "count_orbits_csr", "count_orbits_edges", "count_orbits_networkx",
                   "count_orbits_scipy_csr", "count_orbits_igraph", "AddOrbitCounts73"):
        assert f"{symbol}(" in readme
    assert "224.3 ms" in readme and "54.2 ms" in readme and "248.8 ms" in readme
    assert "cmake -B build && cmake --build build" in readme
    assert "orca_cli node 5 input.in output.out" in readme
    assert not re.search(r"/(?:home|mnt|Users|tmp)/|[\w.+-]+@[\w.-]+\.\w+", readme)


def test_standalone_entrypoints(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for script, expected, switches in (
        ("verify_package_regression.py", 0, []),
        ("verify_package_regression.py", 1, ["--min-speedup", "1000000"]),
        ("repro_vs_orca_evoke.py", 0, ["--repetitions", "1"]),
    ):
        output, previous = tmp_path / "report.json", tmp_path / "previous.json"
        output.write_text('{"old": true}', encoding="utf-8")
        # A hard link to the old inode detects rewriting in place.
        previous.hardlink_to(output)
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "benchmarks" / script), *switches, "--json-out", str(output)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        assert json.loads(output.read_text(encoding="utf-8"))["passed"] is (expected == 0)
        assert previous.read_text(encoding="utf-8") == '{"old": true}'
        assert sorted(entry.name for entry in tmp_path.iterdir()) == ["previous.json", "report.json"]
        previous.unlink()
