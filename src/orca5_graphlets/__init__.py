import orca5_graphlets.adapters as adapters
import orca5_graphlets.api as api
import orca5_graphlets.benchmark_graphs as benchmark_graphs
import orca5_graphlets.engine_modes as engine_modes
import orca5_graphlets.graph_csr as graph_csr
import orca5_graphlets.identities as identities
import orca5_graphlets.native_build as native_build
import orca5_graphlets.oracle as oracle
import orca5_graphlets.orbit_catalog as orbit_catalog
import orca5_graphlets.orca_cli as orca_cli
import orca5_graphlets.release_verify as release_verify
import orca5_graphlets.scalar_baseline as scalar_baseline
import orca5_graphlets.simd_engine as simd_engine
from orca5_graphlets.adapters import (
    AdapterInputError, AddOrbitCounts73, CsrValidationMode, DirectionPolicy, OrbitFeatureScale, OrbitReturnFormat,
    PyGFeatureMode, count_orbits_igraph, count_orbits_networkx, count_orbits_pyg, count_orbits_scipy_csr,
)
from orca5_graphlets.api import EngineInfo, count_orbits_csr, count_orbits_edges, get_engine_info, orbit_count
from orca5_graphlets.engine_modes import BackendMode, EngineConfig, IsaMode, detect_supported_isas
from orca5_graphlets.identities import check_graphlet_identities
from orca5_graphlets.native_build import build_engine, run_sanitizer_gate
from orca5_graphlets.oracle import compute_orbits_bruteforce, compute_orbits_closed_form
from orca5_graphlets.orca_cli import OrcaFormatError, format_orca_output, parse_orca_input, run_orca_cli
from orca5_graphlets.release_verify import (
    RegressionCheckRow, RegressionGateReport, RegressionSuiteMode, ReproBenchmarkReport, ReproGraphRow,
    ReproMode, format_repro_markdown, run_repro_benchmark, verify_package_regression,
)
from orca5_graphlets.scalar_baseline import run_scalar_baseline
from orca5_graphlets.simd_engine import count_orbits_simd

__version__ = "0.1.0"

__all__ = ["__version__", "benchmark_graphs", "graph_csr", "identities", "oracle", "orbit_catalog", "scalar_baseline"]
__all__ += ["check_graphlet_identities", "compute_orbits_bruteforce", "compute_orbits_closed_form", "run_scalar_baseline"]
__all__ += ["engine_modes", "native_build", "simd_engine", "BackendMode", "EngineConfig", "IsaMode"]
__all__ += ["build_engine", "count_orbits_simd", "detect_supported_isas", "run_sanitizer_gate"]
__all__ += ["api", "EngineInfo", "count_orbits_csr", "count_orbits_edges", "get_engine_info", "orbit_count"]
__all__ += ["adapters", "AdapterInputError", "AddOrbitCounts73", "CsrValidationMode", "DirectionPolicy"]
__all__ += ["OrbitFeatureScale", "OrbitReturnFormat", "PyGFeatureMode", "count_orbits_igraph"]
__all__ += ["count_orbits_networkx", "count_orbits_pyg", "count_orbits_scipy_csr"]
__all__ += ["orca_cli", "OrcaFormatError", "format_orca_output", "parse_orca_input", "run_orca_cli"]
__all__ += ["release_verify", "RegressionCheckRow", "RegressionGateReport", "RegressionSuiteMode"]
__all__ += ["ReproBenchmarkReport", "ReproGraphRow", "ReproMode", "format_repro_markdown"]
__all__ += ["run_repro_benchmark", "verify_package_regression"]
