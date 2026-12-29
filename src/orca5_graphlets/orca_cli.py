"""The command line and text formats of ORCA, for 5-node graphlets: `orca5 node 5 <in> <out>`.

Run it as `python -m orca5_graphlets.orca_cli node 5 <in> <out>`.
"""

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from orca5_graphlets.api import count_orbits_csr
from orca5_graphlets.engine_modes import IsaMode
from orca5_graphlets.graph_csr import CsrGraph, build_csr_graph
from orca5_graphlets.identities import OrbitMatrixError
from orca5_graphlets.native_build import EngineError
from orca5_graphlets.orbit_catalog import NUM_ORBITS

_HEADER = re.compile(r"[ \t]*([0-9]{1,18})[ \t]+([0-9]{1,18})[ \t]*")
_FOREIGN = re.compile(r"[^0-9 \t\r\n]")


class OrcaFormatError(ValueError):
    """The text is not an ORCA graph."""


def parse_orca_input(text: str) -> CsrGraph:
    """Read `<n> <m>` and then m lines `<u> <v>` with ids in 0..n-1.

    Self-loops and repeated or reversed edges are errors, as in ORCA itself.
    """
    if foreign := _FOREIGN.search(text):
        line = text.count("\n", 0, foreign.start()) + 1
        raise OrcaFormatError(f"line {line}: {foreign.group()!r} is not part of a non-negative integer")
    first, *records = text.rstrip().splitlines() or [""]
    header = _HEADER.fullmatch(first)
    if header is None:
        raise OrcaFormatError("line 1: expected '<number of nodes> <number of edges>'")
    n, m = map(int, header.groups())
    if n > np.iinfo(np.int32).max:
        raise OrcaFormatError(f"line 1: {n} nodes do not fit int32 ids")
    if len(records) != m:
        raise OrcaFormatError(f"line 1 declares {m} edges, but {len(records)} lines follow")
    edges = np.empty((0, 2), np.int64)
    if records:
        try:
            edges = np.loadtxt(records, dtype=np.int64, comments=None, ndmin=2)
        except ValueError as error:
            raise OrcaFormatError(f"malformed edge line: {error}") from error
    if edges.shape != (m, 2):
        raise OrcaFormatError("every edge line must hold exactly two node ids")
    outside = np.flatnonzero((edges >= n).any(axis=1))
    if outside.size:
        raise OrcaFormatError(f"line {outside[0] + 2}: node ids must be between 0 and {n - 1}")
    graph = build_csr_graph(n, edges)
    if graph.self_loops_removed:
        raise OrcaFormatError("self-loops are not allowed")
    if graph.duplicates_removed:
        raise OrcaFormatError("duplicate undirected edges are not allowed")
    return graph


def format_orca_output(orbits: np.ndarray) -> str:
    """One line per node: its 73 counts, separated by single spaces."""
    if orbits.ndim != 2 or orbits.shape[1] != NUM_ORBITS or orbits.dtype != np.int64:
        raise OrbitMatrixError(f"unexpected matrix: {orbits.dtype} {orbits.shape}")
    if (orbits < 0).any():
        raise OrbitMatrixError("negative orbit count")
    return "".join(" ".join(map(str, row.tolist())) + "\n" for row in orbits)


def _write_atomically(path: Path, text: str) -> None:
    """Replace the file in one step. Pipes and devices are written directly."""
    if path.exists() and not path.is_file():
        path.write_text(text, encoding="ascii")
        return
    target = path.resolve()  # keeps a symbolic link in place
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        partial.write_text(text, encoding="ascii")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("orca5", description="Exact 5-node orbit counts.", allow_abbrev=False)
    parser.add_argument("mode", help="node")
    parser.add_argument("size", help="5")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--isa", choices=[mode.value for mode in IsaMode], default=IsaMode.AUTO.value)
    return parser


def run_orca_cli(argv: Sequence[str] | None = None) -> int:
    """Exit status 0, 1 for unusable input or output, or 2 for wrong arguments."""
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        if args.mode != "node":
            parser.error(f"mode {args.mode!r} is not supported: only 'node' orbits are counted")
        if args.size != "5":
            parser.error(f"graphlet size {args.size!r} is not supported: only 5 is")
    except SystemExit as stop:  # argparse has printed the reason
        return int(stop.code or 0)
    try:
        graph = parse_orca_input(args.input.read_text(encoding="utf-8"))
        orbits = count_orbits_csr(graph.indptr, graph.indices, isa=IsaMode(args.isa), threads=args.threads)
        _write_atomically(args.output, format_orca_output(orbits))
    except (OSError, ValueError, EngineError, MemoryError) as error:
        print(f"orca5: error: {error}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_orca_cli())


if __name__ == "__main__":
    main()
