"""Reproduce orbit-counting benchmarks on synthetic fixtures or local edge lists."""

import argparse
from pathlib import Path

from orca5_graphlets import ReproMode, format_repro_markdown, run_repro_benchmark
from orca5_graphlets.benchmark_graphs import EdgeListFormat
from orca5_graphlets.release_verify import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=ReproMode, choices=list(ReproMode), default=ReproMode.OFFLINE_SYNTHETIC)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--format", type=EdgeListFormat, choices=list(EdgeListFormat))
    parser.add_argument("--num-vertices", type=int, help="Declared vertex count, required for OGB CSV")
    parser.add_argument("--orca-bin", type=Path)
    parser.add_argument("--evoke-wrapper", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        report = run_repro_benchmark(
            args.mode, dataset_path=args.dataset, edge_format=args.format, num_vertices=args.num_vertices,
            orca_bin=args.orca_bin, evoke_wrapper=args.evoke_wrapper, threads=args.threads,
            repetitions=args.repetitions,
        )
        if args.json_out is not None:
            write_report(args.json_out, report.to_dict())
    except ValueError as error:
        parser.error(str(error))

    print(format_repro_markdown(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
