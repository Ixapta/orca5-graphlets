"""Run the packaged orbit regression gate from a source checkout."""

import argparse
from pathlib import Path

from orca5_graphlets import RegressionSuiteMode, verify_package_regression
from orca5_graphlets.release_verify import write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=RegressionSuiteMode, choices=list(RegressionSuiteMode),
                        default=RegressionSuiteMode.FAST_GATE)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-speedup", type=float, default=1.5)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        report = verify_package_regression(args.mode, threads=args.threads, min_speedup_vs_scalar=args.min_speedup)
        if args.json_out is not None:
            write_report(args.json_out, report.to_dict())
    except ValueError as error:
        parser.error(str(error))

    status = "PASS" if report.passed else "FAIL"
    print(f"{status} | {report.mismatches} orbit mismatches | {report.graphlets_passed}/29 identities | "
          f"bit exact {report.bit_exact} | ORCA CLI {report.orca_cli_passed} | "
          f"scalar speedup {report.speedup_vs_scalar:.2f}x (floor {report.min_speedup_vs_scalar:g}x)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
