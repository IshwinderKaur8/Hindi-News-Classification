"""Run public software tests using synthetic fixtures only.

The sustained corpus-dependent experiments are intentionally not run.
Run from any working directory with: python scripts/run_ci.py --suite core
For both core and Streamlit tests (the default), omit --suite.
"""

import argparse
import importlib
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CORE_SUITES = (
    "test_phase2.Phase2Tests",
    "test_phase3.Phase3Tests",
    "test_phase4.Phase4Tests",
    "test_phase5.Phase5Tests",
    "test_phase6.ScratchTests",
    "test_phase7.OptimizerTests",
    "test_phase8.RegularizationTests",
    "test_phase9.MetricTests",
    "test_phase9_compat.ArrowRegressionTests",
)
APP_SUITES = (
    "test_phase10.Phase10Tests",
    "test_phase10_premium.PremiumUiTests",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core", "app", "all"), default="all")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
    for key, value in {
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }.items():
        os.environ.setdefault(key, value)

    names = []
    required = []
    if args.suite in ("core", "all"):
        names.extend(CORE_SUITES)
        required.append("pyarrow")
    if args.suite in ("app", "all"):
        names.extend(APP_SUITES)
        required.append("streamlit.testing.v1")

    # A missing package must fail the appropriate job rather than turn a
    # regression test or an entire UI test class into a skip.
    for package in required:
        try:
            importlib.import_module(package)
        except ImportError as exc:
            print(f"Required dependency unavailable: {package}: {exc}", file=sys.stderr)
            return 1

    loader = unittest.TestLoader()
    tests = loader.loadTestsFromNames(names)
    if loader.errors or not tests.countTestCases():
        print("CI test collection failed.", file=sys.stderr)
        for error in loader.errors:
            print(error, file=sys.stderr)
        return 1

    print(f"Collected {tests.countTestCases()} {args.suite} tests.", flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    # Hindi font/RAQM support is an explicitly optional platform capability.
    # Other skips must be investigated, especially Arrow and UI regression tests.
    unexpected_skips = [
        (str(test), reason)
        for test, reason in result.skipped
        if not (
            getattr(test, "_testMethodName", "") == "test_hindi_cloud"
            and reason == "No Hindi font/RAQM"
        )
    ]
    for test, reason in unexpected_skips:
        print(f"Unexpected test skip: {test}: {reason}", file=sys.stderr)
    success = result.wasSuccessful() and not unexpected_skips
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
