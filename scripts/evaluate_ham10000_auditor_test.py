from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="One-time, explicitly authorized HAM10000 test evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--authorize-test-and-evaluate",
        action="store_true",
        help="Explicit authorization required before test labels may be loaded.",
    )
    args = parser.parse_args()
    if not args.authorize_test_and_evaluate:
        raise PermissionError(
            "Test evaluation is locked. Supply --authorize-test-and-evaluate only after explicit authorization."
        )
    raise PermissionError(
        "Test evaluation is intentionally not implemented in this Phase 3 run. "
        "Authorize and implement a one-time evaluation protocol in a future approved operation."
    )


if __name__ == "__main__":
    main()
