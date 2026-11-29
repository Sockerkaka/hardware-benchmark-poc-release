"""Private source-worker dispatch for the shared RF execution service."""

import sys
import traceback
from pathlib import Path

from .rf_execution import execute


def main(arguments: list[str] | None = None) -> int:
    args = sys.argv[1:] if arguments is None else arguments
    if len(args) != 1:
        return 2
    try:
        execute(Path(args[0]))
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
