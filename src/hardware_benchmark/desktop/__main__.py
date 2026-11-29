"""Desktop application and private worker entry point."""

import argparse
import multiprocessing
from pathlib import Path


def main(arguments: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Hardware Benchmark desktop")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)
    worker: Path | None = options.worker
    if worker is not None:
        # Windowed Windows executables have no console streams; retain crash tracebacks.
        import contextlib

        from .worker import run_worker

        with (worker / "worker-details.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                return run_worker(worker)
    from .app import main as app_main

    app_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
