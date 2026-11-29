"""Shared frozen launch routing; both executables use the same services and bundle."""

import contextlib
import multiprocessing
import sys
from pathlib import Path


def main(arguments: list[str] | None = None, *, console: bool | None = None) -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:] if arguments is None else arguments
    if args and args[0] == "--torch-cnn-worker":
        from .experiments.torch_execution import main as cnn_worker

        return cnn_worker(args[1:])
    if args and args[0] == "--rf-worker":
        if len(args) != 2:
            return 2
        from .experiments.rf_worker import main as worker_main

        folder = Path(args[1])
        with (folder / "frozen-worker.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                return worker_main([str(folder)])
    if console is None:
        console = Path(sys.executable).stem == "HardwareBenchmarkCLI"
    if console:
        from .cli import main as cli_main

        return cli_main(args)
    from .desktop.__main__ import main as desktop_main

    return desktop_main(args)
