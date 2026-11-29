# Proof of concept: command reference

This repository is a local proof of concept using small synthetic workloads, not a validated hardware benchmark or ranking. Run source commands with Python 3.12+ and the relevant dependencies installed. The default numerical example needs NumPy and psutil; RF needs the `ml` extra; the separate CPU CNN needs the `cnn` extra. Review dependency availability for the target machine. Nothing here establishes packaged or cross-platform support.

```powershell
py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
& .\.venv\Scripts\python.exe -m hardware_benchmark --help
& .\.venv\Scripts\python.exe -m hardware_benchmark --rows 128 --columns 128 --output-dir benchmark_results
& .\.venv\Scripts\python.exe -m hardware_benchmark.desktop
```

Choose a new output path; results are local and can contain machine details. The GUI requires Tk and a graphical session; the default launcher uses RF and requires its optional dependencies. CNN and RF remain separate paths. For their actual options use `python -m hardware_benchmark rf-profile --help`, `rf-experiment --help`, `cnn-profile --help` or `cnn-experiment --help`; do not infer a combined session. On an extracted Windows preview, `HardwareBenchmarkCLI.exe --help` shows console commands when included.

For development, run `python -m pytest -q`, `python -m pyright`, `python -m ruff check .` and `python -m ruff format --check .` with an appropriately prepared project environment. See [README](README.md) and [scope](docs/POC_SCOPE.md) for the product boundary. Do not claim an operating system, package or accelerator is supported solely because a source command exists.
