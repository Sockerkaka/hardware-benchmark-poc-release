# Hardware workload proof of concept

A local proof of concept for exploring how a computer runs small, synthetic numerical and machine-learning workloads. It demonstrates the shape of a future hardware benchmarking tool: discover a machine, run a bounded workload, save its outcome, and show the result in a form a person can understand.

**Status:** development prototype. Outputs are observations from defined toy workloads, not a validated benchmark score, a hardware recommendation, or evidence of performance in real applications. Do not use them to rank machines or make purchasing decisions. Device discovery is inventory and does not establish GPU/NPU execution. No network service or upload is needed for local runs.

## What exists in the imported source

The inherited source includes the following separate paths. On 2026-11-11 the standalone source passed its automated suite and the NumPy CPU and RF command-line examples ran locally. The GUI, optional PyTorch CNN and a fresh install or portable build were not independently verified; see [the verification record](docs/VERIFICATION.md).

- Hardware and software discovery plus a small NumPy CPU workload, with saved JSON and offline export.
- CPU random-forest training and prediction on synthetic data, with reports and a desktop flow when its optional ML dependencies are available.
- A separate CPU CNN workflow on synthetic data, with optional runtime and its own output. It does not automatically run after RF.
- A Tk desktop launcher and offline reporting tools. The mixed RF→CNN coordinator and one combined report are **not implemented** in the inherited source.

A previous private build was exercised on a Windows 11 ARM64 host running an AMD64 process. That is historical evidence about the original project's candidate, not a fresh package test of this repository or a guarantee for other machines. The new source checks used Windows 11 and AMD64 Python from an existing environment; platform support, clean installation and feature availability remain separate checks.

## Getting started

Python 3.12 or newer is required. From this repository's root on Windows PowerShell:

```powershell
py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m hardware_benchmark --help
& .\.venv\Scripts\python.exe -m hardware_benchmark --rows 128 --columns 128 --output-dir benchmark_results
```

The last command runs the bounded NumPy CPU example and writes a new local JSON result; it does not run the ML examples. The output location may contain machine details, so review a result before sharing it. Existing files are not intentionally overwritten.

RF, CNN, developer tools and portable packaging use optional dependencies defined in `pyproject.toml`. The desktop launcher requires Tk and the optional dependencies for the selected workload. Optional dependency installation and runtime availability vary by platform; test the exact installation before claiming support. A development launch, once the required dependencies are installed, is:

```powershell
& .\.venv\Scripts\python.exe -m hardware_benchmark.desktop
```

Use a new output directory for a new demonstration. This project does not download models or data automatically, modify power settings, overclock hardware or upload results as part of this proof of concept.

## What is next and what is vision

The immediate target is one simple and visible local flow: choose a fixed workload, start it, see progress and an outcome, then read a compact result. A unified RF→CNN flow is a possible next slice if it can reuse the existing services safely; it is not a present feature or a prerequisite for demonstrating a single working family.

The longer-term product could help engineers and researchers explore how hardware behaves under well-defined ML tasks, and could eventually support richer device coverage, shareable results, a database or webhooks, and a hardware part-picker. Those are **future stakeholder concepts**, not current capabilities, promises, APIs or requirements for this proof of concept.

See [the proof-of-concept scope](docs/POC_SCOPE.md) for the current boundary and [the stakeholder vision](docs/PRODUCT_VISION.md) for possible future value.
