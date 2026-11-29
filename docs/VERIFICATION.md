# Proof-of-concept verification record

Date: 2026-11-11. These are checks of the standalone source checkout after pruning and proof-of-concept wording changes. They establish behavior on the checked environment only; they are not general benchmark accuracy, hardware compatibility, release acceptance, or an independent installation or portable-build certification.

## Environment

Windows 11 (`10.0.26200`); 64-bit AMD64 Python 3.14.7. The checks used the original project's existing Python environment and dependencies, with `PYTHONPATH` explicitly set to this repository's `src`. The loaded `hardware_benchmark` path was verified to point into this standalone checkout. The new repository does not have its own `.venv`; a clean installation of its dependency sets was not checked. PyTorch was not installed in this environment, so optional PyTorch CNN execution was not independently run.

## Checks performed

- `python -m pytest -q` with a dedicated writable temporary directory: **579 passed** after the source changes. This includes the retained RF/CNN chapter adapter tests; tests include simulated cases and do not establish other-machine compatibility.
- `python -m ruff check .`: passed. `python -m ruff format --check .`: passed, 137 files checked.
- `python -m pyright --pythonpath <existing project interpreter>`: zero errors. Pyright noted that a local `.venv` was absent and used the explicitly supplied interpreter.
- `python -m hardware_benchmark --rows 128 --columns 128 --output-dir <new path>`: completed the bounded local NumPy CPU example and wrote JSON. `python -m hardware_benchmark export <that JSON> --output <new path>` reopened it and wrote Markdown. The result is not a general CPU score.
- `python -m hardware_benchmark compare-rf --host-label poc-local --source-revision uncommitted-poc --output-dir <new path>`: the local synthetic RF example completed its three configured cases and wrote saved evidence and summary. `python -m hardware_benchmark export-rf-html <saved directory> --output <new path>` generated an offline HTML report; the proof-of-concept notice was confirmed in its text. It was not manually reviewed in a browser.
- Invalid CPU rows (`--rows 0`) were rejected with exit code 2. No general fault, stop or recovery guarantee is implied by that one error check.

Actual run outputs were stored outside the new repository, under the local workspace, and were not added to Git. The default desktop GUI was not manually exercised; the optional PyTorch CNN, a fresh dependency installation, extracted portable build, accelerator placement, other operating systems and other machines were not verified. The retained `tests/data` fixtures include older historical data and are not fresh run evidence.
