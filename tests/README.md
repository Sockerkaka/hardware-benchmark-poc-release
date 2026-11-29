# Tests and fixtures

Run `python -m pytest -q` in an environment with the project and required test dependencies installed. Optional ML paths require their respective extras; skips and failures must be reported as observed. Tests establish software behavior, not universal device compatibility or benchmark accuracy.

`tests/data` contains small inputs used by the retained tests. The report fixtures include a historical native example and explicitly simulated derivatives; the partial derivative retains original timing values. These are test fixtures, not proof-of-concept performance results or results collected by the new repository. Their detailed provenance is in [the fixture notes](data/reports/README.md). Archived run directories and build artifacts were excluded from the new working tree and remain in the original project.
