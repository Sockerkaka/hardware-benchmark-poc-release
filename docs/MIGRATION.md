# Migration from the original project

The standalone proof of concept was imported from the original competition project. This snapshot contains the benchmark code, documentation, and test fixtures.

The original checkout and its uncommitted work were not changed. The source contained 20 modified or untracked files. The uncommitted RF and CNN read-only chapter adapters and their unit tests were copied; the adapters were subsequently changed only to share their identical Metric and Statistics data types. Product scope and safety ideas from the uncommitted MVP delta and project plans were consolidated in [POC_SCOPE.md](POC_SCOPE.md) and [ENGINEERING.md](ENGINEERING.md); the full original documents remain in the original checkout. Their source hashes and the exact copied file list are in [the migration manifest](MIGRATION_MANIFEST.json).

Excluded from the new working tree: historical diary/benchmark artifacts, old research and parallel planning documents, embedded notebooks, obsolete cleanup helper and its dedicated test, old source-local design Markdown, and a manual smoke helper tied to historical diary paths. Existing production Python modules and the small test fixtures remain. Ignored build artifacts, environments and generated run results were not copied. The retained report fixtures include a real historical example and simulated derivatives that preserve some original timings; these small files are required by surviving tests and are not fresh results.

Packaging tools and the portable quickstart are retained as source, but no new portable build is implied. Any newly verified results for the proof of concept should be recorded separately with their actual environment and date.
