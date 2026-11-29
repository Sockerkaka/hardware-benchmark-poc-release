# Report fixtures and R1 conformance

`native_success.json` is a real, unchanged schema 1.0 report collected on 2026-10-18
from the development Windows 11 ARM64 host (Snapdragon X1E80100 / Adreno X1-85).
The checkout was clean before M1 work.
Command: `python -m hardware_benchmark --rows 128 --columns 128 --seed 42 --output-dir benchmark_results/m1-evidence`.
Environment: Python 3.14.7 (MSC AMD64 build on the ARM64-reported OS), NumPy 2.5.4,
psutil 7.2.2. This does not establish native ARM instruction execution or other-host support.
The original run ID is retained. Privacy review found no personal paths, usernames,
hostnames, serial numbers, or credentials; no sanitization edits were necessary.

`simulated_error.json` replaces only run identity, outcome, and explanatory warnings.
`simulated_partial.json` replaces identity, removes GPU records, changes GPU discovery
status, and adds warnings. Both are explicitly simulated derivatives, not native failure
evidence. No OOM was induced. CPU timings retained in the partial fixture are native-source
measurements. Provenance belongs here rather than in an extra schema field.

The corresponding `.md` files are reviewed renderer-version-1 golden outputs. They freeze
human-facing wording, section order, numeric presentation, raw-sample order, and newline
policy. Do not regenerate them to conceal a rendering regression.

## Contract-to-case map

| Rule / fields | Executable coverage |
| --- | --- |
| Root/version/identity/timestamps; missing/extra fields | `test_rejects_invalid_fields`, `test_missing_and_extra_root_fields`, `test_legacy_ids_zero_warmups_utc_z_and_clock_adjustment` |
| Hardware 0.1 and nested relationships | Existing discovery validator suite; `test_rejects_invalid_fields`, native/partial fixtures |
| Software types, nullable settings/count | `test_rejects_invalid_fields`, valid native fixture |
| Request integer/range/budgets | `test_rejects_invalid_fields`, `test_integer_numeric_fields_and_exact_memory_budgets` |
| Outcome success/error/nullability | Three fixtures; `test_error_report_requires_message`, `test_error_report_cannot_contain_result` |
| Workload literals, shape, seed, counts, byte/budget agreement | `test_rejects_invalid_fields` parameter cases |
| Timings: finite/nonnegative, count, all summaries, one generation sample | `test_rejects_invalid_fields`, `test_statistical_tolerance_and_even_median`, `test_huge_number_and_statistical_overflow_are_validation_failures` |
| Finite checksum/reference and declared 1e-12 policy | `test_rejects_invalid_fields`, native fixture |
| No mutation/coercion; legacy non-UUID IDs; zero warmups; clock reversal | `test_valid_report_is_preserved`, `test_legacy_ids_zero_warmups_utc_z_and_clock_adjustment` |
| 8 MiB bytes at/over | `test_file_byte_boundary` |
| Depth 32/33 and Python cycles | `test_depth_boundary`, `test_cycle_is_bounded`, `test_invalid_encoding_and_json` |
| 10,000/10,001 container items and samples | `test_container_and_string_limits`, `test_sample_boundary` |
| 100,000/100,001 visited values | `test_total_visited_values_boundary` (keys count as values) |
| 65,536/65,537 string characters | `test_container_and_string_limits`, `test_decoded_resource_limit_has_read_context` |
| UTF-8/BOM, duplicate keys, constants/exponent overflow, syntax | Reader tests, including string-aware delimiter scanning |
| Writer roundtrip, immutable input, native filesystem errors | `test_reads_writer_output_and_preserves_source`, `test_native_filesystem_errors` |
| Escaped text, unknowns, ordered samples/warnings, clock adjustment | Renderer golden cases and dedicated renderer tests |
| Export stdout/file, no execution, collision, malformed input, syntax/help | `tests/integration/test_report_export.py` |

Discovery errors currently identify `hardware` plus the original validator message;
they do not invent deeper field paths. Import resource limits count dictionary keys as
visited values as well as values; depth counts containers with the root at depth one.
