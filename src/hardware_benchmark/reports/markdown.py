"""Deterministic, human-facing Markdown for validated schema 1.0 reports."""

import html
from collections.abc import Iterable
from datetime import datetime

from ..reporting import RunReport

RENDERER_VERSION = "1"


def escape_text(value: object) -> str:
    """Keep imported text literal, including in tables and Markdown links."""
    if value is None:
        return "Unknown"
    escaped = "".join(
        f"&#{ord(character)};"
        if character in "\\`|*_[]{}#!"
        else html.escape(character, quote=True)
        for character in str(value)
    )
    return escaped.replace("\r\n", " / ").replace("\r", " / ").replace("\n", " / ")


def table(headers: tuple[str, ...], rows: Iterable[tuple[object, ...]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(escape_text(item) for item in row) + " |" for row in rows),
        "",
    ]


def seconds(value: float) -> str:
    """Use readable units while retaining original seconds in technical details."""
    if value == 0 or value >= 1:
        return f"{value:.4g} s"
    if value >= 0.001:
        return f"{value * 1_000:.4g} ms"
    if value >= 0.000001:
        return f"{value * 1_000_000:.4g} µs"
    return f"{value * 1_000_000_000:.4g} ns"


def memory(value: int) -> str:
    # Valid configuration budgets are Python integers, with no float-size upper bound.
    if value.bit_length() > 1023:
        return f"{value:,} bytes"
    for divisor, unit in ((1024**3, "GiB"), (1024**2, "MiB"), (1024, "KiB")):
        if value >= divisor:
            return f"{value / divisor:,.3f} {unit} ({value:,} bytes)"
    return f"{value:,} bytes"


def render_run_markdown(report: RunReport) -> str:
    """Render trusted application data; external callers must validate it first."""
    request = report["requested_configuration"]
    outcome = report["benchmark"]
    result = outcome["result"]
    lines = ["# CPU benchmark report", ""]
    if result is not None:
        lines += [
            "**Completed successfully.** The recorded output agrees with its reference calculation.",
            "",
            f"The median time was **{seconds(result['workload']['median_seconds'])}** per call "
            f"across **{result['measured_runs']} measured calls**, using a "
            f"**{request['rows']:,} × {request['columns']:,}** array on the CPU.",
            "",
        ]
    else:
        lines += [
            "**The benchmark did not complete successfully.** No successful timing result is available.",
            "",
            f"Recorded error: {escape_text(outcome['error'])}",
            "",
        ]
    lines += [
        "This is a small NumPy numerical baseline, not an ML training or inference test, "
        "and not an overall computer performance score.",
        "",
        "## What this run measured" if result is not None else "## Requested workload",
        "",
        "The workload squares every number in a float64 array and sums the results. "
        "Timing includes allocating the temporary squared array and converting the sum "
        "to a Python number. Input generation, warmup, and correctness checks are outside "
        "the workload timing.",
        "",
    ]
    lines += table(
        ("Setting", "Value"),
        [
            ("Input shape (rows × columns)", f"{request['rows']:,} × {request['columns']:,}"),
            ("Warmup calls (not measured)", request["warmup_runs"]),
            ("Requested measured calls on the same input", request["measured_runs"]),
            ("Random seed", request["seed"]),
            ("Input memory budget", memory(request["max_input_bytes"])),
            ("Estimated array memory budget", memory(request["max_working_bytes"])),
        ],
    )
    if result is not None:
        timing = result["workload"]
        lines += ["## Timing results", ""]
        lines += table(
            ("Measure", "Time per call"),
            [
                ("Median (middle measurement)", seconds(timing["median_seconds"])),
                ("Mean (arithmetic average)", seconds(timing["mean_seconds"])),
                ("Fastest recorded call", seconds(timing["minimum_seconds"])),
                ("Slowest recorded call", seconds(timing["maximum_seconds"])),
            ],
        )
        lines += [
            "These are repeated calls within one run, not independent experiments. "
            "Small differences can reflect measurement noise or background activity; "
            "this report does not establish a statistically significant speed difference.",
            "",
            "Units: s = seconds; ms = milliseconds; µs = microseconds; ns = nanoseconds. "
            "Displayed summaries are rounded for readability; source JSON retains the recorded values.",
            "",
            f"Input generation took **{seconds(result['dataset_generation']['samples_seconds'][0])}** "
            "(one separately timed observation).",
            "",
            f"Input array: **{memory(result['input_bytes'])}**. "
            f"Estimated input plus temporary array: **{memory(result['estimated_array_working_bytes'])}**. "
            "This estimate is not measured peak process memory.",
            "",
        ]
    hardware = report["hardware"]
    system = hardware["system"]
    software = report["software"]
    lines += ["## Computer and software", ""]
    lines += table(
        ("Item", "Recorded value"),
        [
            ("Operating system", f"{system['operating_system']} {system['os_release']}"),
            ("Architecture", system["architecture"]),
            ("Physical CPU cores", system["physical_cpu_core_count"]),
            ("Logical processors", system["logical_cpu_count"]),
            ("Benchmark application", software["application_version"]),
            ("Python (benchmark)", software["python_version"]),
            ("Python (hardware snapshot)", system["python_version"]),
            ("NumPy", software["numpy_version"]),
            ("Effective runtime thread count", software["effective_thread_count"]),
        ],
    )
    lines += [
        "### Detected devices",
        "",
        "Detection does not establish that a device was used by this benchmark.",
        "",
    ]
    if hardware["devices"]:
        rows: list[tuple[object, ...]] = []
        for device in hardware["devices"]:
            rows.append(
                (
                    device["device_type"].upper(),
                    device["name"],
                    device["manufacturer"],
                    device["device_id"],
                )
            )
        lines += table(("Type", "Name", "Manufacturer", "Snapshot ID"), rows)
    else:
        lines += ["No device records were available in the saved hardware snapshot.", ""]
    lines += ["### Hardware discovery coverage", ""]
    lines += table(
        ("Category", "Status", "Details"),
        [
            (
                category.upper(),
                hardware["collection_results"][category]["status"],
                hardware["collection_results"][category]["message"] or "No additional details",
            )
            for category in sorted(hardware["collection_results"])
        ],
    )
    if not hardware["collection_results"]:
        lines += ["No collection outcomes were recorded.", ""]
    lines += ["## Notes and limitations", ""]
    lines.extend(f"- {escape_text(warning)}" for warning in report["warnings"])
    if not report["warnings"]:
        lines.append("- No warnings were recorded in the source report.")
    if datetime.fromisoformat(report["finished_at"]) < datetime.fromisoformat(report["started_at"]):
        lines.append(
            "- The finish timestamp precedes the start timestamp. The wall clock may have changed; workload timings are reported independently."
        )
    lines += [
        "- Thread environment settings are requests, not proof of the threads used.",
        "- Validation checks the saved report's consistency; it does not independently prove hardware placement or that the measurement occurred.",
        "",
        "## Technical details",
        "",
        "<details>",
        "<summary>Run identity, correctness, hardware details, and individual measurements</summary>",
        "",
    ]
    lines += table(
        ("Field", "Recorded value"),
        [
            ("Run ID", report["run_id"]),
            ("Started (UTC)", report["started_at"]),
            ("Finished (UTC)", report["finished_at"]),
            ("Hardware collected (UTC)", hardware["collected_at"]),
            ("Report schema", report["schema_version"]),
            ("Hardware schema", hardware["schema_version"]),
            ("Markdown renderer", RENDERER_VERSION),
        ],
    )
    if result is not None:
        lines += table(
            ("Workload detail", "Recorded value"),
            [
                ("Name / version", f"{result['benchmark_name']} / {result['benchmark_version']}"),
                ("Backend", result["backend"]),
                ("Requested device", result["requested_device"]),
                ("Recorded actual device", result["actual_device"]),
                ("Precision", result["dtype"]),
                ("Random generator", result["random_generator"]),
                ("Checksum", format(result["checksum"], ".17g")),
                ("Reference checksum", format(result["reference_checksum"], ".17g")),
                ("Relative correctness tolerance", result["validation_relative_tolerance"]),
                ("Absolute correctness tolerance", result["validation_absolute_tolerance"]),
            ],
        )
        lines += ["### Individual workload measurements", ""]
        lines += table(
            ("Call", "Time (seconds)"),
            [
                (index, format(sample, ".17g"))
                for index, sample in enumerate(result["workload"]["samples_seconds"], 1)
            ],
        )
    lines += ["### Thread environment", ""]
    lines += table(
        ("Variable", "Recorded value"),
        [
            (key, value if value is not None else "Not set")
            for key, value in sorted(software["thread_environment"].items())
        ],
    )
    if not software["thread_environment"]:
        lines += ["No thread environment entries were recorded.", ""]
    lines += ["### Device attributes and sources", ""]
    for device in hardware["devices"]:
        lines += [f"**{escape_text(device['device_id'])} — {escape_text(device['name'])}**", ""]
        lines += table(
            ("Attribute", "Recorded value"),
            [(key, value) for key, value in sorted(device["attributes"].items())],
        )
        lines += [
            "Sources: " + (", ".join(escape_text(item) for item in device["sources"]) or "Unknown"),
            "",
        ]
    lines += [
        "</details>",
        "",
        "Derived from a saved JSON report. JSON remains the authoritative record.",
    ]
    return "\n".join(lines) + "\n"
