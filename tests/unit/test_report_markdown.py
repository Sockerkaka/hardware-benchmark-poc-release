"""Human-facing output, fixed golden rendering, and untrusted text escaping."""

import pytest

from hardware_benchmark.reports import render_run_markdown, validate_run_report
from tests.support.run_reports import FIXTURES, change, saved_report


@pytest.mark.parametrize("name", ["native_success", "simulated_error", "simulated_partial"])
def test_golden_report(name: str) -> None:
    report = validate_run_report(saved_report(name))
    markdown = render_run_markdown(report)
    assert markdown == (FIXTURES / f"{name}.md").read_text(encoding="utf-8")
    assert render_run_markdown(report) == markdown
    assert markdown.endswith("\n") and not markdown.endswith("\n\n")
    assert "\r" not in markdown
    assert "not an ML training or inference test" in markdown
    assert "Unknown" in markdown


def test_escapes_imported_markdown_html_and_newlines() -> None:
    raw = saved_report()
    raw["warnings"] = ["<script>alert(1)</script> | `code`\r\n[next](https://example.org)"]
    report = validate_run_report(raw)
    markdown = render_run_markdown(report)
    assert "<script>" not in markdown
    assert "&lt;script&gt;" in markdown
    assert "&#124;" in markdown and "&#96;" in markdown
    assert "&#91;next&#93;" in markdown
    assert " / " in markdown


def test_clock_adjustment_and_warning_order() -> None:
    raw = saved_report()
    raw["started_at"] = "2026-10-18T12:00:01Z"
    raw["finished_at"] = "2026-10-18T12:00:00Z"
    raw["warnings"] = ["warning-first", "warning-second"]
    markdown = render_run_markdown(validate_run_report(raw))
    assert "wall clock may have changed" in markdown
    assert markdown.index("warning-first") < markdown.index("warning-second")
    assert "elapsed" not in markdown


def test_valid_large_integer_budget_does_not_overflow_rendering() -> None:
    raw = saved_report("simulated_error")
    change(raw, "requested_configuration.max_input_bytes", 10**400)
    markdown = render_run_markdown(validate_run_report(raw))
    assert f"{10**400:,} bytes" in markdown
