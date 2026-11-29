"""Saved evidence validation, comparison grouping and deterministic rendering."""

import json
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from hardware_benchmark.experiments import cpu_comparison as runner
from hardware_benchmark.reports.comparison import (
    read_comparison_json,
    read_manifest,
    read_plan,
    render_comparison,
    safe_report_path,
    summarize_comparison,
)
from tests.support.comparisons import simulated_run
from tests.support.run_reports import change


@pytest.fixture
def comparison(tmp_path: Path) -> Path:
    with patch.object(runner, "collect_run", side_effect=simulated_run):
        directory, success = runner.run_comparison(tmp_path, "fixture-host", provenance="simulated")
    assert success
    return directory


def rewrite(path: Path, field: str, value: object) -> None:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    # Mutation of intentionally invalid external JSON stays at an object boundary.
    data = cast(dict[str, object], raw)
    change(data, field, value)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_size_differences_share_group_and_raw_samples_remain(comparison: Path) -> None:
    first = summarize_comparison(comparison)
    second = summarize_comparison(comparison)
    assert first == second
    assert [row["group"] for row in first["rows"]] == [1, 1, 1]
    assert first["conditions"][0]["placement"] == "declared_cpu_known_backend"
    for row in first["rows"]:
        assert row["report"] is not None
        result = row["report"]["benchmark"]["result"]
        assert result is not None and len(result["workload"]["samples_seconds"]) == 5
    assert render_comparison(first) == render_comparison(second)


@pytest.mark.parametrize(
    "field,value",
    [
        ("software.numpy_version", "different"),
        ("software.thread_environment.OMP_NUM_THREADS", "4"),
        ("hardware.system.os_release", "different"),
        ("hardware.system.architecture", "different"),
    ],
)
def test_held_fixed_mismatches_are_separate(comparison: Path, field: str, value: object) -> None:
    rewrite(comparison / "runs/case-2.json", field, value)
    summary = summarize_comparison(comparison)
    assert [row["group"] for row in summary["rows"]] == [1, 2, 1]
    assert "differs from group 1" in (summary["rows"][1]["reason"] or "")


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "wrong-id"),
        ("benchmark.result.workload.mean_seconds", 98765),
        ("benchmark.result.actual_device", "gpu"),
        ("requested_configuration.seed", 99),
    ],
)
def test_invalid_report_never_contributes(comparison: Path, field: str, value: object) -> None:
    rewrite(comparison / "runs/case-2.json", field, value)
    row = summarize_comparison(comparison)["rows"][1]
    assert row["status"] == "invalid_report"
    assert row["group"] is None and row["report"] is None
    assert row["reason"]


def test_missing_report_is_visible(comparison: Path) -> None:
    (comparison / "runs/case-2.json").unlink()
    summary = summarize_comparison(comparison)
    assert [row["status"] for row in summary["rows"]] == ["ok", "invalid_report", "ok"]


@pytest.mark.parametrize(
    "reference",
    [
        "../outside.json",
        "/outside.json",
        "C:/outside.json",
        "runs\\case.json",
        "runs/../case.json",
        "runs//case.json",
        "./case.json",
    ],
)
def test_reference_traversal_rejected(tmp_path: Path, reference: str) -> None:
    with pytest.raises(ValueError, match="reference"):
        safe_report_path(tmp_path, reference)


def test_manifest_identity_duplicates_and_paths_rejected(comparison: Path) -> None:
    path = comparison / "manifest.json"
    original = path.read_text(encoding="utf-8")
    # Valid documents are modified at the external JSON boundary on purpose.
    for defect in ("identity", "duplicate", "path", "order", "extra"):
        decoded: object = json.loads(original)
        assert isinstance(decoded, dict)
        data = cast(dict[str, object], decoded)
        outcomes = cast(list[dict[str, object]], data["outcomes"])
        if defect == "identity":
            data["comparison_id"] = "wrong"
        elif defect == "duplicate":
            outcomes[1]["run_id"] = outcomes[0]["run_id"]
        elif defect == "path":
            outcomes[0]["report"] = "../outside.json"
        elif defect == "order":
            outcomes.reverse()
        else:
            outcomes[0]["reason"] = "extra field"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            summarize_comparison(comparison)


def test_plan_configuration_and_provenance_validation(comparison: Path) -> None:
    path = comparison / "plan.json"
    original = path.read_text(encoding="utf-8")
    for field, value in (("policy_id", "other"), ("provenance", "unknown"), ("host_label", "")):
        path.write_text(original, encoding="utf-8")
        rewrite(path, field, value)
        with pytest.raises(ValueError):
            read_plan(path)


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":NaN}', b"\xff", b"[" * 33 + b"]" * 33])
def test_bad_json_is_bounded_and_rejected(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        read_comparison_json(path)


def test_file_size_limit(tmp_path: Path) -> None:
    path = tmp_path / "large.json"
    path.write_bytes(b" " * (8 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="limit"):
        read_comparison_json(path)


def test_imported_text_is_escaped(comparison: Path) -> None:
    rewrite(comparison / "plan.json", "host_label", "<script>|[link](bad)\nnext")
    markdown = render_comparison(summarize_comparison(comparison))
    assert "<script>" not in markdown
    assert "&lt;script&gt;" in markdown and "&#124;" in markdown


@pytest.mark.parametrize(
    "defect", ["missing", "boolean", "resolved", "reason", "duplicate", "extra", "timestamp"]
)
def test_plan_relationships_are_checked(comparison: Path, defect: str) -> None:
    path = comparison / "plan.json"
    plan = read_plan(path)
    if defect == "missing":
        plan["cases"].pop()
    elif defect == "boolean":
        # Re-encode external JSON to exercise a wrong scalar type.
        raw = path.read_text().replace('"rows": 128', '"rows": true', 1)
        path.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            read_plan(path)
        return
    elif defect == "resolved":
        plan["cases"][0]["resolved_configuration"] = None
    elif defect == "reason":
        plan["cases"][0]["rejection_reason"] = "invented rejection"
    elif defect == "duplicate":
        plan["cases"][1]["case_id"] = plan["cases"][0]["case_id"]
    elif defect == "extra":
        altered: dict[str, object] = dict(plan)
        altered["extra"] = 1
        path.write_text(json.dumps(altered), encoding="utf-8")
        with pytest.raises(ValueError):
            read_plan(path)
        return
    else:
        plan["started_at"] = "not-a-timestamp"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError):
        read_plan(path)


@pytest.mark.parametrize("defect", ["stopped", "rejected", "same-path", "status", "empty-reason"])
def test_manifest_outcome_relationships(comparison: Path, defect: str) -> None:
    path = comparison / "manifest.json"
    plan = read_plan(comparison / "plan.json")
    manifest = read_manifest(path, plan)
    if defect in ("stopped", "rejected", "empty-reason"):
        manifest["outcomes"][0] = {
            "case_id": plan["cases"][0]["case_id"],
            "status": "rejected" if defect == "rejected" else "not_run",
            "reason": "" if defect == "empty-reason" else "Stopped",
        }
    else:
        first, second = manifest["outcomes"][:2]
        assert first["status"] == "ok" and second["status"] == "ok"
        if defect == "same-path":
            second["report"] = first["report"]
        else:
            second["status"] = "error"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    if defect == "status":
        assert summarize_comparison(comparison)["rows"][1]["status"] == "invalid_report"
    else:
        with pytest.raises(ValueError):
            summarize_comparison(comparison)


def test_cpu_identity_change_separates_group(comparison: Path) -> None:
    from hardware_benchmark.reports.reader import read_run_report

    path = comparison / "runs/case-2.json"
    report = read_run_report(path)
    cpu = next(item for item in report["hardware"]["devices"] if item["device_type"] == "cpu")
    cpu["name"] = "Different fixture CPU"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert [row["group"] for row in summarize_comparison(comparison)["rows"]] == [1, 2, 1]
