"""The HTML viewer consumes saved evidence without ML execution or network assets."""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hardware_benchmark.cli import main
from hardware_benchmark.experiments.rf_comparison import compare
from hardware_benchmark.presentation.rf_assets import SCRIPT
from hardware_benchmark.presentation.rf_html import export_html, render_html
from hardware_benchmark.reports.rf_summary import summarize
from hardware_benchmark.reports.rf_validation import items, obj
from tests.integration.test_rf_comparison import simulation as simulation


def hashes(directory: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.iterdir()
        if p.is_file()
    }


def test_native_shape_values_and_immutable_deterministic_export(
    tmp_path: Path, simulation: None
) -> None:
    directory = tmp_path / "run"
    compare(directory, "simulated-host", "revision")
    before = hashes(directory)
    first, second = tmp_path / "first.html", tmp_path / "second.html"
    summary = export_html(directory, first)
    export_html(directory, second)
    assert first.read_bytes() == second.read_bytes()
    assert hashes(directory) == before
    document = first.read_text(encoding="utf-8")
    match = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', document)
    assert match is not None
    data: object = json.loads(match.group(1))
    assert obj(data)["cases"] == summary["cases"]
    assert "Content-Security-Policy" in document
    assert "connect-src &#x27;none&#x27;" in document
    assert "<script src=" not in document and "<link " not in document
    assert "fetch(" not in SCRIPT and "XMLHttpRequest" not in SCRIPT
    assert "innerHTML" not in SCRIPT and "eval(" not in SCRIPT
    assert "<noscript>" in document
    assert 'aria-live="polite"' in document
    assert 'scope="col"' in document and 'scope="row"' in document


def test_untrusted_strings_cannot_become_markup(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    attack = '</script><img src=x onerror="alert(1)"><script>'
    compare(directory, attack, "revision")
    summary = summarize(directory)
    obj(items(summary["cases"])[0])["reason"] = attack
    document = render_html(summary)
    assert attack not in document
    assert "&lt;img" in document
    assert "\\u003c/script\\u003e" in document
    assert document.count("<script") == 2


def test_failed_case_stays_visible_without_invented_metrics(
    tmp_path: Path, simulation: None
) -> None:
    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    report = next(directory.glob("train-1024-*.json"))
    report.write_text("{}", encoding="utf-8")
    summary = export_html(directory, tmp_path / "failed.html")
    first = obj(items(summary["cases"])[0])
    assert first["status"] == "malformed" and first["stages"] is None
    document = (tmp_path / "failed.html").read_text(encoding="utf-8")
    assert 'data-case="train-1024" disabled' in document
    assert "malformed" in document and "Not available" in document
    assert "2 / 3" in document


def test_all_invalid_empty_chart_and_valid_table(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    for report in directory.glob("train-*.json"):
        report.write_text("{}", encoding="utf-8")
    export_html(directory, tmp_path / "empty.html")
    document = (tmp_path / "empty.html").read_text(encoding="utf-8")
    assert "No valid group" in document and "0 / 3" in document


def test_output_collision_and_bad_source_preserve_files(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    output = tmp_path / "existing.html"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_html(directory, output)
    assert output.read_text() == "keep"
    with pytest.raises(OSError):
        export_html(tmp_path / "missing", tmp_path / "new.html")
    assert not (tmp_path / "new.html").exists()


def test_cli_success_failure_and_syntax(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    assert main(["export-rf-html", str(directory), "--output", str(tmp_path / "report.html")]) == 0
    next(directory.glob("train-1024-*.json")).write_text("{}", encoding="utf-8")
    assert main(["export-rf-html", str(directory), "--output", str(tmp_path / "partial.html")]) == 1
    with pytest.raises(SystemExit) as syntax:
        main(["export-rf-html", str(directory), "--output", str(tmp_path / "wrong.json")])
    assert syntax.value.code == 2


def test_chart_behavior_in_memory(tmp_path: Path, simulation: None) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed only for developer-side JavaScript unit tests")
    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    output = tmp_path / "report.html"
    export_html(directory, output)
    checker = Path(__file__).parents[1] / "support/rf_chart_checks.cjs"
    result = subprocess.run(
        [node, str(checker), str(output)], capture_output=True, text=True, timeout=15, check=False
    )
    assert result.returncode == 0, result.stderr


def test_size_limit_does_not_create_output(
    tmp_path: Path, simulation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hardware_benchmark.presentation import rf_html

    directory = tmp_path / "run"
    compare(directory, "host", "revision")
    monkeypatch.setattr(rf_html, "MAX_HTML_BYTES", 1)
    with pytest.raises(ValueError, match="output limit"):
        export_html(directory, tmp_path / "report.html")
    assert not (tmp_path / "report.html").exists()
