"""Known-number, malformed-input and offline-only RF reporting tests."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from hardware_benchmark.benchmarks.cpu_baseline import summarize_timings, timing_to_dict
from hardware_benchmark.experiments import rf_execution as runner
from hardware_benchmark.experiments.rf_profiles import create_profile, read_json, resolve
from hardware_benchmark.presentation.rf_experiment_render import (
    export,
    render_html,
    render_markdown,
    trial_values,
)
from hardware_benchmark.reports.rf_experiment_summary import statistics, summarize
from hardware_benchmark.reports.rf_validation import items, obj
from tests.support.random_forest import FakeForest, context


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def replace_trial(folder: Path, index: int, trial: dict[str, object]) -> None:
    path = folder / f"trial-{index}.json"
    write(path, trial)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    write(folder / f"{path.name}.commit", {"sha256": sha})
    manifest = obj(read_json(folder / "manifest.json"))
    obj(items(manifest["outcomes"])[index - 1])["sha256"] = sha
    write(folder / "manifest.json", manifest)


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def simulated_context(session: dict[str, object]) -> dict[str, object]:
        return context()

    monkeypatch.setattr(runner, "execution_context", simulated_context)
    monkeypatch.setattr(runner, "load_factory", lambda: FakeForest)
    monkeypatch.setattr(runner, "threadpools", lambda: list[object]())
    folder = tmp_path / "evidence"
    runner.prepare_session(
        resolve(create_profile("Fixture", [1024, 4096], 3)), folder, "simulated", "fixture"
    )
    runner.execute(folder)
    for index in range(1, 7):
        trial = obj(read_json(folder / f"trial-{index}.json"))
        measurement = obj(trial["legacy_measurement"])
        stages = obj(measurement["stages"])
        stages["training"] = timing_to_dict(summarize_timings([float(index)]))
        stages["prediction"] = timing_to_dict(
            summarize_timings([index * n / 100 for n in range(1, 6)])
        )
        replace_trial(folder, index, trial)
    return folder


def test_known_statistics_and_measurement_levels(saved: Path) -> None:
    summary = summarize(saved)
    assert len(summary["trials"]) == 6 and summary["coverage"] == {"ok": 6}
    case = summary["cases"][0]
    assert case["observation_indices"] == [1, 3, 5]
    assert case["training_seconds"] == {
        "observations": [1.0, 3.0, 5.0],
        "n": 3,
        "mean": 3.0,
        "median": 3.0,
        "minimum": 1.0,
        "maximum": 5.0,
        "sample_sd": 2.0,
    }
    assert case["prediction_trial_medians_seconds"]["observations"] == [0.03, 0.09, 0.15]
    assert case["prediction_trial_medians_seconds"]["n"] == 3
    assert case["prediction_call_count"] == 15
    assert case["prediction_trial_medians_seconds"]["sample_sd"] == pytest.approx(0.06)
    assert statistics([4.0])["sample_sd"] is None
    assert statistics([])["mean"] is None


def test_offline_regeneration_and_no_source_writes(saved: Path, tmp_path: Path) -> None:
    before = {p.name: p.read_bytes() for p in saved.iterdir()}
    one, two = tmp_path / "one", tmp_path / "two"
    export(saved, one)
    export(saved, two)
    assert {p.name: p.read_bytes() for p in saved.iterdir()} == before
    assert all(
        (one / n).read_bytes() == (two / n).read_bytes()
        for n in ("summary.json", "report.md", "report.html")
    )
    with pytest.raises(FileExistsError):
        export(saved, one)
    with pytest.raises(ValueError, match="outside"):
        export(saved, saved / "exports")
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('sklearn','scipy','hardware_benchmark.experiments.rf_execution','hardware_benchmark.benchmarks.random_forest')):
            raise AssertionError('Offline export imported execution/backend: '+fullname)
sys.meta_path.insert(0, Block())
import hardware_benchmark.discovery.report as discovery
def forbidden(*args, **kwargs):
    raise AssertionError('Offline export attempted current hardware discovery')
discovery.collect_report = forbidden
from pathlib import Path
from hardware_benchmark.presentation.rf_experiment_render import export
export(Path(sys.argv[1]), Path(sys.argv[2]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(saved), str(tmp_path / "offline")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("damage", ["digest", "path", "unknown", "duplicate", "missing", "partial"])
def test_malformed_trial_visible_and_excluded(saved: Path, damage: str) -> None:
    path = saved / "trial-2.json"
    if damage == "digest":
        path.write_text("{}", encoding="utf-8")
    elif damage == "path":
        manifest = obj(read_json(saved / "manifest.json"))
        obj(items(manifest["outcomes"])[1])["report"] = "../outside.json"
        write(saved / "manifest.json", manifest)
    elif damage == "missing":
        path.unlink()
    elif damage == "partial":
        path.write_text('{"format":', encoding="utf-8")
    elif damage == "duplicate":
        path.write_text('{"format":1,"format":2}', encoding="utf-8")
    else:
        trial = obj(read_json(path))
        trial["unrecognized"] = 1
        replace_trial(saved, 2, trial)
    summary = summarize(saved)
    assert summary["trials"][1]["status"] == "invalid_report"
    assert trial_values(summary["trials"][1]) == ("Not available",) * 5
    assert not summary["trials"][1]["included"]
    assert len(summary["trials"]) == 6
    assert sum(c["successful_trials"] for c in summary["cases"]) == 5


def test_incomplete_recovery_does_not_invent_success(saved: Path) -> None:
    (saved / "manifest.json").unlink()
    for index in range(2, 7):
        (saved / f"trial-{index}.json.commit").unlink()
        (saved / f"trial-{index}.json").unlink()
        if index > 2:
            (saved / f"start-{index}.json").unlink()
    before = {p.name: p.read_bytes() for p in saved.iterdir()}
    summary = summarize(saved)
    assert [r["status"] for r in summary["trials"]] == ["ok", "interrupted"] + ["not_run"] * 4
    assert summary["trials"][1]["measurement"] is not None
    assert sum(c["successful_trials"] for c in summary["cases"]) == 1
    assert summary["cases"][0]["training_seconds"]["sample_sd"] is None
    assert before == {p.name: p.read_bytes() for p in saved.iterdir()}


def test_mismatched_context_separates_groups(saved: Path) -> None:
    trial = obj(read_json(saved / "trial-3.json"))
    versions = obj(obj(obj(trial["legacy_measurement"])["context"])["runtime"])
    obj(versions["versions"])["python"] = "different-recorded-runtime"
    replace_trial(saved, 3, trial)
    summary = summarize(saved)
    assert len(summary["groups"]) == 2
    assert summary["trials"][2]["warnings"]
    assert all(
        case["training_seconds"]["n"] < 3 for case in summary["cases"] if case["rows"] == 1024
    )


def test_dataset_identity_mismatch_excludes(saved: Path) -> None:
    trial = obj(read_json(saved / "trial-1.json"))
    obj(obj(trial["legacy_measurement"])["training"])["x_sha256"] = "f" * 64
    replace_trial(saved, 1, trial)
    assert summarize(saved)["trials"][0]["status"] == "invalid_report"


def test_bad_plan_rejected_instead_of_guessed(saved: Path) -> None:
    plan = obj(read_json(saved / "plan.json"))
    plan["version"] = "999"
    write(saved / "plan.json", plan)
    with pytest.raises(ValueError):
        summarize(saved)


def test_rendering_escaping_accessibility_and_no_network(saved: Path) -> None:
    summary = summarize(saved)
    malicious = '</script><img src=x onerror="alert(1)">'
    obj(summary["plan"]["profile"])["name"] = malicious
    summary["trials"][0]["warnings"].append(malicious)
    document = render_html(summary)
    assert malicious not in document
    assert "&lt;img" in document
    assert '<table id="trials">' in document and "<noscript>" in document
    assert 'aria-live="polite"' in document and 'scope="col"' in document
    assert "https://" not in document and "<script src=" not in document
    assert document.count("raw samples and quality</summary>") == 6
    assert "not a confidence interval" in document
    assert "n−1" in document
    markdown = render_markdown(summary)
    assert "one median per trial" in markdown and "Sample SD" in markdown


def test_low_quality_valid_trials_remain_included(saved: Path) -> None:
    trial = obj(read_json(saved / "trial-1.json"))
    measurement = obj(trial["legacy_measurement"])
    quality = obj(measurement["quality"])
    matrix = [list(cast(list[int], row)) for row in cast(list[object], quality["confusion"])]
    quality.update(
        correct=0,
        accuracy=0.0,
        confusion=[[0, sum(matrix[0])], [sum(matrix[1]), 0]],
        accuracy_delta=-float(str(quality["baseline_accuracy"])),
    )
    measurement["warnings"] = ["Accuracy did not exceed the training-majority baseline."]
    replace_trial(saved, 1, trial)
    row = summarize(saved)["trials"][0]
    assert row["included"] and row["warnings"]


@pytest.mark.parametrize(
    "status", ["cancelled", "error", "invalid_result", "not_run", "unavailable"]
)
def test_terminal_failures_never_enter_statistics(saved: Path, status: str) -> None:
    trial = obj(read_json(saved / "trial-2.json"))
    trial.update(status=status, reason="Simulated terminal outcome", phase="evaluation")
    if status in ("not_run", "unavailable"):
        trial["legacy_measurement"] = None
    else:
        measurement = obj(trial["legacy_measurement"])
        measurement.update(
            status="interrupted" if status == "cancelled" else status,
            reason="Simulated terminal outcome",
            phase="evaluation",
        )
    replace_trial(saved, 2, trial)
    manifest = obj(read_json(saved / "manifest.json"))
    obj(items(manifest["outcomes"])[1]).update(
        status=status, reason=trial["reason"], phase="evaluation"
    )
    write(saved / "manifest.json", manifest)
    summary = summarize(saved)
    row = summary["trials"][1]
    assert row["status"] == status and not row["included"]
    assert sum(case["successful_trials"] for case in summary["cases"]) == 5
    assert len(summary["trials"]) == 6


def test_empty_or_missing_context_remains_reportable(saved: Path) -> None:
    (saved / "datasets.json").unlink()
    (saved / "context.json").unlink()
    summary = summarize(saved)
    assert summary["coverage"] == {"invalid_report": 6}
    assert summary["cases"] == []
    assert "No successful compatible observations" in render_html(summary)


def test_chart_script_controls_only_charts(saved: Path, tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable; DOM-double interaction check not executed")
    output = tmp_path / "rendered.html"
    output.write_text(render_html(summarize(saved)), encoding="utf-8")
    checker = Path(__file__).parents[1] / "support/rf_experiment_chart_checks.cjs"
    result = subprocess.run(
        [node, str(checker), str(output)], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr


def test_single_trial_has_no_invented_variation(saved: Path, tmp_path: Path) -> None:
    folder = tmp_path / "single"
    runner.prepare_session(
        resolve(create_profile("Single", [1024], 1)), folder, "simulated", "fixture"
    )
    runner.execute(folder)
    summary = summarize(folder)
    assert summary["varied"] == []
    assert summary["cases"][0]["training_seconds"]["n"] == 1
    assert summary["cases"][0]["training_seconds"]["sample_sd"] is None
    assert "None; one size and one trial" in render_html(summary)
