"""Fixed serial RF comparison with durable plans and retained failed attempts."""

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from ..benchmarks.ml_runtime import RuntimeUnavailable, load_factory, runtime_metadata, threadpools
from ..benchmarks.random_forest import run_trial, utc_now
from ..datasets.random_forest import SIZES, InvalidData, create_pools
from ..discovery.report import collect_report
from ..reports.rf_summary import export_summary, file_digest
from ..reports.rf_validation import (
    digest,
    obj,
    recipe,
    validate_manifest,
    validate_plan,
    validate_trial,
)
from ..storage import save_result_json


def source_hashes() -> dict[str, object]:
    package = Path(__file__).resolve().parents[1]
    if getattr(sys, "frozen", False):
        value: object = json.loads((package / "build-info.json").read_text(encoding="utf-8"))
        hashes = obj(obj(value)["source_hashes"])
        if not hashes:
            raise ValueError("Bundled source identity is missing")
        for key, sha in hashes.items():
            digest(sha, key)
        return hashes
    return {
        path.relative_to(package.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }


def no_report(rows: int, status: str, reason: str) -> dict[str, object]:
    return {
        "case_id": f"train-{rows}",
        "status": status,
        "reason": reason,
        "report": None,
        "sha256": None,
        "trial_id": None,
    }


def compare(
    output: Path,
    host_label: str,
    source_revision: str,
    *,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, object]:
    if not host_label.strip() or not source_revision.strip():
        raise ValueError("Host label and source revision must be nonblank")
    output.mkdir(parents=True, exist_ok=False)
    comparison_id = str(uuid4())
    if progress_callback is not None:
        progress_callback("runtime")
    runtime = runtime_metadata()
    factory = None
    unavailable = None
    try:
        factory = load_factory()
        runtime["threadpools"] = threadpools()
    except RuntimeUnavailable as error:
        unavailable = str(error)
    if progress_callback is not None:
        progress_callback("discovery")
    context: dict[str, object] = {
        "host_label": host_label,
        "source_revision": source_revision,
        "source_hashes": source_hashes(),
        "provenance": "native",
        "hardware": collect_report(),
        "runtime": runtime,
        "recipe": recipe(),
    }
    plan: dict[str, object] = {
        "format": "rf_training_plan",
        "version": "1.0",
        "comparison_id": comparison_id,
        "created_at": utc_now(),
        "context": context,
        "cases": [{"case_id": f"train-{n}", "rows": n} for n in SIZES],
    }
    validate_plan(plan)
    save_result_json(plan, output / "plan.json")
    outcomes: list[dict[str, object]] = []
    generation: float | None = None
    pools = None
    if factory is None:
        outcomes = [
            no_report(n, "unavailable", unavailable or "ML runtime unavailable") for n in SIZES
        ]
    else:
        try:
            if progress_callback is not None:
                progress_callback("generation")
            pools = create_pools()
            generation = pools.generation_seconds
        except (InvalidData, MemoryError, OSError) as error:
            outcomes = [no_report(n, "rejected", str(error) or type(error).__name__) for n in SIZES]
        except KeyboardInterrupt:
            outcomes = [
                no_report(n, "not_run", "Interrupted during shared data preparation") for n in SIZES
            ]
    if pools is not None and factory is not None:
        stopped = False
        for rows in SIZES:
            if stopped:
                outcomes.append(
                    no_report(rows, "not_run", "Stopped after interrupted or unsaved attempt")
                )
                continue
            if progress_callback is None:
                trial = run_trial(pools, rows, factory, comparison_id, context)
            else:

                def phase_progress(phase: str, case_rows: int = rows) -> None:
                    progress_callback(f"{case_rows}:{phase}")

                trial = run_trial(
                    pools, rows, factory, comparison_id, context, progress_callback=phase_progress
                )
            validate_trial(trial)
            reference = f"{trial['case_id']}-{trial['trial_id']}.json"
            try:
                save_result_json(trial, output / reference)
                sha = file_digest(output / reference)
            except OSError as error:
                outcomes.append(no_report(rows, "write_failed", str(error)))
                stopped = True
                continue
            outcomes.append(
                {
                    "case_id": trial["case_id"],
                    "status": trial["status"],
                    "reason": trial["reason"],
                    "report": reference,
                    "sha256": sha,
                    "trial_id": trial["trial_id"],
                }
            )
            stopped = trial["status"] == "interrupted"
    manifest: dict[str, object] = {
        "format": "rf_training_manifest",
        "version": "1.0",
        "comparison_id": comparison_id,
        "finished_at": utc_now(),
        "generation_seconds": generation,
        "outcomes": outcomes,
    }
    validate_manifest(manifest, plan)
    save_result_json(manifest, output / "manifest.json")
    return export_summary(output, output, create=False)
