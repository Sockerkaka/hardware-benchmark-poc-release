"""RF experiment evidence and execution; no public CLI or presentation policy."""

import traceback
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from ..benchmarks.ml_runtime import RuntimeUnavailable, load_factory, runtime_metadata, threadpools
from ..benchmarks.random_forest import run_trial, utc_now
from ..datasets.random_forest import InvalidData, create_pools, describe
from ..discovery.report import collect_report
from ..reports.rf_experiment_evidence import STATUSES as STATUSES
from ..reports.rf_experiment_evidence import Outcome as Outcome
from ..reports.rf_experiment_evidence import Status as Status
from ..reports.rf_experiment_evidence import TrialWire as TrialWire
from ..reports.rf_experiment_evidence import digest_file as digest_file
from ..reports.rf_experiment_evidence import outcome as outcome
from ..reports.rf_experiment_evidence import read_manifest as read_manifest
from ..reports.rf_experiment_evidence import read_session as read_session
from ..reports.rf_experiment_evidence import result_record as result_record
from ..reports.rf_experiment_evidence import safe_read as safe_read
from ..reports.rf_experiment_evidence import validate_result as validate_result
from ..reports.rf_validation import fixed, obj, recipe, validate_context, validate_trial
from ..reports.validation import record, text
from ..storage import save_result_json
from .rf_comparison import source_hashes
from .rf_profiles import RFResolvedPlan, RFTrialSlot, validate_plan


class EvidenceWriteError(RuntimeError):
    """A checkpoint could not be persisted; stop rather than start more work."""


def prepare_session(plan: RFResolvedPlan, output: Path, host: str, revision: str) -> None:
    """Persist the validated immutable plan and every attempt before starting a worker."""
    plan = validate_plan(plan.wire())
    text(host, "host_label", nonblank=True)
    text(revision, "source_revision", nonblank=True)
    output.mkdir(parents=True, exist_ok=False)
    save_result_json(plan.wire(), output / "plan.json")
    save_result_json(
        {
            "format": "rf_experiment_session",
            "version": "1.0",
            "session_id": str(uuid4()),
            "created_at": utc_now(),
            "plan_file_sha256": digest_file(output / "plan.json"),
            "host_label": host,
            "source_revision": revision,
            "attempts": [str(uuid4()) for _ in plan.slots],
        },
        output / "session.json",
    )


def persist_result(folder: Path, result: TrialWire) -> Outcome:
    name = f"trial-{result['slot']['index']}.json"
    save_result_json(result, folder / name)
    sha = digest_file(folder / name)
    save_result_json({"sha256": sha}, folder / f"{name}.commit")
    return outcome(result, name, sha)


def finish(folder: Path, session: dict[str, object], outcomes: list[Outcome]) -> dict[str, object]:
    manifest: dict[str, object] = {
        "format": "rf_experiment_manifest",
        "version": "1.0",
        "session_id": session["session_id"],
        "finished_at": utc_now(),
        "outcomes": outcomes,
    }
    save_result_json(manifest, folder / "manifest.json")
    return manifest


def execution_context(session: dict[str, object]) -> dict[str, object]:
    return {
        "host_label": session["host_label"],
        "source_revision": session["source_revision"],
        "source_hashes": source_hashes(),
        "provenance": "native",
        "hardware": collect_report(),
        "runtime": runtime_metadata(),
        "recipe": recipe(),
    }


def execute(folder: Path) -> dict[str, object]:
    """Execute only the saved snapshot. Called by an owned child, or a source test."""
    plan, session, attempts = read_session(folder)
    # Claim exactly once: no retries, overwrites or implicit resume.
    save_result_json({"started_at": utc_now()}, folder / "worker-start.json")
    context = execution_context(session)
    factory = None
    capability_reason: str | None = None
    try:
        factory = load_factory()
        obj(context["runtime"])["threadpools"] = threadpools()
    except RuntimeUnavailable as error:
        capability_reason = str(error)
    validate_context(context)
    save_result_json(context, folder / "context.json")
    pools = None
    datasets: dict[str, object] = {}
    initial_status: Status = "unavailable"
    if factory is not None:
        try:
            if (folder / "cancel.request").exists():
                raise KeyboardInterrupt
            pools = create_pools()
            datasets = {
                "generation_seconds": pools.generation_seconds,
                "training": {
                    str(s.rows): describe(pools.train_x[: s.rows], pools.train_y[: s.rows], 42)
                    for s in plan.slots
                },
                "evaluation": describe(pools.evaluation_x, pools.evaluation_y, 43),
            }
            save_result_json(datasets, folder / "datasets.json")
        except (InvalidData, MemoryError) as error:
            pools = None
            initial_status, capability_reason = "rejected", str(error) or type(error).__name__
        except KeyboardInterrupt:
            pools = None
            initial_status, capability_reason = "not_run", "Cancelled during shared preparation"
    outcomes: list[Outcome] = []
    stopped = False
    for slot, attempt in zip(plan.slots, attempts, strict=True):
        if stopped or (folder / "cancel.request").exists():
            result = result_record(
                plan, session, slot, attempt, "not_run", "pending", "Run stopped"
            )
            stopped = True
        elif pools is None or factory is None:
            result = result_record(
                plan,
                session,
                slot,
                attempt,
                initial_status,
                "preflight",
                capability_reason or "Runtime unavailable",
            )
        else:
            save_result_json({"started_at": utc_now()}, folder / f"start-{slot.index}.json")
            checkpoint_index = 0

            def checkpoint(value: dict[str, object], slot_index: int = slot.index) -> None:
                nonlocal checkpoint_index
                checkpoint_index += 1
                try:
                    save_result_json(
                        value, folder / f"checkpoint-{slot_index}-{checkpoint_index}.json"
                    )
                except OSError as error:
                    raise EvidenceWriteError(str(error)) from error

            def progress(phase: str) -> None:
                if (folder / "cancel.request").exists():
                    raise KeyboardInterrupt

            try:
                expected_training = obj(datasets["training"])[str(slot.rows)]
                if (
                    describe(pools.train_x[: slot.rows], pools.train_y[: slot.rows], 42)
                    != expected_training
                    or describe(pools.evaluation_x, pools.evaluation_y, 43)
                    != datasets["evaluation"]
                ):
                    raise InvalidData("Shared dataset identities changed since preparation")
                measurement = run_trial(
                    pools,
                    slot.rows,
                    factory,
                    text(session["session_id"], "session_id"),
                    context,
                    progress_callback=progress,
                    evidence_callback=checkpoint,
                )
                validate_trial(measurement)
                status = cast(Status, measurement["status"])
                if status == "interrupted":
                    status = "cancelled"
                    stopped = True
                result = result_record(
                    plan,
                    session,
                    slot,
                    attempt,
                    status,
                    text(measurement["phase"], "phase"),
                    cast(str | None, measurement["reason"]),
                    measurement,
                )
            except InvalidData as error:
                result = result_record(
                    plan, session, slot, attempt, "invalid_result", "preparation", str(error)
                )
                stopped = True
            except EvidenceWriteError as error:
                result = result_record(
                    plan, session, slot, attempt, "write_failed", "persistence", str(error)
                )
                stopped = True
            except Exception:
                # Process boundary: preserve programming failures and previously completed phases.
                trace = traceback.format_exc()
                result = interrupted_result(folder, plan, session, slot, attempt, "error", trace)
                stopped = True
        validate_result(result, plan, session, slot, attempt)
        try:
            outcomes.append(persist_result(folder, result))
        except OSError as error:
            outcomes.append(
                outcome(
                    result_record(
                        plan, session, slot, attempt, "write_failed", "persistence", str(error)
                    )
                )
            )
            stopped = True
    return finish(folder, session, outcomes)


def interrupted_result(
    folder: Path,
    plan: RFResolvedPlan,
    session: dict[str, object],
    slot: RFTrialSlot,
    attempt: str,
    status: Literal["error", "interrupted"],
    reason: str,
) -> TrialWire:
    latest: dict[str, object] | None = None
    # Bounded known checkpoint names; never follow arbitrary report paths.
    for index in range(1, 17):
        name = f"checkpoint-{slot.index}-{index}.json"
        if not (folder / name).exists():
            break
        try:
            candidate = obj(safe_read(folder, name))
            candidate.update(status=status, reason=reason, finished_at=utc_now())
            validate_trial(candidate)
            latest = candidate
        except (ValueError, OSError):
            break  # A partial last write cannot invalidate earlier complete checkpoints.
    phase = text(latest["phase"], "phase") if latest else "worker"
    return result_record(
        plan,
        session,
        slot,
        attempt,
        status,
        phase,
        reason,
        latest,
        reason if status == "error" else None,
    )


def recover(folder: Path, *, forced: bool = False) -> dict[str, object]:
    """After the owned process is reaped, retain committed results and expose missing slots."""
    plan, session, attempts = read_session(folder)
    outcomes: list[Outcome] = []
    for slot, attempt in zip(plan.slots, attempts, strict=True):
        name = f"trial-{slot.index}.json"
        if (folder / f"{name}.commit").exists():
            try:
                commit = record(safe_read(folder, f"{name}.commit"), "commit", {"sha256"})
                fixed(commit["sha256"], digest_file(folder / name), "trial.sha256")
                result = validate_result(safe_read(folder, name), plan, session, slot, attempt)
                outcomes.append(outcome(result, name, digest_file(folder / name)))
            except (ValueError, OSError) as error:
                outcomes.append(
                    outcome(
                        result_record(
                            plan,
                            session,
                            slot,
                            attempt,
                            "error",
                            "evidence",
                            f"Invalid committed evidence: {error}",
                        )
                    )
                )
        elif (folder / f"start-{slot.index}.json").exists():
            result = interrupted_result(
                folder,
                plan,
                session,
                slot,
                attempt,
                "interrupted" if forced else "error",
                "Owned worker forcibly stopped"
                if forced
                else "Worker exited without committed result",
            )
            validate_result(result, plan, session, slot, attempt)
            # Recovery record has its own immutable name; never overwrite a partial original.
            recovery = f"recovered-{slot.index}.json"
            save_result_json(result, folder / recovery)
            outcomes.append(outcome(result, recovery, digest_file(folder / recovery)))
        else:
            outcomes.append(
                outcome(
                    result_record(
                        plan,
                        session,
                        slot,
                        attempt,
                        "not_run",
                        "pending",
                        "Worker ended before this slot",
                    )
                )
            )
    if (folder / "manifest.json").exists():
        manifest: dict[str, object] = {
            "format": "rf_experiment_manifest",
            "version": "1.0",
            "session_id": session["session_id"],
            "finished_at": utc_now(),
            "outcomes": outcomes,
        }
        save_result_json(manifest, folder / "recovery-manifest.json")
        return manifest
    return finish(folder, session, outcomes)
