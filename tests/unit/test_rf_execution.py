"""Simulated models/faults; these tests are not native hardware verification."""

from pathlib import Path
from typing import cast

import pytest

from hardware_benchmark.benchmarks.ml_runtime import RuntimeUnavailable
from hardware_benchmark.datasets.random_forest import Pools
from hardware_benchmark.experiments import rf_execution as runner
from hardware_benchmark.experiments.rf_profiles import create_profile, read_json, resolve
from hardware_benchmark.reports.rf_validation import items, obj
from tests.support.random_forest import FakeForest, context


@pytest.fixture
def simulated(monkeypatch: pytest.MonkeyPatch) -> list[FakeForest]:
    models: list[FakeForest] = []

    def factory(**kwargs: object) -> FakeForest:
        model = FakeForest(**kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(runner, "load_factory", lambda: factory)
    monkeypatch.setattr(runner, "threadpools", lambda: list[object]())

    def simulated_context(session: dict[str, object]) -> dict[str, object]:
        return context()

    monkeypatch.setattr(runner, "execution_context", simulated_context)
    return models


def session(path: Path) -> None:
    runner.prepare_session(
        resolve(create_profile("test", [1024, 4096], 3)), path, "simulated", "test"
    )


def statuses(manifest: dict[str, object]) -> list[object]:
    return [obj(v)["status"] for v in items(manifest["outcomes"])]


def test_six_fresh_trials_shared_data(tmp_path: Path, simulated: list[FakeForest]) -> None:
    output = tmp_path / "run"
    session(output)
    result = runner.execute(output)
    assert statuses(result) == ["ok"] * 6
    assert runner.read_manifest(output) == result
    assert len(simulated) == 6
    assert all(model.fit_calls == 1 and model.calls == 6 for model in simulated)
    trials = [obj(read_json(output / f"trial-{i}.json")) for i in range(1, 7)]
    measurements = [obj(trial["legacy_measurement"]) for trial in trials]
    assert measurements[0]["training"] == measurements[2]["training"] == measurements[4]["training"]
    assert all(m["evaluation"] == measurements[0]["evaluation"] for m in measurements)
    assert len({cast(str, t["attempt_id"]) for t in trials}) == 6
    assert (
        read_json(output / "plan.json") == resolve(create_profile("test", [1024, 4096], 3)).wire()
    )
    with pytest.raises(FileExistsError):
        runner.execute(output)


def test_cancel_retains_completed_fit(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run"
    session(output)
    original = FakeForest.fit

    def cancel_after_fit(self: FakeForest, *args: object) -> object:
        self.fit_calls += 1
        (output / "cancel.request").touch()
        return self

    monkeypatch.setattr(FakeForest, "fit", cancel_after_fit)
    result = runner.execute(output)
    assert statuses(result) == ["cancelled"] + ["not_run"] * 5
    trial = obj(obj(read_json(output / "trial-1.json"))["legacy_measurement"])
    assert "training" in obj(trial["stages"])
    assert len(simulated) == 1
    monkeypatch.setattr(FakeForest, "fit", original)


def test_unavailable(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable() -> None:
        raise RuntimeUnavailable("pinned runtime missing")

    monkeypatch.setattr(runner, "load_factory", unavailable)
    output = tmp_path / "run"
    session(output)
    assert statuses(runner.execute(output)) == ["unavailable"] * 6
    assert simulated == []
    assert not (output / "datasets.json").exists()


def test_unexpected_failure_keeps_checkpoint(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: FakeForest, *args: object) -> object:
        raise RuntimeError("programming failure")

    monkeypatch.setattr(FakeForest, "predict_proba", broken)
    output = tmp_path / "run"
    session(output)
    assert statuses(runner.execute(output)) == ["error"] + ["not_run"] * 5
    trial = obj(read_json(output / "trial-1.json"))
    assert "programming failure" in str(trial["traceback"])
    assert "training" in obj(obj(trial["legacy_measurement"])["stages"])


def test_force_recovery_preserves_committed_trials(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run"
    session(output)
    save = runner.persist_result

    def killed(folder: Path, result: runner.TrialWire) -> runner.Outcome:
        if result["slot"]["index"] == 2:
            raise SystemExit("simulated killed worker")
        return save(folder, result)

    monkeypatch.setattr(runner, "persist_result", killed)
    with pytest.raises(SystemExit):
        runner.execute(output)
    digest = runner.digest_file(output / "trial-1.json")
    assert statuses(runner.recover(output, forced=True)) == ["ok", "interrupted"] + ["not_run"] * 4
    assert runner.digest_file(output / "trial-1.json") == digest


def test_write_failure_stops_future_fits(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run"
    session(output)
    original = runner.persist_result

    def fail(folder: Path, result: runner.TrialWire) -> runner.Outcome:
        if result["slot"]["index"] == 2:
            raise OSError("simulated full disk")
        return original(folder, result)

    monkeypatch.setattr(runner, "persist_result", fail)
    assert statuses(runner.execute(output)) == ["ok", "write_failed"] + ["not_run"] * 4
    assert len(simulated) == 2


def test_pool_created_once(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    original = runner.create_pools

    def pools() -> Pools:
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(runner, "create_pools", pools)
    output = tmp_path / "run"
    session(output)
    runner.execute(output)
    assert calls == 1


def test_corrupt_result_is_visible(tmp_path: Path, simulated: list[FakeForest]) -> None:
    output = tmp_path / "run"
    session(output)
    runner.execute(output)
    (output / "trial-2.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        runner.read_manifest(output)
    recovered = runner.recover(output)
    assert statuses(recovered) == ["ok", "error", "ok", "ok", "ok", "ok"]
    assert runner.read_manifest(output, "recovery-manifest.json") == recovered


def test_tampered_saved_plan_never_runs(tmp_path: Path, simulated: list[FakeForest]) -> None:
    output = tmp_path / "run"
    session(output)
    plan = obj(read_json(output / "plan.json"))
    obj(plan["profile"])["name"] = "changed"
    (output / "plan.json").write_text(str(plan), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.execute(output)
    assert not simulated


def test_owned_child_force_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from hardware_benchmark.experiments import rf_supervisor

    # An actual owned OS process, but no RF execution: lifecycle simulation only.
    def sleeping_worker(folder: Path) -> list[str]:
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    monkeypatch.setattr(rf_supervisor, "worker_command", sleeping_worker)
    controller = rf_supervisor.RFSupervisor()
    output = tmp_path / "run"
    controller.start(resolve(create_profile("test", [1024, 4096], 3)), output, "test", "test")
    try:
        with pytest.raises(RuntimeError, match="already owns"):
            controller.start(resolve(create_profile("x", [1024], 1)), output, "test", "test")
        controller.cancel()
        assert (output / "cancel.request").exists()
        (output / "start-1.json").write_text("{}", encoding="utf-8")
        result = controller.stop_now()
        assert statuses(result) == ["interrupted"] + ["not_run"] * 5
        assert controller.process is not None and controller.process.poll() is not None
        assert controller.poll() == result
    finally:
        if controller.process is not None and controller.process.poll() is None:
            controller.stop_now()


def test_checkpoint_cost_excluded_from_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark.benchmarks import random_forest as workload

    clock = 0.0

    def tick() -> float:
        nonlocal clock
        clock += 1.0
        return clock

    def persist(value: dict[str, object]) -> None:
        nonlocal clock
        clock += 1000.0

    monkeypatch.setattr(workload, "perf_counter", tick)
    trial = workload.run_trial(
        runner.create_pools(),
        1024,
        FakeForest,
        "simulated",
        context(),
        evidence_callback=persist,
    )
    assert all(
        sample == 1.0
        for stage in obj(trial["stages"]).values()
        for sample in items(obj(stage)["samples_seconds"])
    )


def test_shared_pool_identity_checked_before_next_fit(
    tmp_path: Path, simulated: list[FakeForest], monkeypatch: pytest.MonkeyPatch
) -> None:
    pools = runner.create_pools()
    monkeypatch.setattr(runner, "create_pools", lambda: pools)
    original = runner.persist_result

    def mutate_between_trials(folder: Path, result: runner.TrialWire) -> runner.Outcome:
        saved = original(folder, result)
        if result["slot"]["index"] == 1:
            pools.train_x.flags.writeable = True
            pools.train_x[0, 15] += 0.1  # Not used in the label recipe.
            pools.train_x.flags.writeable = False
        return saved

    monkeypatch.setattr(runner, "persist_result", mutate_between_trials)
    output = tmp_path / "run"
    session(output)
    assert statuses(runner.execute(output)) == ["ok", "invalid_result"] + ["not_run"] * 4
    assert len(simulated) == 1
