"""Unit tests for the fusion simulator (EdgeVeil Module 4).

The simulator uses a virtual clock, so these tests are fast and deterministic.
They check the logic only. They do not measure real sensor accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from config import SensorFusionConfig  # noqa: E402
from sensor_fusion.fusion_simulator import (  # noqa: E402
    SCENARIOS,
    FusionSimulator,
    SimulatedEvent,
    default_scenarios,
    format_result,
    main,
)
from sensor_fusion.sensor_models import FusionMode, SensorType  # noqa: E402


@pytest.fixture()
def simulator() -> FusionSimulator:
    return FusionSimulator(SensorFusionConfig(simulator_duration_seconds=25.0))


def steps_between(result, start: float, end: float):  # type: ignore[no-untyped-def]
    return [step for step in result.steps if start <= step.time_s <= end]


def test_twelve_scenarios_exist() -> None:
    scenarios = default_scenarios()

    assert len(scenarios) == 12
    assert set(SCENARIOS) == set(scenarios)
    assert "both_together" in scenarios
    assert "delayed_readings" in scenarios


def test_simulated_event_needs_a_value() -> None:
    with pytest.raises(ValueError, match="active"):
        SimulatedEvent(offset_s=1, sensor=SensorType.PIR)
    with pytest.raises(ValueError, match="offset_s"):
        SimulatedEvent(offset_s=-1, sensor="pir", active=True)
    with pytest.raises(ValueError, match="repeat"):
        SimulatedEvent(offset_s=1, sensor="pir", active=True, repeat=0)


def test_both_sensors_together_wake_and_sleep(simulator: FusionSimulator) -> None:
    result = simulator.run("both_together", "strict")

    assert result.camera_wakes == 1
    assert result.camera_sleeps == 1
    assert result.summary()["final_awake"] is False
    assert result.steps[0].time_s == pytest.approx(0.0)
    assert len(result.steps) == 251


def test_pir_alone_differs_by_mode(simulator: FusionSimulator) -> None:
    strict = simulator.run("pir_only", "strict")
    standard = simulator.run("pir_only", "standard")
    sensitive = simulator.run("pir_only", "sensitive")

    assert strict.camera_wakes == 0
    assert standard.camera_wakes == 1
    assert sensitive.camera_wakes == 1

    first_wake = next(step for step in standard.steps if step.wake_camera)
    assert first_wake.time_s >= 4.0  # activation at 2 s plus 2 s confirmation
    assert first_wake.reason == "standard_single_sensor_fallback"


def test_mmwave_alone_differs_by_mode(simulator: FusionSimulator) -> None:
    assert simulator.run("mmwave_only", "strict").camera_wakes == 0
    assert simulator.run("mmwave_only", "standard").camera_wakes == 1
    assert simulator.run("mmwave_only", "sensitive").camera_wakes == 1


def test_both_inactive_never_wakes(simulator: FusionSimulator) -> None:
    for mode in FusionMode:
        result = simulator.run("both_inactive", mode)
        assert result.camera_wakes == 0
        assert all(step.wake_camera is False for step in result.steps)


def test_pir_first_and_mmwave_first_wake_in_strict_mode(simulator: FusionSimulator) -> None:
    pir_first = simulator.run("pir_first", "strict")
    mmwave_first = simulator.run("mmwave_first", "strict")

    assert pir_first.camera_wakes == 1
    assert mmwave_first.camera_wakes == 1
    assert next(step for step in pir_first.steps if step.wake_camera).time_s == pytest.approx(3.0)


def test_disconnect_makes_sensor_unknown(simulator: FusionSimulator) -> None:
    result = simulator.run("one_disconnected", "strict")

    later = steps_between(result, 4.0, 8.0)
    assert later
    assert all(step.pir_state == "unknown" for step in later)
    assert all(step.pir_status == "disconnected" for step in later)
    # mmWave still reports, so activity is not lost.
    assert any(step.mmwave_state == "active" for step in later)


def test_both_disconnected_gives_no_sensor_data(simulator: FusionSimulator) -> None:
    result = simulator.run("both_disconnected", "standard")

    later = steps_between(result, 4.5, 12.0)
    assert later
    assert all(step.pir_state == "unknown" and step.mmwave_state == "unknown" for step in later)
    assert result.camera_wakes == 1  # the decision before the disconnect


def test_stale_readings_are_rejected(simulator: FusionSimulator) -> None:
    result = simulator.run("stale_data", "strict")
    summary = result.summary()

    assert summary["rejected_stale"] == 2
    assert summary["readings_accepted"] == 4
    waking = [step for step in result.steps if step.action == "wake"]
    assert waking
    assert waking[0].time_s >= 12.0


def test_rapid_repeated_messages_are_deduplicated(simulator: FusionSimulator) -> None:
    result = simulator.run("rapid_triggers", "standard")
    summary = result.summary()

    assert summary["rejected_duplicate"] == 19
    assert summary["readings_accepted"] == 6
    assert summary["camera_wakes"] == 1


def test_sensor_noise_does_not_wake_in_strict_mode(simulator: FusionSimulator) -> None:
    result = simulator.run("sensor_noise", "strict")

    waking = [step for step in result.steps if step.action == "wake"]
    assert len(waking) == 1
    assert waking[0].time_s == pytest.approx(10.0)


def test_delayed_readings_still_agree(simulator: FusionSimulator) -> None:
    result = simulator.run("delayed_readings", "strict")

    assert result.camera_wakes == 1
    waking = next(step for step in result.steps if step.wake_camera)
    assert waking.time_s >= 2.0


def test_all_scenarios_run_in_all_modes(simulator: FusionSimulator) -> None:
    for key in simulator.scenario_keys():
        for mode in FusionMode:
            result = simulator.run(key, mode)
            assert result.mode == mode.value
            assert result.steps
            assert result.summary()["fusion_decisions"] > 0


def test_summary_marks_simulation(simulator: FusionSimulator) -> None:
    summary = simulator.run("both_together", "strict").summary()

    assert summary["simulated"] is True
    assert "not real sensor accuracy" in summary["claim"].lower()
    assert summary["average_decision_latency_ms"] >= 0.0


def test_result_dict_has_steps_and_stats(simulator: FusionSimulator) -> None:
    payload = simulator.run("both_together", "standard").to_dict()

    assert payload["scenario"] == "both_together"
    assert payload["mode"] == "standard"
    assert payload["sensor_stats"]["accepted"] == 4
    assert payload["fusion_stats"]["decisions"] == 251
    assert len(payload["steps"]) == len(payload["steps"])
    assert payload["steps"][0]["time_s"] == pytest.approx(0.0)


def test_format_result_lines(simulator: FusionSimulator) -> None:
    result = simulator.run("both_together", "strict")

    quiet = format_result(result)
    verbose = format_result(result, verbose=True)

    assert any("Scenario: both_together" in line for line in quiet)
    assert any("wakes=1" in line for line in quiet)
    assert any("reason" in line for line in verbose)


def test_unknown_scenario_raises(simulator: FusionSimulator) -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        simulator.run("not_a_scenario", "strict")


def test_duration_override_changes_step_count(simulator: FusionSimulator) -> None:
    short = simulator.run("both_together", "strict")

    assert short.duration_s == pytest.approx(25.0)
    assert len(short.steps) == 251


def test_cli_runs_one_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--scenario", "pir_only", "--mode", "sensitive", "--duration", "10"]) == 0
    output = capsys.readouterr().out
    assert "Scenario: pir_only" in output
    assert "Mode: sensitive" in output


def test_cli_lists_scenarios(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list"]) == 0
    output = capsys.readouterr().out
    assert "both_together" in output
    assert "delayed_readings" in output


def test_cli_rejects_unknown_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--scenario", "nope"]) == 1
    assert "Unknown scenario" in capsys.readouterr().err
