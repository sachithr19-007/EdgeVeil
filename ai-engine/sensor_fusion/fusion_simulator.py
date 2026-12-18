"""Local sensor simulator for EdgeVeil Module 4.

The simulator drives the real ``SensorProcessor``, ``FusionEngine`` and
``MockCameraController`` with a virtual clock. No hardware, no serial port and no
real delay is needed, so every scenario is repeatable.

Each scenario is a list of ``SimulatedEvent`` records. An event can send a
reading for one sensor, connect or disconnect a sensor, arrive late, or repeat
quickly. The simulator feeds events at ``simulator_tick_seconds`` steps and
records one row per tick.

Command line, from ``ai-engine``::

    python -m sensor_fusion.fusion_simulator
    python -m sensor_fusion.fusion_simulator --scenario pir_only --mode strict --verbose
    python -m sensor_fusion.fusion_simulator --scenario all --mode all
    python -m sensor_fusion.fusion_simulator --scenario stale_data --mode standard --json reports/fusion.json

The numbers from a simulation are not real sensor accuracy. They show only that
the decision logic behaves as configured.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Optional

from config import SensorFusionConfig
from sensor_fusion.camera_controller import MockCameraController
from sensor_fusion.fusion_engine import FusionEngine
from sensor_fusion.fusion_utils import write_json_file
from sensor_fusion.sensor_models import (
    FusionMode,
    SensorReading,
    SensorType,
    format_timestamp,
    parse_timestamp,
)
from sensor_fusion.sensor_processor import SensorProcessor

LOGGER = logging.getLogger(__name__)

_TOLERANCE_S = 1e-9


# --------------------------------------------------------------------------- #
# Scenario records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SimulatedEvent:
    """One thing that happens to one sensor at a virtual time.

    Args:
        offset_s: Virtual time of the event, in seconds from the start.
        sensor: ``pir`` or ``mmwave``.
        active: Sensor value to send. None when the event only changes the
            connection.
        connected: True or False to connect or disconnect the sensor.
        delay_s: Arrival delay. The reading keeps its device timestamp, so a
            delay larger than the stale threshold is rejected.
        confidence: Optional sensor confidence.
        repeat: Number of copies of this reading. Used for rapid triggers.
        interval_s: Time between the repeated copies.
    """

    offset_s: float
    sensor: SensorType
    active: Optional[bool] = None
    connected: Optional[bool] = None
    delay_s: float = 0.0
    confidence: Optional[float] = None
    repeat: int = 1
    interval_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.sensor, SensorType):
            object.__setattr__(self, "sensor", SensorType.from_value(self.sensor))
        if self.active is None and self.connected is None:
            raise ValueError("A simulated event needs 'active' or 'connected'.")
        if self.offset_s < 0:
            raise ValueError(f"offset_s must be 0 or more, got {self.offset_s}.")
        if self.repeat < 1:
            raise ValueError(f"repeat must be 1 or more, got {self.repeat}.")
        if self.delay_s < 0 or self.interval_s < 0:
            raise ValueError("delay_s and interval_s must be 0 or more.")


@dataclass(frozen=True, slots=True)
class SimulationScenario:
    """A named list of events that shows one fusion behaviour."""

    key: str
    title: str
    description: str
    events: tuple[SimulatedEvent, ...]
    duration_s: float = 0.0  # 0 means use the configured duration


@dataclass(frozen=True, slots=True)
class SimulationStep:
    """One simulator tick: sensor state in, fusion decision out."""

    time_s: float
    timestamp: str
    pir_state: str
    mmwave_state: str
    pir_status: str
    mmwave_status: str
    wake_camera: bool
    action: str
    reason: str
    confidence: float
    agreement: Optional[bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": round(self.time_s, 3),
            "timestamp": self.timestamp,
            "pir_state": self.pir_state,
            "mmwave_state": self.mmwave_state,
            "pir_status": self.pir_status,
            "mmwave_status": self.mmwave_status,
            "wake_camera": bool(self.wake_camera),
            "action": self.action,
            "reason": self.reason,
            "confidence": round(self.confidence, 4),
            "agreement": self.agreement,
        }


@dataclass
class FusionSimulationResult:
    """Result of one scenario in one mode."""

    scenario: str
    title: str
    description: str
    mode: str
    duration_s: float
    tick_s: float
    steps: list[SimulationStep] = field(default_factory=list)
    sensor_stats: dict[str, Any] = field(default_factory=dict)
    fusion_stats: dict[str, Any] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def camera_wakes(self) -> int:
        return int(self.camera.get("wake_count", 0))

    @property
    def camera_sleeps(self) -> int:
        return int(self.camera.get("sleep_count", 0))

    def summary(self) -> dict[str, Any]:
        """Numbers for the report. No claim about real sensor accuracy."""
        return {
            "scenario": self.scenario,
            "title": self.title,
            "mode": self.mode,
            "duration_s": round(self.duration_s, 3),
            "tick_s": round(self.tick_s, 4),
            "messages_processed": int(self.sensor_stats.get("messages_received", 0)),
            "readings_accepted": int(self.sensor_stats.get("accepted", 0)),
            "rejected_stale": int(self.sensor_stats.get("rejected_stale", 0)),
            "rejected_duplicate": int(self.sensor_stats.get("rejected_duplicate", 0)),
            "rejected_invalid": int(self.sensor_stats.get("rejected_invalid", 0)),
            "rejected_disconnected": int(self.sensor_stats.get("rejected_disconnected", 0)),
            "sensor_errors": int(self.sensor_stats.get("sensor_errors", 0)),
            "fusion_decisions": int(self.fusion_stats.get("decisions", 0)),
            "camera_wakes": self.camera_wakes,
            "camera_sleeps": self.camera_sleeps,
            "agreement_rate": float(self.fusion_stats.get("agreement_rate", 0.0)),
            "average_decision_latency_ms": float(
                self.fusion_stats.get("average_decision_latency_ms", 0.0)
            ),
            "final_awake": bool(self.camera.get("awake", False)),
            "simulated": True,
            "claim": "Simulated logic check only, not real sensor accuracy.",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "title": self.title,
            "description": self.description,
            "mode": self.mode,
            "duration_s": round(self.duration_s, 3),
            "tick_s": round(self.tick_s, 4),
            "summary": self.summary(),
            "sensor_stats": self.sensor_stats,
            "fusion_stats": self.fusion_stats,
            "camera": self.camera,
            "errors": self.errors,
            "steps": [step.to_dict() for step in self.steps],
        }


# --------------------------------------------------------------------------- #
# Scenario library
# --------------------------------------------------------------------------- #
def _e(time_s: float, sensor: SensorType | str, **kwargs: Any) -> SimulatedEvent:
    return SimulatedEvent(offset_s=time_s, sensor=SensorType.from_value(sensor), **kwargs)


def default_scenarios(duration_s: float = 0.0) -> dict[str, SimulationScenario]:
    """The twelve scenarios from the module specification."""
    pir, mmwave = SensorType.PIR, SensorType.MMWAVE
    scenarios = [
        SimulationScenario(
            key="both_together",
            title="PIR and mmWave activate together",
            description="Both sensors report activity at the same time, then both clear.",
            events=(_e(2, pir, active=True), _e(2, mmwave, active=True),
                    _e(6, pir, active=False), _e(6, mmwave, active=False)),
        ),
        SimulationScenario(
            key="pir_only",
            title="PIR activates alone",
            description="Only motion is reported. No presence from the mmWave sensor.",
            events=(_e(2, pir, active=True), _e(5, pir, active=False)),
        ),
        SimulationScenario(
            key="mmwave_only",
            title="mmWave activates alone",
            description="Only presence is reported, with no motion.",
            events=(_e(2, mmwave, active=True), _e(5, mmwave, active=False)),
        ),
        SimulationScenario(
            key="both_inactive",
            title="Both sensors stay inactive",
            description="Clear readings arrive and the camera never wakes.",
            events=(_e(2, pir, active=False), _e(2, mmwave, active=False)),
        ),
        SimulationScenario(
            key="pir_first",
            title="PIR activates first, mmWave later",
            description="Motion at 2 s, presence at 3 s, both clear at 8 s.",
            events=(_e(2, pir, active=True), _e(3, mmwave, active=True),
                    _e(8, pir, active=False), _e(8, mmwave, active=False)),
        ),
        SimulationScenario(
            key="mmwave_first",
            title="mmWave activates first, PIR later",
            description="Presence at 2 s, motion at 3 s, both clear at 8 s.",
            events=(_e(2, mmwave, active=True), _e(3, pir, active=True),
                    _e(8, pir, active=False), _e(8, mmwave, active=False)),
        ),
        SimulationScenario(
            key="one_disconnected",
            title="One sensor disconnects",
            description="Both active, PIR cable pulled, then PIR reconnects and reports again.",
            events=(_e(2, pir, active=True), _e(2, mmwave, active=True),
                    _e(4, pir, connected=False), _e(6, mmwave, active=False),
                    _e(9, pir, connected=True), _e(10, pir, active=True),
                    _e(12, pir, active=False), _e(12, mmwave, active=False)),
        ),
        SimulationScenario(
            key="both_disconnected",
            title="Both sensors disconnect",
            description="Both active, then both cables pulled. Unknown is not inactive.",
            events=(_e(2, pir, active=True), _e(2, mmwave, active=True),
                    _e(4, pir, connected=False), _e(4, mmwave, connected=False)),
        ),
        SimulationScenario(
            key="stale_data",
            title="Stale sensor data",
            description="Readings arrive 8 s late, so they are older than the stale limit. Fresh readings follow at 12 s.",
            events=(_e(2, pir, active=True, delay_s=8), _e(2, mmwave, active=True, delay_s=8),
                    _e(12, pir, active=True), _e(12, mmwave, active=True),
                    _e(15, pir, active=False), _e(15, mmwave, active=False)),
            duration_s=30.0,
        ),
        SimulationScenario(
            key="rapid_triggers",
            title="Rapid repeated sensor triggers",
            description=(
                "Twenty copies of one PIR message in a burst, then new samples. "
                "The repeated copies are dropped as duplicates."
            ),
            events=(_e(2, pir, active=True, repeat=20, interval_s=0.0),
                    _e(2.5, pir, active=True), _e(3, pir, active=True),
                    _e(3, mmwave, active=True),
                    _e(8, pir, active=False), _e(8, mmwave, active=False)),
        ),
        SimulationScenario(
            key="sensor_noise",
            title="Sensor noise and false triggers",
            description="Short single-sensor blips, then one real two-sensor activation at 10 s.",
            events=tuple(
                _e(round(2 + 0.6 * index, 3), pir, active=True) for index in range(6)
            ) + tuple(
                _e(round(2.25 + 0.6 * index, 3), pir, active=False) for index in range(6)
            ) + tuple(
                _e(round(2.3 + 0.6 * index, 3), mmwave, active=True) for index in range(6)
            ) + tuple(
                _e(round(2.55 + 0.6 * index, 3), mmwave, active=False) for index in range(6)
            ) + (_e(10, pir, active=True), _e(10, mmwave, active=True),
                 _e(14, pir, active=False), _e(14, mmwave, active=False)),
        ),
        SimulationScenario(
            key="delayed_readings",
            title="Delayed sensor readings",
            description="Readings arrive 0.5 s and 2 s late with their original timestamps.",
            events=(_e(2, pir, active=True, delay_s=0.5), _e(2, mmwave, active=True, delay_s=0.5),
                    _e(6, pir, active=False, delay_s=2.0), _e(6, mmwave, active=False, delay_s=2.0)),
        ),
    ]
    if duration_s:
        scenarios = [replace(scenario, duration_s=duration_s) for scenario in scenarios]
    return {scenario.key: scenario for scenario in scenarios}


SCENARIOS: dict[str, SimulationScenario] = default_scenarios()


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
class FusionSimulator:
    """Run scenarios through the real processor and engine with a virtual clock."""

    def __init__(
        self,
        config: Optional[SensorFusionConfig] = None,
        scenarios: Optional[dict[str, SimulationScenario]] = None,
    ) -> None:
        self.config = config or SensorFusionConfig.from_env()
        self.scenarios = scenarios or default_scenarios()

    def scenario_keys(self) -> list[str]:
        return list(self.scenarios)

    def run(
        self,
        scenario: SimulationScenario | str,
        mode: Optional[str | FusionMode] = None,
    ) -> FusionSimulationResult:
        """Run one scenario. ``mode`` overrides the configured fusion mode."""
        if isinstance(scenario, str):
            try:
                scenario = self.scenarios[scenario]
            except KeyError:
                known = ", ".join(self.scenarios)
                raise ValueError(f"Unknown scenario {scenario!r}. Known: {known}.") from None

        config = self.config
        if mode is not None:
            config = replace(config, fusion_mode=FusionMode.from_value(mode).value)

        tick = config.simulator_tick_seconds
        duration = scenario.duration_s or config.simulator_duration_seconds
        start = parse_timestamp(config.simulator_start_timestamp)
        current = [start]

        processor = SensorProcessor(config, clock=lambda: current[0])
        camera = MockCameraController()
        engine = FusionEngine(config, camera_controller=camera)

        pending = self._expand(scenario.events)
        steps: list[SimulationStep] = []
        total_ticks = int(round(duration / tick))

        for index in range(total_ticks + 1):
            elapsed = round(index * tick, 6)
            now = start + timedelta(seconds=elapsed)
            current[0] = now

            while pending and pending[0][0] <= elapsed + _TOLERANCE_S:
                delivery, device_offset, event = pending.pop(0)
                del delivery
                if event.connected is not None:
                    processor.set_connected(
                        event.sensor,
                        event.connected,
                        reason=f"simulated disconnect at {device_offset:.2f} s",
                    )
                    continue
                reading = SensorReading(
                    sensor=event.sensor,
                    active=bool(event.active),
                    timestamp=start + timedelta(seconds=device_offset),
                    confidence=event.confidence,
                    received_at=now,
                )
                processor.ingest(reading, now=now)

            snapshot = processor.snapshot(now)
            decision = engine.evaluate(snapshot, now)
            steps.append(
                SimulationStep(
                    time_s=elapsed,
                    timestamp=decision.timestamp,
                    pir_state=decision.pir_state,
                    mmwave_state=decision.mmwave_state,
                    pir_status=snapshot.status(SensorType.PIR).value,
                    mmwave_status=snapshot.status(SensorType.MMWAVE).value,
                    wake_camera=decision.wake_camera,
                    action=decision.action,
                    reason=decision.reason,
                    confidence=decision.confidence,
                    agreement=decision.agreement,
                )
            )

        sensor_stats = processor.stats.to_dict()
        errors = [
            health.last_error.to_dict()
            for health in processor.snapshot(current[0]).health.values()
            if health.last_error is not None
        ]
        return FusionSimulationResult(
            scenario=scenario.key,
            title=scenario.title,
            description=scenario.description,
            mode=FusionMode.from_value(config.fusion_mode).value,
            duration_s=duration,
            tick_s=tick,
            steps=steps,
            sensor_stats=sensor_stats,
            fusion_stats=engine.stats_dict(),
            camera=camera.to_dict(),
            errors=errors,
        )

    @staticmethod
    def _expand(
        events: tuple[SimulatedEvent, ...]
    ) -> list[tuple[float, float, SimulatedEvent]]:
        """Turn repeats and delays into sorted (delivery time, device time, event)."""
        pending: list[tuple[float, float, SimulatedEvent]] = []
        for event in events:
            for copy in range(event.repeat):
                device_offset = round(event.offset_s + copy * event.interval_s, 6)
                delivery = round(device_offset + event.delay_s, 6)
                pending.append((delivery, device_offset, event))
        pending.sort(key=lambda item: (item[0], item[1]))
        return pending


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def format_result(result: FusionSimulationResult, verbose: bool = False) -> list[str]:
    """Readable lines for one simulation run."""
    summary = result.summary()
    lines = [
        f"Scenario: {summary['scenario']} - {summary['title']}",
        f"Mode: {summary['mode']}  duration: {summary['duration_s']:.1f} s  "
        f"tick: {summary['tick_s']:.2f} s",
        f"  messages={summary['messages_processed']} accepted={summary['readings_accepted']} "
        f"stale={summary['rejected_stale']} duplicate={summary['rejected_duplicate']} "
        f"invalid={summary['rejected_invalid']} disconnected={summary['rejected_disconnected']}",
        f"  decisions={summary['fusion_decisions']} wakes={summary['camera_wakes']} "
        f"sleeps={summary['camera_sleeps']} agreement_rate={summary['agreement_rate']:.2f} "
        f"latency={summary['average_decision_latency_ms']:.4f} ms",
        f"  final camera awake={summary['final_awake']}",
    ]
    if verbose:
        lines.append(f"  {'t (s)':>6}  {'pir':<8} {'mmwave':<8} {'wake':<5} {'action':<11} reason")
        previous: Optional[tuple[str, str, bool]] = None
        for step in result.steps:
            key = (step.action, step.reason, step.wake_camera)
            if key == previous:
                continue
            previous = key
            lines.append(
                f"  {step.time_s:>6.2f}  {step.pir_state:<8} {step.mmwave_state:<8} "
                f"{str(step.wake_camera):<5} {step.action:<11} {step.reason}"
            )
    return lines


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run EdgeVeil sensor fusion scenarios in a local simulation. "
            "No ESP32 and no camera are needed."
        )
    )
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario key, or 'all'. Use --list to see the keys.",
    )
    parser.add_argument(
        "--mode",
        default="all",
        choices=("all", "strict", "standard", "sensitive"),
        help="Fusion mode, or 'all'.",
    )
    parser.add_argument("--duration", type=float, default=None, help="Virtual seconds to run.")
    parser.add_argument("--tick", type=float, default=None, help="Virtual step in seconds.")
    parser.add_argument("--verbose", action="store_true", help="Print each change of decision.")
    parser.add_argument("--json", default=None, help="Write all results to this JSON file.")
    parser.add_argument("--list", action="store_true", help="List scenarios and exit.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    config = SensorFusionConfig.from_env()
    overrides: dict[str, object] = {}
    if args.duration is not None:
        overrides["simulator_duration_seconds"] = args.duration
    if args.tick is not None:
        overrides["simulator_tick_seconds"] = args.tick
    if overrides:
        config = replace(config, **overrides)

    scenarios = default_scenarios(args.duration or 0.0)
    simulator = FusionSimulator(config, scenarios)

    if args.list:
        for key, scenario in scenarios.items():
            print(f"{key:<20} {scenario.title}")
        return 0

    if args.scenario == "all":
        keys = list(scenarios)
    elif args.scenario in scenarios:
        keys = [args.scenario]
    else:
        print(
            f"ERROR: Unknown scenario {args.scenario!r}. Known: {', '.join(scenarios)}.",
            file=sys.stderr,
        )
        return 1

    modes = (
        [mode.value for mode in FusionMode]
        if args.mode == "all"
        else [FusionMode.from_value(args.mode).value]
    )

    results: list[FusionSimulationResult] = []
    exit_code = 0
    for key in keys:
        for mode in modes:
            try:
                result = simulator.run(key, mode)
            except (ValueError, RuntimeError) as exc:
                print(f"ERROR: {key} in {mode} mode failed: {exc}", file=sys.stderr)
                exit_code = 1
                continue
            results.append(result)
            for line in format_result(result, verbose=args.verbose):
                print(line)
            print()

    if args.json and results:
        payload = {
            "type": "sensor_fusion_simulation",
            "simulated": True,
            "claim": "Simulated logic check only. Not real sensor accuracy.",
            "config": {
                "agreement_window_seconds": config.agreement_window_seconds,
                "confirmation_window_seconds": config.confirmation_window_seconds,
                "standard_fallback_to_single_sensor": config.standard_fallback_to_single_sensor,
                "sensor_timeout_seconds": config.sensor_timeout_seconds,
                "stale_reading_seconds": config.stale_reading_seconds,
                "camera_hold_seconds": config.camera_hold_seconds,
            },
            "results": [result.to_dict() for result in results],
        }
        try:
            path = write_json_file(args.json, payload)
            print(f"Simulation JSON: {path}")
        except OSError as exc:
            print(f"ERROR: could not write {args.json}: {exc}", file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
