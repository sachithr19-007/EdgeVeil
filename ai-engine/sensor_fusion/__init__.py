"""EdgeVeil Module 4: sensor fusion for the camera wake decision.

Two sensors decide whether the camera runs:

* PIR: cheap motion detection. Fast, but it triggers on heat and movement.
* mmWave: human presence. It confirms that a person is there.

The fusion engine combines them with a configurable mode (strict, standard,
sensitive), applies timing windows, and calls ``wake_camera()`` or
``sleep_camera()`` on a controller.

The module is independent of the AI modules. It imports nothing from
``detection``, ``privacy`` or ``tracking``, and it runs with or without an ESP32.

Public interface::

    from config import SensorFusionConfig
    from sensor_fusion import SensorProcessor, FusionEngine, MockCameraController

    camera = MockCameraController()
    processor = SensorProcessor(SensorFusionConfig(fusion_mode="standard"))
    engine = FusionEngine(processor.config, camera_controller=camera)

    processor.ingest(reading)
    decision = engine.evaluate(processor.snapshot())
    print(decision.wake_camera, decision.reason, camera.events)

Lazy imports keep ``python -m sensor_fusion.fusion_simulator`` free of import
warnings and keep the simulator out of the serial path.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from sensor_fusion.camera_controller import (
    CameraController,
    CameraEvent,
    MockCameraController,
    RaspberryPiCameraController,
)
from sensor_fusion.fusion_engine import FusionEngine
from sensor_fusion.fusion_utils import (
    ParsedMessage,
    build_sensor_message,
    parse_sensor_message,
)
from sensor_fusion.sensor_models import (
    FusionDecision,
    FusionMode,
    FusionStats,
    SensorError,
    SensorErrorCode,
    SensorFusionError,
    SensorHealth,
    SensorMessageError,
    SensorReading,
    SensorSnapshot,
    SensorState,
    SensorStatus,
    SensorType,
)
from sensor_fusion.sensor_processor import (
    IngestOutcome,
    SensorProcessingStats,
    SensorProcessor,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sensor_fusion.esp32_adapter import Esp32Adapter
    from sensor_fusion.fusion_simulator import (
        FusionSimulationResult,
        FusionSimulator,
        SimulationScenario,
    )

_LAZY_NAMES = (
    "AdapterStats",
    "Esp32Adapter",
    "FusionSimulationResult",
    "FusionSimulator",
    "MockSerialTransport",
    "PySerialTransport",
    "SensorSerialError",
    "SerialTransport",
    "SimulationScenario",
    "default_scenarios",
)


def __getattr__(name: str) -> Any:
    """Import serial and simulation code on first use."""
    if name in {"AdapterStats", "Esp32Adapter", "MockSerialTransport", "PySerialTransport",
                "SensorSerialError", "SerialTransport"}:
        module = import_module("sensor_fusion.esp32_adapter")
        return getattr(module, name)
    if name in {"FusionSimulationResult", "FusionSimulator", "SimulationScenario",
                "default_scenarios"}:
        module = import_module("sensor_fusion.fusion_simulator")
        return getattr(module, name)
    raise AttributeError(f"module 'sensor_fusion' has no attribute {name!r}")


__all__ = [
    "AdapterStats",
    "CameraController",
    "CameraEvent",
    "Esp32Adapter",
    "FusionDecision",
    "FusionEngine",
    "FusionMode",
    "FusionSimulationResult",
    "FusionSimulator",
    "FusionStats",
    "IngestOutcome",
    "MockCameraController",
    "MockSerialTransport",
    "ParsedMessage",
    "PySerialTransport",
    "RaspberryPiCameraController",
    "SensorError",
    "SensorErrorCode",
    "SensorFusionError",
    "SensorHealth",
    "SensorMessageError",
    "SensorProcessingStats",
    "SensorProcessor",
    "SensorReading",
    "SensorSerialError",
    "SensorSnapshot",
    "SensorState",
    "SensorStatus",
    "SensorType",
    "SerialTransport",
    "SimulationScenario",
    "build_sensor_message",
    "default_scenarios",
    "parse_sensor_message",
]
