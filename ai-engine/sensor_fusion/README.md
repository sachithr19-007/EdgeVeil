# EdgeVeil – Module 4: Sensor Fusion

This module decides when the camera should run. It combines a **PIR** sensor
(motion) with an **mmWave** sensor (human presence) and calls
`wake_camera()` or `sleep_camera()` from a configurable rule set.

It has no camera, no AI model and no network code. It imports nothing from
`detection`, `privacy` or `tracking`. The sensor chain can therefore run alone,
and the AI chain starts only after a wake decision.

Everything runs on the local CPU. No hardware is needed for tests or for the
simulator.

## What this module does

- Reads PIR and mmWave readings, from a simulator or from an ESP32 over serial.
- Validates every reading: shape, timestamp, staleness, duplicates, future
  timestamps.
- Never treats a missing, disconnected, timed-out or stale sensor as "no motion".
- Applies one of three fusion modes: `strict`, `standard`, `sensitive`.
- Returns a structured decision with states, reason, confidence, agreement,
  sensor health and decision latency.
- Wakes and sleeps a camera through a small controller interface.
- Records every camera wake and sleep event.
- Runs twelve local scenarios in all three modes, with a virtual clock.
- Measures messages, decisions, wakes, sleeps, rejections, agreement rate and
  decision latency.

It does **not** classify events, score risk, send MQTT, call a backend, or show a
dashboard. It does **not** touch GPIO on Windows.

## Files

```
sensor_fusion/
    __init__.py            public exports (lazy serial and simulator imports)
    sensor_models.py       sensor types, readings, health, decisions, stats
    sensor_processor.py    validation, staleness, timeout, duplicates, snapshot
    fusion_engine.py       strict / standard / sensitive decisions, camera hold
    fusion_simulator.py    twelve scenarios, virtual clock, CLI
    esp32_adapter.py       serial transport, JSON-line parsing, reconnect
    fusion_utils.py        wire format, JSON files, camera hand-off
    camera_controller.py   CameraController, MockCameraController, Pi placeholder
    README.md              this guide
```

## Sensor roles

| Sensor | Measures | Strength | Weakness |
| --- | --- | --- | --- |
| PIR | Change in infrared heat, i.e. motion | Very cheap, low power, fast | No motion means no trigger, warm air and sunlight can trigger it, it cannot tell a person from an animal |
| mmWave | Reflected radar signal, i.e. presence and small movement | Detects a person who stands still, gives range and presence | More expensive, more power, can see through thin walls, needs tuning |

PIR alone misses a person who stands still at the door. mmWave alone reports
presence that may not be a person at the door. Used together, in the right mode,
they cover both cases.

## Architecture

```
ESP32 (PIR + mmWave)
      |  JSON line over serial
      v
Esp32Adapter  ------------> SensorProcessor -----> FusionEngine -----> CameraController
(transport, reconnect)      (validate, state)      (mode, windows)      (wake / sleep)
                                                     |
                                                     v
                                              FusionDecision record
```

Simulation replaces the ESP32 and the adapter:

```
FusionSimulator -> SensorProcessor -> FusionEngine -> MockCameraController
```

The camera chain then continues, outside this module:

```
camera frames -> Module 1 detection -> Module 2 face masking -> Module 3 tracking
```

## Reading rules

| Input | Result |
| --- | --- |
| Valid reading, age ≤ stale threshold | Accepted. Becomes the sensor state. |
| Age > `stale_reading_seconds` | Rejected as `stale`. Sensor state is `unknown`. |
| Timestamp more than `max_future_skew_seconds` ahead | Rejected as `future`. |
| Same sensor, same value, same timestamp as the stored reading | Rejected as `duplicate`. |
| Sensor marked disconnected | Rejected as `disconnected`. State is `unknown`. |
| No reading since start | Status `unavailable`, state `unknown`. |
| Last reading older than `sensor_timeout_seconds` | Status `timeout`, state `unknown`. |
| Malformed message or payload | Rejected as `invalid`, counted, never raised in a listener loop. |

`SensorState` has three values: `active`, `inactive`, `unknown`. Only a fresh
valid reading can produce `inactive`. This is the rule that keeps a broken cable
from looking like an empty doorway.

## Fusion modes

| Mode | Wake rule | Use it when |
| --- | --- | --- |
| `strict` | Both sensors are active and their activations are within `agreement_window_seconds`. | False wakes cost the most. Accepts missed events when one sensor fails. |
| `standard` | Both sensors agree and wake at once. A single sensor starts `confirmation_window_seconds`. When the window expires, `standard_fallback_to_single_sensor` decides: wake (default) or stay asleep. | Normal entryway use. Good balance. |
| `sensitive` | Either sensor wakes the camera. | Missed events cost the most, for example a security review. More false wakes. |

Decision reasons:

| Reason | Meaning |
| --- | --- |
| `strict_agreement` | Both active, inside the agreement window. |
| `strict_agreement_window_expired` | Both active, but the activations are too far apart. |
| `waiting_for_second_sensor` | One sensor active in strict mode. |
| `both_sensors_agree` | Both active in standard mode. |
| `awaiting_confirmation` | One sensor active, confirmation timer running. |
| `standard_single_sensor_fallback` | Confirmation window expired and fallback is on. |
| `standard_confirmation_expired` | Confirmation window expired and fallback is off. |
| `sensitive_both_sensors` / `sensitive_single_sensor` | Sensitive mode, one or both active. |
| `camera_hold` | No sensor trigger, but the hold window keeps the camera awake. |
| `no_activity` | Both sensors fresh and inactive. |
| `no_sensor_data` | Neither sensor usable. No wake, no negative reading. |

### Timing windows

| Window | Default | Effect |
| --- | --- | --- |
| Agreement | 3 s | Maximum gap between the two activations in strict mode. |
| Confirmation | 2 s | Time that a single sensor gets in standard mode before the fallback rule applies. |
| Camera hold | 10 s | The camera stays awake this long after the last trigger, so two people in a row are one capture. |
| Stale reading | 5 s | Older readings are rejected. |
| Sensor timeout | 10 s | Without a reading for this long the sensor becomes `unknown`. |

All windows are configuration, not constants in the logic. The defaults assume a
person walking past one door. Measure your own door and adjust.

### Camera hold and sleep

A wake sets `awake_until = now + camera_hold_seconds`. Every later trigger pushes
it forward. While `now <= awake_until` the decision keeps `wake_camera` true with
reason `camera_hold`. After that the engine sends one `sleep` decision. Only the
state change calls the controller, so the log has no repeated wake calls.

## Camera controllers

`CameraController` is the only interface between the decision and the camera:

```python
from sensor_fusion import MockCameraController, SensorFusionConfig, FusionEngine

camera = MockCameraController()
engine = FusionEngine(SensorFusionConfig(fusion_mode="standard"), camera_controller=camera)
decision = engine.evaluate(snapshot)
print(decision.wake_camera, camera.events)
```

| Controller | Behaviour |
| --- | --- |
| `MockCameraController` | Records every wake and sleep with time and reason. Used by tests and the simulator. |
| `RaspberryPiCameraController` | Placeholder. Raises `NotImplementedError` with the steps that are still missing, so a hardware run cannot silently pass. |
| Your subclass | Implement `wake_camera` and `sleep_camera` for your capture process. |

The base class also offers `apply_decision(decision)`, so a controller needs only
the two methods.

## Simulation

The simulator drives the real processor and engine with a virtual clock. One
tick is 0.1 s by default. No test or scenario waits.

| Scenario | Shows |
| --- | --- |
| `both_together` | Both sensors active at the same time. |
| `pir_only` | Motion with no presence. |
| `mmwave_only` | Presence with no motion. |
| `both_inactive` | Clear readings, no wake. |
| `pir_first` | PIR at 2 s, mmWave at 3 s. |
| `mmwave_first` | mmWave at 2 s, PIR at 3 s. |
| `one_disconnected` | PIR cable pulled, then reconnected. |
| `both_disconnected` | Both sensors unknown. |
| `stale_data` | Readings 8 s late, then fresh readings. |
| `rapid_triggers` | Twenty copies of one message, then new samples. |
| `sensor_noise` | Six short single-sensor blips, then one real activation. |
| `delayed_readings` | Readings 0.5 s and 2 s late. |

Commands, from `ai-engine`:

```bat
python -m sensor_fusion.fusion_simulator
python -m sensor_fusion.fusion_simulator --list
python -m sensor_fusion.fusion_simulator --scenario pir_only --mode strict --verbose
python -m sensor_fusion.fusion_simulator --scenario all --mode all
python -m sensor_fusion.fusion_simulator --scenario stale_data --mode standard --json output\sensor_fusion\reports\fusion.json
```

Example, `pir_only` in strict mode:

```
Scenario: pir_only - PIR activates alone
Mode: strict  duration: 25.0 s  tick: 0.10 s
  messages=2 accepted=2 stale=0 duplicate=0 invalid=0 disconnected=0
  decisions=251 wakes=0 sleeps=0 agreement_rate=0.00 latency=0.0017 ms
  final camera awake=False
```

The same scenario in standard mode wakes once, about 2 s after the PIR
activation, and sleeps again after the hold.

Measured results from this build (36 runs: 12 scenarios × 3 modes, tick 0.1 s):

| Quantity | Result |
| --- | --- |
| Fusion decisions | 251 per 25 s run, 301 for the 30 s stale run |
| Average decision latency | 0.0016 – 0.0031 ms (about 2 µs) per decision |
| `both_together` | 1 wake, 1 sleep in all three modes, agreement rate 1.00 |
| `pir_only` / `mmwave_only` | strict 0 wakes, standard 1, sensitive 1 |
| `both_inactive` | 0 wakes in all modes |
| `pir_first` / `mmwave_first` | 1 wake, 1 sleep in all modes |
| `one_disconnected` | 6 readings accepted, 1 sensor error, PIR `unknown` while disconnected |
| `both_disconnected` | 2 sensor errors, both states `unknown`, no new wake |
| `stale_data` | 2 readings rejected as stale, wake only after the fresh 12 s reading |
| `rapid_triggers` | 25 messages, 6 accepted, 19 duplicates dropped, 1 wake |
| `sensor_noise` | 1 wake in strict mode, only at the real two-sensor activation |
| `delayed_readings` | 1 wake, 1 sleep in all modes |

**These are simulated numbers.** They show that the decision logic follows the
configuration. They say nothing about real sensor accuracy, false-alarm rate or
detection range. Measure those with the real ESP32 and a real doorway.

## ESP32 serial protocol

No firmware was in the repository when this module was written, so this is the
contract the firmware must follow. To use another format, change
`parse_sensor_message` in `fusion_utils.py`; nothing else needs to change.

One JSON object per line, UTF-8, newline terminated:

```json
{"pir": true, "mmwave": true, "timestamp": "2026-12-14T18:30:00Z"}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `pir` | one of the two | PIR value. Boolean; `0` and `1` are also accepted. Aliases: `pir_active`, `motion`. |
| `mmwave` | one of the two | mmWave value. Aliases: `mm_wave`, `radar`, `presence`. |
| `timestamp` | no | ISO 8601 UTC. Without it the receive time is used. Alias: `ts`. |
| `confidence` | no | 0.0 – 1.0 for both sensors. |
| `pir_confidence`, `mmwave_confidence` | no | Per-sensor score, overrides `confidence`. |

Rules:

- At least one sensor key is required. Unknown keys are ignored, so the firmware
  can add fields later.
- Send a line at a fixed period (1 Hz is a good start) and on every change.
  Without lines, a sensor becomes `unknown` after the timeout.
- Keep the device clock roughly in step with the host. A timestamp far in the
  future is rejected; an old one is rejected as stale.

Example firmware loop (ESP32, Arduino framework, shortened):

```cpp
void loop() {
  bool pir = digitalRead(PIR_PIN) == HIGH;
  bool mmwave = radarPresence();      // your mmWave driver
  Serial.printf("{\"pir\":%s,\"mmwave\":%s,\"timestamp\":\"%s\"}\n",
                pir ? "true" : "false", mmwave ? "true" : "false",
                iso8601Utc().c_str());
  delay(1000);
}
```

### Adapter behaviour

- `connect()` opens the port with `pyserial`. A missing port gives a clear error:
  `Could not open serial port 'COM9' at 115200 baud: ...`.
- Reconnect attempts are spaced by `reconnect_interval_seconds`. The limit
  `max_reconnect_attempts` (0 = no limit) stops endless retries.
- A read error disconnects the adapter, marks both sensors `unknown` and records
  a `serial_error`.
- `poll()` reads until the queue is empty or the limit is reached, so one call
  cannot block a control loop.
- `status()` returns connection state, counters and sensor health.
- `MockSerialTransport` replaces the port in tests, including a pulled cable and
  a port that refuses to open.

`pyserial` is imported only when a real port opens. Tests and the simulator need
no serial package.

## Configuration

`SensorFusionConfig` in `config.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `fusion_mode` | `standard` | `strict`, `standard` or `sensitive`. |
| `agreement_window_seconds` | `3.0` | Strict-mode agreement window. |
| `confirmation_window_seconds` | `2.0` | Standard-mode wait for the second sensor. |
| `standard_fallback_to_single_sensor` | `True` | Wake on one sensor after the window. |
| `sensor_timeout_seconds` | `10.0` | No reading for this long means `unknown`. |
| `stale_reading_seconds` | `5.0` | Older readings are rejected. |
| `max_future_skew_seconds` | `5.0` | Allowed clock skew into the future. |
| `camera_hold_seconds` | `10.0` | Awake time after the last trigger. |
| `agreement_confidence` | `1.0` | Decision confidence when both sensors agree. |
| `single_sensor_confidence` | `0.6` | Decision confidence for one sensor. |
| `serial_port` | `COM3` | ESP32 port. On Linux `/dev/ttyUSB0`. |
| `baud_rate` | `115200` | Must match the firmware. |
| `serial_timeout_seconds` | `0.5` | Read timeout. |
| `reconnect_interval_seconds` | `2.0` | Gap between reconnect attempts. |
| `max_reconnect_attempts` | `0` | 0 means no limit. |
| `simulator_tick_seconds` | `0.1` | Virtual step. |
| `simulator_duration_seconds` | `25.0` | Default run length. |
| `simulator_start_timestamp` | `2026-01-01T00:00:00+00:00` | Fixed start, so runs repeat. |
| `output_dir` | `output/sensor_fusion` | Report folder. |

Environment variables:

| Variable | Default |
| --- | --- |
| `EDGEVEIL_FUSION_MODE` | `standard` |
| `EDGEVEIL_AGREEMENT_WINDOW` | `3.0` |
| `EDGEVEIL_CONFIRM_WINDOW` | `2.0` |
| `EDGEVEIL_FUSION_FALLBACK` | `1` |
| `EDGEVEIL_SENSOR_TIMEOUT` | `10.0` |
| `EDGEVEIL_STALE_READING` | `5.0` |
| `EDGEVEIL_FUSION_MAX_SKEW` | `5.0` |
| `EDGEVEIL_CAMERA_HOLD` | `10.0` |
| `EDGEVEIL_FUSION_AGREEMENT_CONF` | `1.0` |
| `EDGEVEIL_FUSION_SINGLE_CONF` | `0.6` |
| `EDGEVEIL_SERIAL_PORT` | `COM3` |
| `EDGEVEIL_SERIAL_BAUD` | `115200` |
| `EDGEVEIL_SERIAL_TIMEOUT` | `0.5` |
| `EDGEVEIL_RECONNECT_INTERVAL` | `2.0` |
| `EDGEVEIL_MAX_RECONNECTS` | `0` |
| `EDGEVEIL_SIM_TICK` | `0.1` |
| `EDGEVEIL_SIM_DURATION` | `25.0` |
| `EDGEVEIL_SIM_START` | `2026-01-01T00:00:00+00:00` |
| `EDGEVEIL_FUSION_OUTPUT_DIR` | `output/sensor_fusion` |

`stale_reading_seconds` must be at most `sensor_timeout_seconds`.

## Use it from Python

```python
from config import SensorFusionConfig
from sensor_fusion import (
    Esp32Adapter,
    FusionEngine,
    MockCameraController,
    SensorProcessor,
)

config = SensorFusionConfig.from_env()
camera = MockCameraController()
processor = SensorProcessor(config)
engine = FusionEngine(config, camera_controller=camera)

adapter = Esp32Adapter(config, processor=processor)
if adapter.connect():
    adapter.poll()
    decision = engine.evaluate(processor.snapshot())
    print(decision.to_dict())
adapter.close()
```

## Tests

```bat
python -m pytest tests -q
```

Module 4 adds 120 tests, all with simulated timestamps and mock transport:

- `test_sensor_models.py` – sensor types, reading validation, aliases,
  timestamps, health, decision and error records.
- `test_sensor_processor.py` – accept, stale, future, duplicate, timeout,
  disconnect, reconnect, missing sensor, invalid payload, counters, reset.
- `test_fusion_engine.py` – all three modes, agreement window, confirmation
  window and fallback, no-data handling, camera hold and sleep, camera events,
  stats, config validation and environment overrides.
- `test_fusion_simulator.py` – all twelve scenarios, all three modes, stale and
  duplicate counts, disconnect states, CLI.
- `test_esp32_adapter.py` – JSON parsing, bad lines, stale readings, read error,
  reconnect interval, reconnect limit, port error, pyserial message, command
  write, status.
- `test_camera_controller.py` – mock wake, sleep, single event per transition,
  decision hand-off, reset, Pi placeholder.

No test needs an ESP32, a camera, a serial port or a real delay.

## Raspberry Pi integration requirements (not done yet)

1. Connect the PIR and mmWave sensors to the ESP32, not to the Pi. The Pi keeps
   one USB serial port.
2. Set `EDGEVEIL_SERIAL_PORT=/dev/ttyUSB0` and the same baud rate as the
   firmware on the Pi.
3. Implement `RaspberryPiCameraController.wake_camera` and `sleep_camera`.
   Start and stop the capture process (for example `rpicam-vid` or a systemd
   unit for Modules 1–3), and do not toggle GPIO pins from Python.
4. Run the fusion loop in its own process, so a slow AI frame cannot delay a
   sensor decision. The loop should be cheap: about 2 µs per decision here.
5. Keep a watchdog: if the fusion loop stops, the camera must go to sleep. A
   stuck loop must not leave the camera running.
6. Measure on the Pi 4 before you quote latency. This build ran on Windows.

## Limitations

- **No hardware was tested.** There is no ESP32 firmware, no PIR and no mmWave
  sensor in this build. The serial adapter was exercised with a mock transport
  and with a missing port, not with a real board.
- **Simulated numbers are not accuracy.** All the scenario results show the
  logic only.
- The Pi camera controller is a placeholder and raises on use.
- The fusion engine has no sensor calibration. Range, angle and sensitivity of
  the real mmWave module must be tuned on the hardware.
- A disconnected sensor is `unknown`, so in strict mode a broken PIR stops all
  wakes. Watch the health record, and consider `standard` mode for a deployment
  where one sensor may fail.
- The decision uses state, not a probability. `confidence` is a configured
  agreement weight, not a measured posterior.
- The adapter handles the documented JSON lines only. Other firmware formats
  need a change in `parse_sensor_message`.
- No event classification, risk score, MQTT, backend or dashboard is implemented
  here, by design.

## Next step for hardware

Build the ESP32 firmware to the protocol above, flash it, then:

```bat
set EDGEVEIL_SERIAL_PORT=COM4
python -m pytest tests -q
python -c "from sensor_fusion import Esp32Adapter; a = Esp32Adapter(); print(a.connect()); a.poll(); print(a.status())"
```

Check `status()` for `connected: true` and fresh sensor health before you connect
the camera controller.
