# Models folder

This folder holds the model files. Do not commit them to git.

| File | Module | Used for |
| --- | --- | --- |
| `yolo11n.pt` | 1 | Original COCO object detection (people and other objects). |
| `package_best.pt` | 1 | Fine-tuned package-only detection. Class ID 0 is named `package`. |
| `face_detection_yunet_2023mar.onnx` | 2 | Face detection. |

## Face model (Module 2)

The face detector uses OpenCV YuNet, about 230 KB. Module 2 downloads it into this
folder on the first run when it is missing. To download it first:

```bat
cd ai-engine
"..\.venv\Scripts\python.exe" -c "from privacy import ensure_face_model; ensure_face_model('models/face_detection_yunet_2023mar.onnx')"
```

Or download it by hand from
`https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx`
and save it with that exact name. Do not rename it to `.pt`: it is an ONNX model.

Change the path with `EDGEVEIL_FACE_MODEL_PATH` or `--face-model`. YuNet is a
face detector only. It does not recognise or identify people.

## YOLO model (Module 1)

## Default model

`yolo11n.pt` (Ultralytics YOLO11 nano, 80 COCO classes).

The detector uses `models/yolo11n.pt` by default. If the file is missing,
Ultralytics downloads it into this folder on the first run. To download it
before the first run:

```bat
cd ai-engine
"..\.venv\Scripts\python.exe" -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')"
```

You can also download it by hand from the Ultralytics assets release page and
save it here as `yolo11n.pt`.

## Change the model

Set the path in one of these ways:

1. Environment variable (no code change):
   ```bat
   set EDGEVEIL_MODEL_PATH=models/yolo11s.pt
   ```
2. Command line:
   ```bat
   python -m detection.image_detection input\door.jpg --model models\yolo11s.pt
   ```
3. In code: pass `DetectionConfig(model_path=...)`.

Relative paths resolve against the folder you run the command from; paths given
in `config.py` resolve against the `ai-engine` folder.

## COCO classes and packages

YOLO11n is trained on COCO. COCO has **no package class**. It can label a box as
`backpack`, `handbag`, `suitcase` or `bottle`, but those are not packages. This
module reports only the class names the model returns. It never renames a
`handbag` or `suitcase` to `package`.

## Package model (Module 1 dual-model detection)

The combined backend runs two models on each frame:

1. `models/yolo11n.pt` gives the normal COCO detections, including `person`.
2. `models/package_best.pt` gives package detections. Its only class is class ID
   0, named `package`. The backend labels every detection from this model
   exactly `package`, so class ID 0 is never reported as `person`.

Both lists are merged into one result list. The output format does not change.
The original model is never replaced by the package model.

Set the package path with `EDGEVEIL_PACKAGE_MODEL_PATH`, or pass
`package_model_path=` to `DetectionConfig`. The default is
`models/package_best.pt`.

```bat
set EDGEVEIL_PACKAGE_MODEL_PATH=models/package_best.pt
python -m detection.image_detection input\door.jpg
```

To run only the original COCO model, select the `yolo` backend:

```python
from detection import Detector

detector = Detector(backend_name="yolo")
```

On the command line, add `--backend yolo`.

If a model file is missing, empty or invalid, the backend raises
`ModelLoadError` with the file path and the environment variable to check.

Do not rename `package_best.pt` to `yolo11n.pt` and do not overwrite either
model. Measure accuracy and speed on the target device before you claim package
detection accuracy or Raspberry Pi compatibility.
