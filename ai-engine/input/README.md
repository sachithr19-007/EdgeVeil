# Input folder

Put test files here. Input files are **not** committed to git.

Supported types for Module 1:

| Type | Extensions | Notes |
| --- | --- | --- |
| Image | `.jpg`, `.jpeg`, `.png` | Colour images, any size. |
| Video | `.mp4` | H.264 or other codecs that OpenCV can open. |

## Get a sample image

Command Prompt, from `ai-engine`:

```bat
curl -L "https://ultralytics.com/images/bus.jpg" -o input\sample_people.jpg
```

Or copy any photo of people into this folder.

## Get a sample video

Use a short phone clip (2-10 seconds) of people walking near a door. Save it as
`input\sample_entry.mp4`. Keep the clip small for fast CPU tests.

## Run detection on the samples

```bat
cd ai-engine
python -m detection.image_detection input\sample_people.jpg
python -m detection.video_detection input\sample_entry.mp4
```

Output is written to the `output` folder. See `output/README.md`.

## Face test files (Module 2)

```
input/faces/
    face_single.jpg    one real face photo (you provide this)
    faces_pair.jpg     two faces, made by tests/create_face_fixtures.py
    faces_none.jpg     no face, made by the same script
    faces_entry.mp4    a short clip, made by the same script
```

Get the photo and build the rest:

```bat
mkdir input\faces
curl -L "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg" -o input\faces\face_single.jpg
python tests\create_face_fixtures.py
```

Then mask them:

```bat
python -m privacy.privacy_processor input\faces\face_single.jpg
python -m privacy.privacy_processor input\faces\faces_pair.jpg --method blur
python -m privacy.privacy_processor input\faces\faces_entry.mp4
```

Masked files go to `output/privacy/`. The input files are never copied there.

## Errors

A missing file, an empty file or an unsupported extension raises a clear error:

```
InputFileError: Image file not found: C:\...\ai-engine\input\missing.jpg. ...
UnsupportedInputError: Unsupported image type '.gif' ...
```
