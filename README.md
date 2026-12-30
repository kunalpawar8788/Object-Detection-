# Real-Time Object Detection with YOLOv8

Detect objects live on your webcam with a pretrained YOLOv8 model. It recognizes
80 everyday objects, such as people, phones, cups, chairs and dogs, with no
training needed.

## Features

- Live boxes, labels and confidence scores
- Speed (FPS) and object counts on screen
- Screenshots and video recording
- Filter to only the objects you care about
- Works with a webcam or a video file

## Setup

You need Python and a webcam.

```bash
git clone https://github.com/kunalpawar8788/Object-Detection-.git
cd Object-Detection-
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS or Linux
```

Install the requirements:

```bash
pip install -r requirements.txt
```

## Run

```bash
python webcam_yolo.py
```

The first run downloads the model weights (about 6 MB).

### Keys

Click the video window first.

| Key | Action |
|---|---|
| `q` or `Esc` | Quit |
| `space` | Pause or resume |
| `s` | Save a screenshot |
| `r` | Start or stop recording |

### Options

| Option | Default | Description |
|---|---|---|
| `--model` | `yolov8n.pt` | Model size: `n` is fastest, then `s`, `m`, `l`, `x` (most accurate) |
| `--camera` | `0` | Camera number |
| `--video` | none | Use a video file instead of the camera |
| `--conf` | `0.4` | Minimum confidence, from 0 to 1 |
| `--imgsz` | `640` | Inference size; smaller is faster |
| `--device` | automatic | `cpu`, `0` (NVIDIA GPU) or `mps` (Apple) |
| `--only` | all objects | Detect only these object names |

Examples:

```bash
python webcam_yolo.py --only person "cell phone"
python webcam_yolo.py --model yolov8s.pt --conf 0.5
python webcam_yolo.py --video clip.mp4
```

## How it works

1. OpenCV reads a frame from the webcam.
2. YOLOv8 finds the objects in the frame in a single pass.
3. The script draws the boxes, labels, counts and speed.
4. The frame is shown, and the loop repeats until you quit.

## Tests

```bash
pip install pytest
python -m pytest -v
```

No webcam is needed. Add `--run-model` to also check the real YOLO model.

## Troubleshooting

- **Camera won't open:** close other apps using it, allow camera access in your
  system's privacy settings, or try `--camera 1`.
- **Too slow:** try `--imgsz 320`.
- **Too many wrong detections:** raise the confidence, for example `--conf 0.6`.

## Credits

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and
[OpenCV](https://opencv.org/). Ultralytics has its own license terms; check them
before using this commercially.
