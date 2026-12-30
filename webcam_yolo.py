"""Real-time object detection on your webcam with a pretrained YOLOv8 model.

Setup:  pip install ultralytics
Run:    python webcam_yolo.py

Keys (click the video window first):
    q / Esc  quit
    space    pause or resume
    s        save a screenshot
    r        start or stop recording

Examples:
    python webcam_yolo.py --camera 1                  # another camera
    python webcam_yolo.py --model yolov8s.pt          # more accurate, slower
    python webcam_yolo.py --only person "cell phone"  # just these objects
    python webcam_yolo.py --video clip.mp4            # a file, not the webcam
"""

import argparse
import sys
import time
from collections import Counter
from datetime import datetime

import cv2
from ultralytics import YOLO

WINDOW = "YOLOv8 webcam"


def parse_args():
    p = argparse.ArgumentParser(description="Live YOLOv8 object detection")
    p.add_argument("--model", default="yolov8n.pt",
                   help="yolov8n.pt (fastest), then s, m, l, x (most accurate)")
    p.add_argument("--camera", type=int, default=0, help="camera number")
    p.add_argument("--video", help="use a video file instead of the camera")
    p.add_argument("--conf", type=float, default=0.4,
                   help="minimum confidence, 0 to 1")
    p.add_argument("--imgsz", type=int, default=640,
                   help="inference size; try 320 for more speed")
    p.add_argument("--device", default=None,
                   help="cpu, 0 (NVIDIA GPU) or mps (Apple); default is automatic")
    p.add_argument("--only", nargs="+", metavar="NAME",
                   help="detect only these object names")
    return p.parse_args()


def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    elif sys.platform == "win32":
        # DirectShow opens webcams much faster than the Windows default.
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        if args.video:
            sys.exit(f"Could not open video: {args.video}")
        sys.exit(
            f"Could not open camera {args.camera}. Close other apps using it, "
            "allow camera access in your system's privacy settings, "
            "or try --camera 1."
        )
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep lag low where supported
    return cap


def class_ids(names, wanted):
    """Turn object names into the model's class numbers."""
    if not wanted:
        return None
    lookup = {name.lower(): i for i, name in names.items()}
    unknown = [w for w in wanted if w.lower() not in lookup]
    if unknown:
        sys.exit(f"Unknown object(s): {', '.join(unknown)}\n"
                 f"Choose from: {', '.join(names.values())}")
    return [lookup[w.lower()] for w in wanted]


def draw_text(frame, text, y):
    """White text with a black outline, readable on any background."""
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, thickness, cv2.LINE_AA)


def main():
    args = parse_args()
    model = YOLO(args.model)  # downloads the weights on first run
    classes = class_ids(model.names, args.only)
    cap = open_source(args)

    writer = None
    paused = False
    view = None
    fps = 0.0
    last = time.perf_counter()

    print("Running. Press q in the video window to quit.")
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("Video finished." if args.video
                          else "Lost the camera feed.")
                    break

                # Detect objects, then draw boxes and labels.
                result = model.predict(
                    frame, conf=args.conf, imgsz=args.imgsz,
                    device=args.device, classes=classes, verbose=False)[0]
                view = result.plot()

                now = time.perf_counter()
                current = 1 / max(now - last, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current
                last = now

                counts = Counter(model.names[int(c)] for c in result.boxes.cls)
                summary = ", ".join(f"{n} {name}"
                                    for name, n in counts.most_common())
                draw_text(view, f"{fps:.1f} FPS", 30)
                draw_text(view, summary or "nothing detected", 58)

                if writer is not None:
                    writer.write(view)
                    # Drawn after writing, so the marker isn't in the recording.
                    cv2.circle(view, (view.shape[1] - 25, 25), 9,
                               (0, 0, 255), -1)

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(30 if paused else 1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                last = time.perf_counter()
            elif key == ord("s"):
                name = f"shot_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                print(f"Saved {name}" if cv2.imwrite(name, view)
                      else f"Could not save {name}")
            elif key == ord("r"):
                if writer is None:
                    name = f"recording_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    h, w = view.shape[:2]
                    # Uses the measured speed so playback is close to real time.
                    # Whole numbers only: MP4 refuses some fractional speeds.
                    writer = cv2.VideoWriter(
                        name, cv2.VideoWriter_fourcc(*"mp4v"),
                        max(round(fps), 1), (w, h))
                    if writer.isOpened():
                        print(f"Recording to {name}")
                    else:
                        print("Could not start recording.")
                        writer = None
                else:
                    writer.release()
                    writer = None
                    print("Recording saved.")

            # Also quit when the window's close button is clicked.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
