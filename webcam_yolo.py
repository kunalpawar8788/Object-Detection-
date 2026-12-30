"""Real-time object detection on your webcam with a pretrained YOLOv8 model.

Setup:  pip install -r requirements.txt
Run:    python webcam_yolo.py

Keys (click the video window first):
    q / Esc  quit
    space    pause or resume
    s        save a screenshot
    r        start or stop recording
    + / -    bigger or smaller window
    v        switch the camera between wide and tall view

Examples:
    python webcam_yolo.py --camera 1                  # another camera
    python webcam_yolo.py --model yolov8n.pt          # faster, less accurate
    python webcam_yolo.py --width 640                 # start with a smaller window
    python webcam_yolo.py --only person "cell phone"  # just these objects
    python webcam_yolo.py --video clip.mp4            # a file, not the webcam
"""

import argparse
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime

import cv2
import torch
from ultralytics import YOLO

WINDOW = "YOLOv8 webcam"
VOTES = 15  # recent results used to settle each object's name
# Cameras can crop the picture differently for each shape, so one of these may
# show more of the room than the other.
CAMERA_VIEWS = [(1280, 720), (640, 480)]
MIN_WIDTH, MAX_WIDTH = 320, 1920


def parse_args():
    p = argparse.ArgumentParser(description="Live YOLOv8 object detection")
    p.add_argument("--model", default=None,
                   help="yolov8n.pt (fastest), then s, m, l, x (most accurate); "
                        "default is s, or m with an NVIDIA GPU")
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
    p.add_argument("--width", type=int, default=800,
                   help="window width in pixels")
    args = p.parse_args()
    if not 0 <= args.conf <= 1:
        p.error("--conf must be between 0 and 1")
    if not MIN_WIDTH <= args.width <= MAX_WIDTH:
        p.error(f"--width must be between {MIN_WIDTH} and {MAX_WIDTH}")
    return args


def set_view(cap, number):
    width, height = CAMERA_VIEWS[number]
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


def fit(frame, width):
    """Resize the picture for the window, keeping its shape."""
    h, w = frame.shape[:2]
    how = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, round(h * width / w)), interpolation=how)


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
        set_view(cap, 0)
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


class ObjectDetector:
    """Runs YOLO with tracking, so each object keeps a steady identity.

    With a webcam it works in a background thread on the newest frame, so a
    slow model does not slow the video down.
    """

    def __init__(self, args):
        name = args.model
        if name is None:
            gpu = torch.cuda.is_available() and args.device in (None, "0")
            name = "yolov8m.pt" if gpu else "yolov8s.pt"
        self.model = YOLO(name)  # downloads the weights on first run
        self.options = dict(
            conf=args.conf, imgsz=args.imgsz, device=args.device,
            classes=class_ids(self.model.names, args.only),
            persist=True, tracker="bytetrack.yaml", verbose=False)
        self.votes = {}
        self.result = None
        self.error = None
        self.frame = None
        self.ready = threading.Condition()
        self.running = False
        self.thread = None

    def detect(self, frame):
        result = self.model.track(frame, **self.options)[0]
        if result.boxes.id is not None:
            data = result.boxes.data.clone()
            ids = result.boxes.id.int().tolist()
            for row, track in enumerate(ids):
                # The name seen most often, weighted by confidence, wins.
                recent = self.votes.setdefault(track, deque(maxlen=VOTES))
                recent.append((int(data[row, -1]), float(data[row, -2])))
                total = Counter()
                for cls, conf in recent:
                    total[cls] += conf
                data[row, -1] = total.most_common(1)[0][0]
            # Leave out column 4, the ID, so labels stay short.
            result.update(boxes=data[:, [0, 1, 2, 3, 5, 6]])
            if len(self.votes) > 500:  # forget objects that are long gone
                self.votes = {t: self.votes[t] for t in ids}
        self.result = result
        return result

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame):
        """Hand over the newest frame and return the latest result."""
        if self.error is not None:
            raise self.error
        with self.ready:
            self.frame = frame
            self.ready.notify()
        return self.result

    def _loop(self):
        while True:
            with self.ready:
                while self.running and self.frame is None:
                    self.ready.wait()
                if not self.running:
                    return
                frame, self.frame = self.frame, None
            try:
                self.detect(frame)
            except Exception as error:
                self.error = error
                return

    def stop(self):
        if self.thread is not None:
            with self.ready:
                self.running = False
                self.ready.notify()
            self.thread.join(timeout=5)


def draw_text(frame, text, line):
    """White text with a black outline. Line 1 is the bottom row."""
    h, w = frame.shape[:2]
    size = max(w / 1280, 0.5)  # stays readable at any size
    y = h - round(14 * size + 36 * size * (line - 1))
    for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                    color, max(1, round(thickness * size)), cv2.LINE_AA)


def main():
    args = parse_args()
    detector = ObjectDetector(args)
    names = detector.model.names
    cap = open_source(args)
    if not args.video:
        detector.start()

    writer = None
    paused = False
    width = args.width
    camera_view = 0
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

                # A video file is processed frame by frame. The webcam shows
                # every frame with the newest object boxes available.
                result = (detector.detect(frame) if args.video
                          else detector.submit(frame))
                if result is not None and \
                        tuple(result.orig_shape) != frame.shape[:2]:
                    result = None  # from before the camera view changed
                view = (frame.copy() if result is None
                        else result.plot(img=frame.copy()))

                now = time.perf_counter()
                current = 1 / max(now - last, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current
                last = now

                if result is None:
                    summary = "starting..."
                else:
                    counts = Counter(names[int(c)] for c in result.boxes.cls)
                    summary = ", ".join(f"{name}: {n}" for name, n
                                        in counts.most_common())
                draw_text(view, summary or "nothing detected", 1)
                draw_text(view, f"{fps:.1f} FPS", 2)

                if writer is not None:
                    writer.write(view)
                    # Drawn after writing, so the marker isn't in the recording.
                    cv2.circle(view, (view.shape[1] - 25, 25), 9,
                               (0, 0, 255), -1)

            cv2.imshow(WINDOW, fit(view, width))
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
            elif key in (ord("+"), ord("=")):
                width = min(width + 80, MAX_WIDTH)
            elif key in (ord("-"), ord("_")):
                width = max(width - 80, MIN_WIDTH)
            elif key == ord("v") and not args.video:
                if writer is not None:
                    print("Stop recording before switching the view.")
                else:
                    camera_view = (camera_view + 1) % len(CAMERA_VIEWS)
                    set_view(cap, camera_view)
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
        detector.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
