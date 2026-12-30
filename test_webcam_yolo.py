"""Unit tests for webcam_yolo.py.

Setup:  pip install pytest
Run:    python -m pytest -v

A fake camera, model and window are used, so no webcam, screen or download
is needed. One extra test uses the real model; run it with:
        python -m pytest -v --run-model
(see conftest.py)
"""

import itertools
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import webcam_yolo as app

NAMES = {0: "person", 1: "bus", 2: "cell phone"}


class FakeCapture:
    """Stands in for a camera or video file."""

    def __init__(self, frames=3, opened=True):
        self.left = frames
        self.opened = opened
        self.released = False
        self.settings = {}

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.settings[prop] = value

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((120, 160, 3), np.uint8)

    def release(self):
        self.released = True


class FakeBoxes:
    """Same columns as YOLO: x1, y1, x2, y2, [id,] confidence, class."""

    def __init__(self, data):
        self.cls = data[:, -1]
        self.id = data[:, 4] if data.shape[1] == 7 else None
        self.data = data


class FakeResult:
    def __init__(self, data, shape):
        self.boxes = FakeBoxes(data)
        self.orig_shape = shape

    def update(self, boxes):
        self.boxes = FakeBoxes(boxes)

    def plot(self, img):
        return img


class FakeModel:
    """Always 'detects' the class numbers in `found`, each with its own ID."""

    names = NAMES

    def __init__(self, found=(0, 0, 1)):
        self.found = found
        self.calls = []

    def track(self, frame, **options):
        self.calls.append(options)
        rows = [[0, 0, 9, 9, i + 1, 0.8, c] for i, c in enumerate(self.found)]
        data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 7)
        return [FakeResult(data, frame.shape[:2])]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run main() with fakes. `keys` are the keys pressed, one per loop.

    It acts as a video file unless webcam=True, so each frame is detected.
    """
    monkeypatch.chdir(tmp_path)  # screenshots and recordings go here

    def start(*options, keys="", frames=3, found=(0, 0, 1), visible=1,
              fps=10, webcam=False):
        cap, model = FakeCapture(frames), FakeModel(found)
        shown, texts, pressed = [], [], iter(keys)
        ticks = itertools.count()
        if not webcam:
            options = ("--video", "clip.mp4", *options)
        monkeypatch.setattr(app.time, "perf_counter",
                            lambda: next(ticks) / fps)
        monkeypatch.setattr(sys, "argv", ["webcam_yolo.py", *options])
        monkeypatch.setattr(app, "YOLO", lambda name: model)
        monkeypatch.setattr(app, "open_source", lambda args: cap)
        monkeypatch.setattr(app, "draw_text",
                            lambda frame, text, line: texts.append(text))
        monkeypatch.setattr(cv2, "imshow", lambda w, f: shown.append(f.copy()))
        # When the keys run out, 255 means "no key pressed".
        monkeypatch.setattr(cv2, "waitKey",
                            lambda ms: ord(next(pressed, "\xff")))
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: visible)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        app.main()
        return SimpleNamespace(cap=cap, model=model, shown=shown, texts=texts,
                               folder=tmp_path)

    return start


# --- Options ---------------------------------------------------------------

def test_default_options(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["webcam_yolo.py"])
    args = app.parse_args()
    assert args.model is None  # chosen to suit the computer
    assert args.width == 800
    assert args.camera == 0
    assert args.conf == 0.4
    assert args.imgsz == 640
    assert args.video is args.device is args.only is None


def test_custom_options(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "webcam_yolo.py", "--camera", "2", "--conf", "0.7",
        "--only", "person", "cell phone"])
    args = app.parse_args()
    assert args.camera == 2
    assert args.conf == 0.7
    assert args.only == ["person", "cell phone"]


def test_camera_must_be_a_number(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["webcam_yolo.py", "--camera", "front"])
    with pytest.raises(SystemExit):
        app.parse_args()


@pytest.mark.parametrize("option, value", [
    ("--conf", "1.5"), ("--conf", "-1"), ("--width", "10")])
def test_out_of_range_options_are_refused(monkeypatch, option, value):
    monkeypatch.setattr(sys, "argv", ["webcam_yolo.py", option, value])
    with pytest.raises(SystemExit):
        app.parse_args()


# --- Object name filter ----------------------------------------------------

def test_no_filter_means_all_objects():
    assert app.class_ids(NAMES, None) is None


def test_filter_ignores_capital_letters():
    assert app.class_ids(NAMES, ["Cell Phone", "PERSON"]) == [2, 0]


def test_unknown_object_gives_helpful_message():
    with pytest.raises(SystemExit) as stop:
        app.class_ids(NAMES, ["person", "unicorn"])
    first, second = str(stop.value).splitlines()
    assert first == "Unknown object(s): unicorn"
    assert "cell phone" in second


# --- Camera and video ------------------------------------------------------

@pytest.mark.parametrize("platform, expected", [
    ("win32", (1, cv2.CAP_DSHOW)), ("linux", (1,)), ("darwin", (1,))])
def test_opens_chosen_camera(monkeypatch, platform, expected):
    cap, opened = FakeCapture(), []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda *a: opened.append(a) or cap)
    assert app.open_source(SimpleNamespace(video=None, camera=1)) is cap
    assert opened == [expected]
    assert cap.settings[cv2.CAP_PROP_FRAME_WIDTH] == 1280


def test_video_file_is_used_instead_of_camera(monkeypatch):
    cap, opened = FakeCapture(), []
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda *a: opened.append(a) or cap)
    app.open_source(SimpleNamespace(video="clip.mp4", camera=0))
    assert opened == [("clip.mp4",)]
    assert cap.settings == {}


@pytest.mark.parametrize("video, message", [
    (None, "Could not open camera 0"),
    ("missing.mp4", "Could not open video: missing.mp4")])
def test_source_that_will_not_open(monkeypatch, video, message):
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda *a: FakeCapture(opened=False))
    with pytest.raises(SystemExit) as stop:
        app.open_source(SimpleNamespace(video=video, camera=0))
    assert message in str(stop.value)


# --- Drawing ---------------------------------------------------------------

def test_draw_text_changes_the_picture():
    frame = np.full((60, 200, 3), 128, np.uint8)
    app.draw_text(frame, "Hi", 1)
    assert frame.max() > 200  # white text
    assert frame.min() < 50   # black outline


@pytest.mark.parametrize("width, height", [(640, 360), (1920, 1080)])
def test_fit_keeps_the_picture_shape(width, height):
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert app.fit(frame, width).shape == (height, width, 3)


# --- Object detector -------------------------------------------------------

FRAME = np.zeros((120, 160, 3), np.uint8)


def detector_with(monkeypatch, fake, **changes):
    options = dict(model=None, conf=0.4, imgsz=640, device="cpu", only=None)
    chosen = []
    monkeypatch.setattr(app, "YOLO", lambda name: chosen.append(name) or fake)
    detector = app.ObjectDetector(SimpleNamespace(**{**options, **changes}))
    detector.chosen = chosen[0]
    return detector


@pytest.mark.parametrize("gpu, device, model, expected", [
    (False, None, None, "yolov8s.pt"),
    (True, None, None, "yolov8m.pt"),
    (True, "cpu", None, "yolov8s.pt"),
    (True, None, "yolov8n.pt", "yolov8n.pt")])
def test_model_suits_the_computer(monkeypatch, gpu, device, model, expected):
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: gpu)
    detector = detector_with(monkeypatch, FakeModel(), device=device,
                             model=model)
    assert detector.chosen == expected


def test_one_wrong_name_does_not_flicker(monkeypatch):
    model = FakeModel(found=[1])
    detector = detector_with(monkeypatch, model)
    for _ in range(5):
        detector.detect(FRAME)
    model.found = [2]  # one bad frame
    assert detector.detect(FRAME).boxes.cls.tolist() == [1]
    for _ in range(app.VOTES):  # it really is something else
        result = detector.detect(FRAME)
    assert result.boxes.cls.tolist() == [2]


def test_background_detection_and_stop(monkeypatch):
    detector = detector_with(monkeypatch, FakeModel())
    detector.start()
    detector.submit(FRAME)
    end = time.monotonic() + 5
    while detector.result is None and time.monotonic() < end:
        time.sleep(0.01)
    detector.stop()
    assert len(detector.result.boxes.cls) == 3
    assert not detector.thread.is_alive()


def test_background_error_is_reported(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(model, "track", lambda *a, **k: 1 / 0)
    detector = detector_with(monkeypatch, model)
    detector.start()
    detector.submit(FRAME)
    detector.thread.join(5)
    with pytest.raises(ZeroDivisionError):
        detector.submit(FRAME)


# --- Main loop -------------------------------------------------------------

def test_every_frame_is_detected_and_shown(run):
    r = run(frames=4)
    assert len(r.model.calls) == len(r.shown) == 4
    assert r.cap.released


def test_options_reach_the_model(run):
    r = run("--conf", "0.6", "--imgsz", "320", "--device", "cpu",
            "--only", "bus", frames=1)
    call = r.model.calls[0]
    assert (call["conf"], call["imgsz"], call["device"], call["classes"]) == \
        (0.6, 320, "cpu", [1])


def test_speed_is_shown(run):
    assert "10.0 FPS" in run(frames=3).texts


def test_object_counts_are_shown(run):
    assert "person: 2, bus: 1" in run(frames=1).texts


def test_message_when_nothing_is_found(run):
    assert "nothing detected" in run(frames=1, found=()).texts


@pytest.mark.parametrize("key", ["q", "\x1b"])
def test_q_and_esc_quit(run, key):
    r = run(keys=key, frames=10)
    assert len(r.shown) == 1
    assert r.cap.released


def test_closing_the_window_quits(run):
    assert len(run(frames=10, visible=0).shown) == 1


def test_space_pauses_and_resumes(run):
    # Frame 1, two paused loops, then frames 2 and 3. Paused loops still
    # refresh the window but detect nothing new.
    r = run(keys=" \xff \xffq", frames=10)
    assert len(r.model.calls) == 3
    assert len(r.shown) == 5


def test_window_starts_at_chosen_width(run):
    assert run("--width", "640", frames=1).shown[0].shape == (480, 640, 3)


def test_plus_and_minus_change_window_size(run):
    shown = run(keys="+--", frames=4).shown
    assert [f.shape[1] for f in shown] == [800, 880, 800, 720]


def test_window_size_has_limits(run):
    assert run(keys="-" * 20, frames=21).shown[-1].shape[1] == app.MIN_WIDTH
    assert run(keys="+" * 20, frames=21).shown[-1].shape[1] == app.MAX_WIDTH


def test_v_switches_camera_view(run):
    r = run(keys="v", frames=2, webcam=True)
    assert r.cap.settings[cv2.CAP_PROP_FRAME_WIDTH] == 640
    r = run(keys="vv", frames=3, webcam=True)
    assert r.cap.settings[cv2.CAP_PROP_FRAME_WIDTH] == 1280


def test_view_is_locked_while_recording(run):
    assert run(keys="rv", frames=3, webcam=True).cap.settings == {}


def test_webcam_shows_every_frame(run):
    assert len(run(frames=6, webcam=True).shown) == 6


def test_s_saves_a_screenshot(run):
    shots = list(run(keys="s", frames=1).folder.glob("shot_*.jpg"))
    assert len(shots) == 1
    assert cv2.imread(str(shots[0])).shape == (120, 160, 3)


def test_r_starts_and_stops_recording(run):
    r = run(keys="r\xff\xffr\xff", frames=5)
    videos = list(r.folder.glob("recording_*.mp4"))
    assert len(videos) == 1
    video = cv2.VideoCapture(str(videos[0]))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 3
    video.release()


@pytest.mark.parametrize("fps", [5.317, 29.973, 71.337, 90.219])
def test_recording_works_at_any_speed(run, fps):
    # Speeds such as 71.337 used to be refused by the MP4 encoder.
    r = run(keys="r\xff\xff", frames=3, fps=fps)
    video = cv2.VideoCapture(str(next(r.folder.glob("recording_*.mp4"))))
    assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(fps, abs=0.51)
    video.release()


def test_recording_is_saved_when_quitting(run):
    r = run(keys="r\xffq", frames=5)
    video = cv2.VideoCapture(str(next(r.folder.glob("recording_*.mp4"))))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 2
    video.release()


def test_camera_is_released_after_an_error(monkeypatch, run):
    caps = []

    class BrokenModel(FakeModel):
        def track(self, frame, **options):
            raise RuntimeError("model failed")

    original = FakeCapture.release
    monkeypatch.setattr(FakeCapture, "release",
                        lambda self: caps.append(self) or original(self))
    monkeypatch.setattr(FakeModel, "track", BrokenModel.track)
    with pytest.raises(RuntimeError):
        run(frames=1)
    assert caps and caps[0].released


# --- Real model (only with --run-model) ------------------------------------

@pytest.mark.model
def test_real_model_finds_people_and_a_bus():
    from ultralytics.utils import ASSETS

    detector = app.ObjectDetector(SimpleNamespace(
        model="yolov8s.pt", conf=0.4, imgsz=640, device="cpu", only=None))
    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    for _ in range(3):
        result = detector.detect(frame)
    found = [detector.model.names[int(c)] for c in result.boxes.cls]
    assert found.count("bus") == 1
    assert found.count("person") >= 3
    assert result.boxes.id is None  # keeps labels short
    assert result.plot(img=frame.copy()).shape == frame.shape
