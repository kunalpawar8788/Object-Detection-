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
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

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


class FakeModel:
    """Always 'detects' the class numbers in `found`."""

    names = NAMES

    def __init__(self, found=(0, 0, 1)):
        self.found = found
        self.calls = []

    def predict(self, frame, **options):
        self.calls.append(options)
        return [SimpleNamespace(
            boxes=SimpleNamespace(cls=list(self.found)),
            plot=lambda: frame.copy())]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run main() with fakes. `keys` are the keys pressed, one per loop."""
    monkeypatch.chdir(tmp_path)  # screenshots and recordings go here

    def start(*options, keys="", frames=3, found=(0, 0, 1), visible=1,
              fps=10):
        cap, model = FakeCapture(frames), FakeModel(found)
        shown, texts, pressed = [], [], iter(keys)
        ticks = itertools.count()
        monkeypatch.setattr(app.time, "perf_counter",
                            lambda: next(ticks) / fps)
        monkeypatch.setattr(sys, "argv", ["webcam_yolo.py", *options])
        monkeypatch.setattr(app, "YOLO", lambda name: model)
        monkeypatch.setattr(app, "open_source", lambda args: cap)
        monkeypatch.setattr(app, "draw_text",
                            lambda frame, text, y: texts.append(text))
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
    assert args.model == "yolov8n.pt"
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
    app.draw_text(frame, "Hi", 30)
    assert frame.max() > 200  # white text
    assert frame.min() < 50   # black outline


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
    assert "2 person, 1 bus" in run(frames=1).texts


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
        def predict(self, frame, **options):
            raise RuntimeError("model failed")

    original = FakeCapture.release
    monkeypatch.setattr(FakeCapture, "release",
                        lambda self: caps.append(self) or original(self))
    monkeypatch.setattr(FakeModel, "predict", BrokenModel.predict)
    with pytest.raises(RuntimeError):
        run(frames=1)
    assert caps and caps[0].released


# --- Real model (only with --run-model) ------------------------------------

@pytest.mark.model
def test_real_model_finds_people_and_a_bus():
    from ultralytics.utils import ASSETS

    model = app.YOLO("yolov8n.pt")
    result = model.predict(cv2.imread(str(ASSETS / "bus.jpg")), conf=0.4,
                           verbose=False)[0]
    found = [model.names[int(c)] for c in result.boxes.cls]
    assert found.count("bus") == 1
    assert found.count("person") >= 3
