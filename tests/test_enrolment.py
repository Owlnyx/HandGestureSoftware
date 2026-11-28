"""Recording enrolment sessions: the session runner, the engine's recording hook, and the command line.

No webcam and no MediaPipe model are used: the camera and detector are replaced by fakes that hand out
landmarks the real model produced from photos.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from config import ROOT, AppConfig
from gesture_control import enrolment
from gesture_control.dataset import (
    NO_GESTURE_CATEGORIES,
    NO_GESTURE_LABEL,
    DatasetStore,
)
from gesture_control.engine import GestureEngine, Sampler
from gesture_control.enrolment import (
    MAX_ATTEMPTS,
    Enroller,
    SessionRunner,
    format_report,
    gesture_plan,
    main,
    no_gesture_plan,
)
from gesture_control.os_control import DryRunController
from gesture_control.profile import Profile
from tests.dataset_fixtures import (
    FRAMES,
    POSES,
    bad_hand,
    hand_of,
    hands_of,
    read_manifest,
    ready_store,
    record_gesture,
)


class FakeSampler:
    def __init__(self):
        self.hands = []
        self.no_hand_frames = 0


class FakeEngine:
    sampler = None


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Rig:
    """A runner on a fake engine and clock. Each step() is one camera frame, a quarter of a second apart."""

    def __init__(self, store, plan, hands_per_session=lambda n: hands_of(FRAMES, seed=n), prepare_s=2.0, record_s=3.0):
        self.engine, self.clock, self.said = FakeEngine(), Clock(), []
        self.runner = SessionRunner(
            self.engine,
            Enroller(store),
            plan,
            prepare_s=prepare_s,
            record_s=record_s,
            clock=self.clock,
            say=self.said.append,
            sampler_factory=FakeSampler,
        )
        self.hands_per_session = hands_per_session
        self.tries = 0
        self._fed = False

    def step(self, seconds=0.25):
        self.clock.t += seconds
        if self.runner.phase == SessionRunner.RECORD and not self._fed and self.engine.sampler is not None:
            self.engine.sampler.hands.extend(self.hands_per_session(self.tries))
            self._fed = True
        phase = self.runner.phase
        self.runner.on_frame()
        if phase == SessionRunner.RECORD and self.runner.phase == SessionRunner.IDLE:
            self.tries += 1
            self._fed = False

    def run(self, limit=400):
        for _ in range(limit):
            if self.runner.done:
                return
            self.step()
        raise AssertionError("the runner never finished")


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path)


# Plans


def test_a_gesture_plan_has_one_step_per_session_for_that_gesture():
    plan = gesture_plan("custom:abc", "Wave", 5)
    assert len(plan) == 5 and {p.label for p in plan} == {"custom:abc"} and {p.category for p in plan} == {None}
    assert "Wave" in plan[0].instruction and plan[0].title.endswith("1/5")


def test_a_no_gesture_plan_covers_every_kind_with_the_no_gesture_label():
    plan = no_gesture_plan()
    assert [p.category for p in plan] == list(NO_GESTURE_CATEGORIES)
    assert {p.label for p in plan} == {NO_GESTURE_LABEL}
    assert all(p.instruction for p in plan)
    assert len(no_gesture_plan(2)) == 2 * len(NO_GESTURE_CATEGORIES)


# The runner


def test_a_session_runs_through_countdown_recording_and_saving(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1))
    rig.step()
    assert rig.runner.phase == SessionRunner.PREPARE and rig.engine.sampler is not None
    prepare_sampler = rig.engine.sampler
    prepare_sampler.hands.extend(hands_of(40, seed=99))  # Seen during the countdown: must not be saved.
    rig.run()
    assert rig.runner.finished and rig.runner.saved == 1 and rig.engine.sampler is None
    (summary,) = store.list_gestures()
    assert summary.sessions == 1 and summary.valid_frames == FRAMES
    said = " ".join(rig.said)
    for part in ("Recording started", "Recording stopped", "Success: Saved 30 frames"):
        assert part in said


def test_recording_uses_a_fresh_sampler_so_countdown_frames_are_left_out(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1))
    rig.step()
    countdown = rig.engine.sampler
    while rig.runner.phase == SessionRunner.PREPARE:
        rig.step()
    assert rig.engine.sampler is not countdown and rig.engine.sampler.hands == []


def test_the_whole_plan_is_recorded_one_session_at_a_time(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 4))
    rig.run()
    assert rig.runner.finished and rig.runner.saved == 4 and not rig.runner.failed
    assert store.list_gestures()[0].sessions == 4
    assert len(rig.runner.outcomes) == 4 and all(o.ok for o in rig.runner.outcomes)


def test_the_no_gesture_plan_records_each_kind_with_its_category(store):
    rig = Rig(store, no_gesture_plan())
    rig.run()
    manifest = read_manifest(store)
    assert sorted(s["category"] for s in manifest["sessions"]) == sorted(NO_GESTURE_CATEGORIES)
    assert {s["label"] for s in manifest["sessions"]} == {NO_GESTURE_LABEL}
    assert store.validate().no_gesture.complete


def test_a_recording_without_a_hand_fails_clearly_and_is_offered_again(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1), lambda n: [] if n == 0 else hands_of(FRAMES, seed=n))
    rig.run()
    assert rig.runner.finished and rig.runner.saved == 1
    assert [o.ok for o in rig.runner.outcomes] == [False, True]
    assert any(m.startswith("Failed: Not saved. The recording is empty") or "No hand" in m for m in rig.said)
    assert any("try 2 of" in m for m in rig.said)
    assert store.list_gestures()[0].sessions == 1


def test_a_recording_with_too_little_hand_is_refused(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1), lambda n: hands_of(5, seed=n) if n == 0 else hands_of(FRAMES))
    rig.run()
    assert [o.ok for o in rig.runner.outcomes] == [False, True]
    assert "usable frames" in rig.runner.outcomes[0].message


def test_unusable_landmarks_are_reported_as_a_failure_not_hidden(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1), lambda n: [bad_hand("nan")] * 30 if n == 0 else hands_of(FRAMES))
    rig.run()
    first = rig.runner.outcomes[0]
    assert not first.ok and "No hand was detected" in first.message and "NaN" in first.message
    assert store.list_gestures()[0].sessions == 1


def test_enrolment_stops_after_too_many_failed_tries(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 3), lambda n: [])
    rig.run()
    assert rig.runner.failed and not rig.runner.finished and rig.runner.saved == 0
    assert len(rig.runner.outcomes) == MAX_ATTEMPTS and rig.engine.sampler is None
    assert rig.runner.done and "Giving up" in rig.said[-1]
    assert store.list_gestures()[0].sessions == 0


def test_cancelling_keeps_what_was_saved_and_drops_the_recording_in_progress(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 3))
    while rig.runner.saved < 1:
        rig.step()
    while rig.runner.phase != SessionRunner.RECORD:
        rig.step()
    rig.engine.sampler.hands.extend(hands_of(FRAMES, seed=77))
    rig.runner.cancel()
    assert rig.runner.cancelled and rig.runner.done and rig.engine.sampler is None
    rig.step()
    rig.step(10)
    assert store.list_gestures()[0].sessions == 1 and rig.runner.saved == 1
    assert "already saved are kept" in rig.said[-1]


def test_the_runner_says_what_is_happening_for_the_screen(store):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1))
    assert rig.runner.status_lines()[1] == "Starting..."
    rig.step()
    assert rig.runner.status_lines()[1].startswith("Get ready")
    while rig.runner.phase == SessionRunner.PREPARE:
        rig.step()
    assert rig.runner.status_lines()[1].startswith("Recording")
    rig.run()
    assert rig.runner.status_lines()[0] == "Finished"


def test_a_disk_failure_when_saving_is_a_failed_session_not_a_crash(store, monkeypatch):
    label = store.create_gesture("Wave")
    rig = Rig(store, gesture_plan(label, "Wave", 1))
    monkeypatch.setattr(store, "add_session", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "No space left")))
    rig.run()
    assert rig.runner.failed and "couldn't be written" in rig.runner.outcomes[0].message


# The engine's recording hook, with real landmarks


def make_engine():
    return GestureEngine(AppConfig(), DryRunController(), Profile())


def test_the_engine_keeps_every_hand_it_sees_while_recording():
    engine = make_engine()
    engine.sampler = Sampler()
    for photo in POSES:
        engine._recognize(hand_of(photo))
    assert len(engine.sampler.hands) == len(POSES) == len(engine.sampler.features)
    assert np.allclose(engine.sampler.hands[1].world, hand_of(POSES[1]).world)


def test_a_new_sampler_starts_empty():
    sampler = Sampler()
    assert sampler.hands == [] and sampler.no_hand_frames == 0


def test_the_engine_keeps_nothing_when_not_recording():
    engine = make_engine()
    engine._recognize(hand_of())
    assert engine.sampler is None


def test_hands_the_engine_collected_save_as_a_session(store):
    engine = make_engine()
    label = store.create_gesture("Wave")
    engine.sampler = Sampler()
    for hand in hands_of(FRAMES, "assets_victory"):
        engine._recognize(hand)
    sampler, engine.sampler = engine.sampler, None
    result = store.add_session(label, sampler.hands, no_hand_frames=sampler.no_hand_frames)
    assert result.valid_frames == FRAMES and result.rejected_frames == 0


def test_the_engine_counts_frames_without_a_hand_while_recording(monkeypatch):
    script = [hand_of(), hand_of(), None, hand_of(), None, None, hand_of()]
    results, frames, stop = iter(script), iter(range(len(script))), threading.Event()

    class Camera:
        """One frame per scripted detector result, then it asks the engine to stop."""

        def __init__(self, cfg):
            pass

        def start(self):
            return self

        def read(self, timeout=1.0):
            n = next(frames, None)
            if n is None:
                stop.set()
                return None
            return SimpleNamespace(timestamp=float(n), rgb=None, bgr=None)

        def stop(self):
            pass

    class Detector:
        def __init__(self, *args):
            pass

        def detect(self, rgb, timestamp):
            return next(results)

        def reset_filters(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr("gesture_control.engine.CameraStream", Camera)
    monkeypatch.setattr("gesture_control.engine.HandDetector", Detector)
    engine = make_engine()
    engine.sampler = Sampler()
    summary = engine.run(stop)
    assert (summary.frames, summary.hand_frames) == (7, 4)
    assert len(engine.sampler.hands) == 4 and engine.sampler.no_hand_frames == 3


def test_the_engine_does_not_count_missing_hands_when_not_recording(monkeypatch):
    stop = threading.Event()
    frames = iter(range(3))

    class Camera:
        def __init__(self, cfg):
            pass

        def start(self):
            return self

        def read(self, timeout=1.0):
            n = next(frames, None)
            if n is None:
                stop.set()
                return None
            return SimpleNamespace(timestamp=float(n), rgb=None, bgr=None)

        def stop(self):
            pass

    class Detector:
        def __init__(self, *args):
            pass

        def detect(self, rgb, timestamp):
            return None

        def reset_filters(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr("gesture_control.engine.CameraStream", Camera)
    monkeypatch.setattr("gesture_control.engine.HandDetector", Detector)
    engine = make_engine()
    assert engine.run(stop).hand_frames == 0 and engine.sampler is None


# Saving messages


def test_the_enroller_reports_what_was_left_out(store):
    label = store.create_gesture("Wave")
    planned = gesture_plan(label, "Wave", 1)[0]
    sampler = SimpleNamespace(hands=hands_of(30) + [bad_hand("nan")], no_hand_frames=4)
    outcome = Enroller(store).save(planned, sampler, "2026-01-01T00:00:00+00:00", 3.0)
    assert outcome.ok and "30 frames" in outcome.message and "4 without a hand" in outcome.message
    assert "1 unusable frames left out" in outcome.message


# The command line


class Cli:
    def __init__(self, tmp_path, monkeypatch, answers=()):
        self.root, self.settings = tmp_path / "datasets", tmp_path / "settings.json"
        self.said, self.answers, self.camera_calls = [], list(answers), []
        self.hands = lambda n: hands_of(FRAMES, seed=n)
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(enrolment, "run_camera_plan", self.fake_camera)

    def fake_camera(self, cfg, enroller, plan, say=print):
        """Drives the real runner and saver; only the camera is replaced."""
        self.camera_calls.append((cfg, [p.title for p in plan]))
        rig = Rig(enroller.store, plan, self.hands)
        rig.runner.say = say
        rig.run()
        return rig.runner

    def run(self, *argv):
        code = main(
            list(argv),
            root=self.root,
            settings_path=self.settings,
            say=self.said.append,
            ask=lambda prompt: self.answers.pop(0),
            config_loader=AppConfig,
        )
        return code

    @property
    def output(self):
        return "\n".join(self.said)

    def store(self, profile_id="default"):
        return DatasetStore(self.root, profile_id)


@pytest.fixture
def cli(tmp_path, monkeypatch):
    return Cli(tmp_path, monkeypatch)


def test_listing_an_empty_dataset_says_so_and_isnt_ready(cli):
    assert cli.run("list") == 0 and "No gestures are enrolled yet" in cli.output
    assert cli.run("check") == 1 and "Ready for training: no" in cli.output


def test_adding_a_gesture_enrols_it_and_records_its_sessions(cli):
    assert cli.run("add", "My wave") == 0
    (summary,) = cli.store().list_gestures()
    assert (summary.name, summary.sessions, summary.complete) == ("My wave", 5, True)
    assert "Enrolled \"My wave\" (custom:" in cli.output and "Done: 5 sessions saved." in cli.output
    assert len(cli.camera_calls[0][1]) == 5


def test_the_number_of_sessions_can_be_chosen_within_limits(cli):
    assert cli.run("add", "Wave", "--sessions", "3") == 0 and cli.store().list_gestures()[0].sessions == 3
    for bad in ("1", "2", "11", "x"):
        with pytest.raises(SystemExit):
            cli.run("add", "Other", "--sessions", bad)
    assert [g.name for g in cli.store().list_gestures()] == ["Wave"]


@pytest.mark.parametrize("name", ["", "   ", "bad/name", "No gesture", "Fist"])
def test_adding_with_an_invalid_name_is_refused_before_the_camera_starts(cli, name):
    assert cli.run("add", name) == 2
    assert cli.output.startswith("Error:") and cli.camera_calls == []
    assert cli.store().list_gestures() == []


def test_adding_a_duplicate_name_is_refused(cli):
    cli.run("add", "Wave")
    cli.said.clear()
    assert cli.run("add", "wave") == 2 and "already have a gesture" in cli.output
    assert len(cli.store().list_gestures()) == 1


def test_adding_needs_exactly_one_of_a_name_or_a_profile_gesture(cli):
    assert cli.run("add") == 2 and cli.run("add", "Wave", "--from-profile", "custom:x") == 2
    assert cli.camera_calls == []


def test_a_name_in_the_apps_settings_is_not_reused_and_the_settings_are_left_alone(cli):
    cli.settings.write_text(json.dumps({"custom": [{"id": "custom:abc", "name": "Salute", "template": [0.1], "threshold": 0.9}]}))
    before = cli.settings.read_bytes()
    assert cli.run("add", "salute") == 2 and "already have a gesture" in cli.output
    assert cli.run("add", "--from-profile", "custom:abc") == 0
    assert cli.store().find_gesture("Salute")[0] == "custom:abc"
    assert cli.settings.read_bytes() == before


def test_a_broken_settings_file_is_not_touched_or_fatal(cli):
    cli.settings.write_text("{not json")
    assert cli.run("add", "Wave") == 0
    assert "settings file couldn't be read" in cli.output
    assert cli.settings.read_text() == "{not json" and not list(cli.settings.parent.glob("*.broken*"))


def test_a_failed_recording_leaves_the_gesture_enrolled_but_incomplete(cli):
    cli.hands = lambda n: []
    assert cli.run("add", "Wave") == 1
    assert "enrolled but incomplete" in cli.output and 'record "Wave"' in cli.output
    (summary,) = cli.store().list_gestures()
    assert summary.sessions == 0 and not summary.complete


def test_recording_more_continues_up_to_the_recommended_number(cli):
    cli.run("add", "Wave", "--sessions", "3")
    assert cli.run("record", "wave") == 0
    assert cli.store().list_gestures()[0].sessions == 5 and len(cli.camera_calls[-1][1]) == 2
    assert cli.run("record", "Wave", "--sessions", "3") == 0 and cli.store().list_gestures()[0].sessions == 8
    assert cli.run("record", "Nobody") == 2


def test_recording_the_no_gesture_class_covers_every_kind(cli):
    assert cli.run("no-gesture") == 0
    assert cli.store().validate().no_gesture.complete
    assert len(cli.camera_calls[0][1]) == len(NO_GESTURE_CATEGORIES)


def test_a_dataset_is_ready_once_gestures_and_no_gesture_are_recorded(cli):
    cli.run("add", "Wave")
    assert cli.run("check") == 1
    cli.run("no-gesture")
    assert cli.run("check") == 0 and "Ready for training: yes" in cli.output


def test_deleting_needs_the_gestures_name_as_confirmation(cli):
    cli.run("add", "Wave")
    cli.answers[:] = ["yes", "", "Wavy"]
    for _ in range(3):
        assert cli.run("delete", "Wave") == 1
    assert "Nothing was deleted." in cli.output and len(cli.store().list_gestures()) == 1
    cli.answers[:] = ["wave"]
    assert cli.run("delete", "Wave") == 0 and "Deleted \"Wave\" and 5" in cli.output
    assert cli.store().list_gestures() == []


def test_deleting_with_yes_skips_the_question_and_unknown_gestures_are_refused(cli):
    cli.run("add", "Wave")
    assert cli.run("delete", "Nobody", "--yes") == 2
    assert cli.run("delete", "Wave", "--yes") == 0 and cli.answers == []


def test_deleting_one_profiles_gesture_leaves_the_other_profile(cli, tmp_path):
    other, _ = ready_store(cli.root, "other")
    before = {p: p.read_bytes() for p in other.directory.rglob("*") if p.is_file()}
    cli.run("add", "Wave")
    assert cli.run("delete", "Wave", "--yes") == 0
    assert {p: p.read_bytes() for p in other.directory.rglob("*") if p.is_file()} == before
    assert cli.run("--profile-id", "other", "list") == 0 and "Salute" in cli.output


def test_clearing_no_gesture_needs_confirmation(cli):
    cli.run("no-gesture")
    cli.answers[:] = ["nope"]
    assert cli.run("clear-no-gesture") == 1 and cli.store().validate().no_gesture.sessions == 4
    assert cli.run("clear-no-gesture", "--yes") == 0 and cli.store().validate().no_gesture.sessions == 0


def test_a_missing_camera_is_an_error_message_and_keeps_the_enrolled_gesture(cli, monkeypatch):
    def no_camera(*args, **kwargs):
        raise RuntimeError("Could not open camera 0.")

    monkeypatch.setattr(enrolment, "run_camera_plan", no_camera)
    assert cli.run("add", "Wave") == 1 and "Error: Could not open camera 0." in cli.output
    assert cli.store().find_gesture("Wave")


def test_the_camera_choice_reaches_the_capture_settings(cli):
    cli.run("--camera", "2", "add", "Wave", "--sessions", "3")
    assert cli.camera_calls[0][0].capture.camera_index == 2


def test_check_reports_damage_and_refuses(cli):
    cli.run("add", "Wave")
    cli.run("no-gesture")
    path = next(cli.store().directory.rglob("custom_*/*.json"))
    path.write_text("garbage", encoding="utf-8")
    cli.said.clear()
    assert cli.run("check") == 1 and "[error]" in cli.output and "Ready for training: no" in cli.output


def test_the_report_names_each_gesture_with_its_state(tmp_path):
    store, _ = ready_store(tmp_path)
    extra = store.create_gesture("Third")
    record_gesture(store, extra, 1)
    text = format_report(store.validate())
    assert "Wave" in text and "Third" in text and "1 sessions" in text
    assert "[incomplete]" in text and "Ready for training: no" in text


def test_listing_and_checking_dont_load_the_camera_or_mediapipe_libraries():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from gesture_control import dataset, enrolment;"
        "bad = [m for m in ('mediapipe', 'cv2', 'PySide6', 'pynput') if m in sys.modules];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


# The real camera path, with the camera, detector and window replaced


class FakeWorld:
    """A camera that gives a frame every tenth of a second, a detector that always sees a hand, and a window."""

    def __init__(self, monkeypatch, key=-1, photo="assets_thumb_up", limit=None):
        import cv2

        self.clock, self.key, self.shown, self.destroyed = Clock(), key, 0, False
        self.stop, self.frames_left = threading.Event(), limit
        world = self

        class Camera:
            def __init__(self, cfg):
                pass

            def start(self):
                return self

            def read(self, timeout=1.0):
                if world.frames_left is not None:
                    if world.frames_left <= 0:
                        world.stop.set()
                        return None
                    world.frames_left -= 1
                world.clock.t += 0.1
                blank = np.zeros((480, 640, 3), np.uint8)
                return SimpleNamespace(timestamp=world.clock.t, rgb=blank, bgr=blank.copy())

            def stop(self):
                pass

        class Detector:
            def __init__(self, *args):
                pass

            def detect(self, rgb, timestamp):
                return hand_of(photo)

            def reset_filters(self):
                pass

            def close(self):
                pass

        monkeypatch.setattr("gesture_control.engine.CameraStream", Camera)
        monkeypatch.setattr("gesture_control.engine.HandDetector", Detector)
        monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
        monkeypatch.setattr(cv2, "imshow", lambda *a: setattr(world, "shown", world.shown + 1))
        monkeypatch.setattr(cv2, "waitKey", lambda *a: world.key)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: setattr(world, "destroyed", True))


def test_the_camera_path_records_sessions_through_the_real_engine(store, monkeypatch):
    world = FakeWorld(monkeypatch)
    label = store.create_gesture("Wave")
    said = []
    runner = enrolment.run_camera_plan(
        AppConfig(), Enroller(store), gesture_plan(label, "Wave", 3), said.append, clock=world.clock
    )
    assert runner.finished and runner.saved == 3 and world.shown > 0 and world.destroyed
    (summary,) = store.list_gestures()
    assert summary.sessions == 3 and summary.complete is True
    # Three seconds at ten frames a second, give or take the frame the timer ticks on.
    assert all(28 <= o.result.valid_frames <= 32 for o in runner.outcomes)
    assert any("Recording started" in m for m in said) and any("Success" in m for m in said)


def test_pressing_q_stops_the_camera_path_and_keeps_what_was_saved(store, monkeypatch):
    world = FakeWorld(monkeypatch)
    label = store.create_gesture("Wave")
    enroller = Enroller(store)
    first = enrolment.run_camera_plan(AppConfig(), enroller, gesture_plan(label, "Wave", 1), lambda m: None, clock=world.clock)
    assert first.saved == 1
    world.key = ord("q")
    second = enrolment.run_camera_plan(AppConfig(), enroller, gesture_plan(label, "Wave", 2), lambda m: None, clock=world.clock)
    assert second.cancelled and second.saved == 0 and world.destroyed
    assert store.list_gestures()[0].sessions == 1


def test_nothing_can_act_while_recording_through_the_camera_path(store, monkeypatch):
    triggered = []
    monkeypatch.setattr(DryRunController, "trigger", lambda self, action: triggered.append(action))

    # Control: held outside a recording, a fist is the gesture that runs the app's fist action.
    control = FakeWorld(monkeypatch, photo="assets_fist", limit=80)
    GestureEngine(AppConfig(), DryRunController(), Profile()).run(control.stop)
    assert triggered, "the control hand should have triggered an action"

    triggered.clear()
    world = FakeWorld(monkeypatch, photo="assets_fist")
    label = store.create_gesture("Fist-like")
    runner = enrolment.run_camera_plan(
        AppConfig(), Enroller(store), gesture_plan(label, "Fist-like", 2), lambda m: None, clock=world.clock
    )
    assert runner.finished and runner.saved == 2
    assert triggered == []


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_deleting_without_anyone_to_confirm_deletes_nothing(cli, error):
    cli.run("add", "Wave")

    def no_answer(prompt):
        raise error

    code = main(
        ["delete", "Wave"], root=cli.root, settings_path=cli.settings, say=cli.said.append, ask=no_answer, config_loader=AppConfig
    )
    assert code == 1 and "Nothing was deleted." in cli.output
    assert cli.store().list_gestures()[0].sessions == 5
