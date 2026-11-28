"""Enrol your own gestures: record short landmark sessions into the personalised dataset.

dataset.py stores and checks the data. This module records it, through the same camera, MediaPipe
detector and engine the rest of the app uses: the engine's ``Sampler`` (the hook the GUI uses to record a
custom pose) collects each frame's detector result, and a session is saved from that. Nothing here
recognises, trains or acts on a gesture, and no video is kept: only landmarks.

Command line (nothing here changes the desktop app or its settings)::

    python -m gesture_control.enrolment add "My wave"      # enrol a gesture and record its sessions
    python -m gesture_control.enrolment add --from-profile custom:1a2b3c4d5e   # an existing custom gesture
    python -m gesture_control.enrolment record "My wave"    # add more sessions to a gesture
    python -m gesture_control.enrolment no-gesture          # record what is *not* a gesture
    python -m gesture_control.enrolment list                # gestures, sample counts, what is missing
    python -m gesture_control.enrolment check               # is the dataset ready for training?
    python -m gesture_control.enrolment delete "My wave"    # delete a gesture and its samples
    python -m gesture_control.enrolment clear-no-gesture    # delete the no-gesture samples

Each recording is a short countdown, then about three seconds of your hand. A recording that has no hand in
it, too few frames, or unusable landmarks is refused with the reason and is not saved; the same step is then
offered again. Press Q or Esc in the camera window to stop: sessions already saved are kept.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import AppConfig, load_config
from gesture_control.dataset import (
    DATASETS_ROOT,
    DEFAULT_PROFILE_ID,
    MIN_SESSIONS,
    NO_GESTURE_CATEGORIES,
    NO_GESTURE_LABEL,
    RECOMMENDED_SESSIONS,
    DatasetError,
    DatasetReport,
    DatasetStore,
    SessionResult,
)
from gesture_control.profile import PROFILE_PATH, Profile, profile_from_dict

# The same lengths as the recording dialog in the desktop app.
PREPARE_S = 2.0
RECORD_S = 3.0
MAX_ATTEMPTS = 3  # Tries per session before enrolment stops.
MAX_SESSIONS = 10

NO_GESTURE_INSTRUCTIONS = {
    "neutral": "Rest your hand in view, relaxed, as if you weren't about to do anything",
    "movement": "Move your hand around as you normally would: reach, wave, scratch your nose, adjust things",
    "transition": "Slowly change between different hand shapes, including your own gestures, without holding any",
    "other_pose": "Make hand shapes that are NOT any of your gestures: count on your fingers, point, spread your hand",
}


@dataclass(frozen=True)
class PlannedSession:
    title: str
    instruction: str
    label: str
    category: str | None = None


@dataclass(frozen=True)
class Outcome:
    ok: bool
    message: str
    result: SessionResult | None = None


def gesture_plan(label: str, name: str, count: int) -> list[PlannedSession]:
    instruction = (
        f'Show your "{name}" gesture and hold it steady. Use the hand you\'ll normally use, '
        "and vary the position and angle a little between recordings"
    )
    return [PlannedSession(f'"{name}" {n}/{count}', instruction, label) for n in range(1, count + 1)]


def no_gesture_plan(rounds: int = 1) -> list[PlannedSession]:
    plan = []
    for n in range(1, rounds + 1):
        for category in NO_GESTURE_CATEGORIES:
            title = f"No gesture: {category.replace('_', ' ')}" + (f" (round {n})" if rounds > 1 else "")
            plan.append(PlannedSession(title, NO_GESTURE_INSTRUCTIONS[category], NO_GESTURE_LABEL, category))
    return plan


class Enroller:
    """Saves one recording into the dataset and says, in plain words, how it went."""

    def __init__(self, store: DatasetStore) -> None:
        self.store = store

    def save(self, planned: PlannedSession, sampler, started_utc: str, duration_s: float) -> Outcome:
        try:
            result = self.store.add_session(
                planned.label,
                sampler.hands,
                no_hand_frames=sampler.no_hand_frames,
                category=planned.category,
                started_utc=started_utc,
                duration_s=duration_s,
            )
        except DatasetError as exc:
            return Outcome(False, f"Not saved. {exc}")
        except OSError as exc:
            return Outcome(False, f"Not saved. The file couldn't be written ({exc.strerror or exc}).")
        left_out = f", {result.rejected_frames} unusable frames left out" if result.rejected_frames else ""
        return Outcome(
            True, f"Saved {result.valid_frames} frames ({result.no_hand_frames} without a hand{left_out}).", result
        )


def _new_sampler():
    # Imported here: it pulls in MediaPipe, which takes seconds to load and isn't needed to list or delete.
    from gesture_control.engine import Sampler

    return Sampler()


class SessionRunner:
    """Walks through a plan one session at a time, driven by the engine's frames.

    The engine calls on_frame for every camera frame. It has no camera or window of its own, so it can be
    driven by a fake engine in tests. While a countdown or a recording is running the engine has a Sampler,
    which also keeps the app from acting on the hand.
    """

    IDLE, PREPARE, RECORD = "idle", "prepare", "record"

    def __init__(
        self,
        engine,
        enroller: Enroller,
        plan: list[PlannedSession],
        *,
        prepare_s: float = PREPARE_S,
        record_s: float = RECORD_S,
        clock: Callable[[], float] = time.monotonic,
        say: Callable[[str], None] = print,
        sampler_factory: Callable[[], object] = _new_sampler,
    ) -> None:
        self.engine, self.enroller, self.plan = engine, enroller, list(plan)
        self.prepare_s, self.record_s = prepare_s, record_s
        self.clock, self.say, self.sampler_factory = clock, say, sampler_factory
        self.outcomes: list[Outcome] = []
        self.index = 0
        self.attempt = 1
        self.phase = self.IDLE
        self.finished = False
        self.cancelled = False
        self.failed = False
        self._started_at = 0.0
        self._started_utc = ""

    @property
    def done(self) -> bool:
        return self.finished or self.cancelled or self.failed or not self.plan

    @property
    def saved(self) -> int:
        return sum(1 for o in self.outcomes if o.ok)

    def cancel(self) -> None:
        if not self.done:
            self.cancelled = True
            self.engine.sampler = None
            self.say("Stopped. Sessions already saved are kept.")

    def status_lines(self) -> tuple[str, str]:
        """(what to do, what is happening) for the screen."""
        if self.done:
            return "Finished", ""
        planned = self.plan[self.index]
        elapsed = self.clock() - self._started_at
        if self.phase == self.RECORD:
            return planned.title, f"Recording... {max(self.record_s - elapsed, 0):.1f}s"
        if self.phase == self.PREPARE:
            return planned.title, f"Get ready... {max(self.prepare_s - elapsed, 0):.1f}s"
        return planned.title, "Starting..."

    def on_frame(self) -> None:
        if self.done:
            return
        now = self.clock()
        if self.phase == self.IDLE:
            self._begin_prepare(now)
        elif self.phase == self.PREPARE and now - self._started_at >= self.prepare_s:
            self._begin_record(now)
        elif self.phase == self.RECORD and now - self._started_at >= self.record_s:
            self._finish(now)

    def _begin_prepare(self, now: float) -> None:
        planned = self.plan[self.index]
        self.phase, self._started_at = self.PREPARE, now
        # A Sampler during the countdown keeps the app from acting on the hand; its contents are dropped.
        self.engine.sampler = self.sampler_factory()
        attempt = f" (try {self.attempt} of {MAX_ATTEMPTS})" if self.attempt > 1 else ""
        self.say(f"[{self.index + 1}/{len(self.plan)}] {planned.title}{attempt}: {planned.instruction}.")

    def _begin_record(self, now: float) -> None:
        self.phase, self._started_at = self.RECORD, now
        self._started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.engine.sampler = self.sampler_factory()
        self.say("Recording started. Hold it.")

    def _finish(self, now: float) -> None:
        sampler, self.engine.sampler = self.engine.sampler, None
        planned = self.plan[self.index]
        self.say("Recording stopped.")
        outcome = self.enroller.save(planned, sampler, self._started_utc, now - self._started_at)
        self.outcomes.append(outcome)
        self.phase = self.IDLE
        if outcome.ok:
            self.say(f"Success: {outcome.message}")
            self.index, self.attempt = self.index + 1, 1
            self.finished = self.index >= len(self.plan)
            return
        self.say(f"Failed: {outcome.message}")
        self.attempt += 1
        if self.attempt > MAX_ATTEMPTS:
            self.failed = True
            self.say(f"Giving up after {MAX_ATTEMPTS} tries. Check the camera and lighting, then run this again.")


def run_camera_plan(
    cfg: AppConfig, enroller: Enroller, plan: list[PlannedSession], say=print, **runner_options
) -> SessionRunner:
    """Record a plan from the real camera. Raises FileNotFoundError or RuntimeError if the camera or model isn't there.

    runner_options go to SessionRunner (the timings and clock), so the whole path can be tried without waiting.
    """
    # Imported here because MediaPipe and OpenCV take seconds to load, and most commands don't need them.
    import cv2

    from gesture_control.engine import GestureEngine
    from gesture_control.os_control import DryRunController
    from gesture_control.overlay import ACCENT, AMBER, panel, text

    # A dry-run controller and an empty profile: while you record, nothing can press a key or move the mouse.
    engine = GestureEngine(cfg, DryRunController(), Profile())
    engine.preview_enabled = True
    runner = SessionRunner(engine, enroller, plan, say=say, **runner_options)
    stop = threading.Event()
    window = f"{cfg.ui.window_name} - Enrol gestures"
    opened = False

    def on_frame(image, _stats) -> None:
        nonlocal opened
        runner.on_frame()
        if runner.done:
            stop.set()
        if image is None:
            return
        title, state = runner.status_lines()
        panel(image, 0, 0, image.shape[1], 64, alpha=0.75)
        text(image, title, 12, 24, 0.5)
        text(image, state, 12, 50, 0.5, ACCENT if runner.phase == runner.RECORD else AMBER)
        if not opened:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            opened = True
        cv2.imshow(window, image)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            runner.cancel()
            stop.set()

    try:
        engine.run(stop, on_frame)
    finally:
        engine.sampler = None
        if opened:
            cv2.destroyAllWindows()
    return runner


# Reporting


def format_report(report: DatasetReport) -> str:
    lines = [f"Profile {report.profile_id!r}"]
    if not report.gestures:
        lines.append("No gestures are enrolled yet.")
    for g in report.gestures:
        state = "ready" if g.complete else "incomplete"
        extra = f", {g.invalid_sessions} invalid" if g.invalid_sessions else ""
        lines.append(f"  {g.name}  ({g.label})  {g.sessions} sessions, {g.valid_frames} valid frames{extra}  [{state}]")
    n = report.no_gesture
    lines.append(
        f"  No gesture  {n.sessions} sessions, {n.valid_frames} valid frames  [{'ready' if n.complete else 'incomplete'}]"
    )
    if report.issues:
        lines.append("Problems:")
        lines.extend(f"  {issue}" for issue in report.issues)
    lines.append(f"Ready for training: {'yes' if report.ready_for_training else 'no'}")
    return "\n".join(lines)


# Command line


def _count(value: str) -> int:
    n = int(value)
    if not MIN_SESSIONS <= n <= MAX_SESSIONS:
        raise argparse.ArgumentTypeError(f"choose between {MIN_SESSIONS} and {MAX_SESSIONS}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gesture_control.enrolment", description="Enrol your own gestures and record training samples."
    )
    parser.add_argument("--profile-id", default=DEFAULT_PROFILE_ID, help="whose dataset to use (default: %(default)s)")
    parser.add_argument("--camera", type=int, help="camera index (default: the app's)")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="enrol a new gesture and record its sessions")
    add.add_argument("name", nargs="?", help="a name for the gesture")
    add.add_argument("--from-profile", metavar="ID", help="use an existing custom gesture's id and name instead")
    add.add_argument("--sessions", type=_count, default=RECOMMENDED_SESSIONS)

    record = sub.add_parser("record", help="record more sessions for an enrolled gesture")
    record.add_argument("gesture", help="its name or id")
    record.add_argument("--sessions", type=_count, help="how many (default: enough to reach the recommended number)")

    nog = sub.add_parser("no-gesture", help="record what is not a gesture: neutral, movement, transitions, other poses")
    nog.add_argument("--rounds", type=int, default=1, choices=range(1, 4), help="how many times round the four kinds")

    sub.add_parser("list", help="show gestures and their sample counts")
    sub.add_parser("check", help="check every file and say whether the dataset is ready for training")

    delete = sub.add_parser("delete", help="delete a gesture and all of its samples")
    delete.add_argument("gesture", help="its name or id")
    delete.add_argument("--yes", action="store_true", help="don't ask for confirmation")

    clear = sub.add_parser("clear-no-gesture", help="delete the no-gesture samples")
    clear.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    return parser


def _read_profile(path: Path, say) -> Profile | None:
    """The saved settings, only to avoid reusing a name. Never changes the file, even a broken one."""
    if not path.exists():
        return None
    try:
        return profile_from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        say("Your settings file couldn't be read, so names can't be checked against your custom gestures.")
        return None


def _confirm(prompt: str, expected: str, assume_yes: bool, ask: Callable[[str], str]) -> bool:
    if assume_yes:
        return True
    try:
        answer = ask(f"{prompt}\nType {expected!r} to confirm: ")
    except (EOFError, KeyboardInterrupt):
        return False  # No one to ask, or they backed out: never delete on a guess.
    return answer.strip().casefold() == expected.casefold()


def _record(cfg: AppConfig, store: DatasetStore, plan: list[PlannedSession], say) -> int:
    runner = run_camera_plan(cfg, Enroller(store), plan, say)
    if runner.finished:
        say(f"Done: {runner.saved} sessions saved.")
        return 0
    if not runner.cancelled and not runner.failed:
        say("The camera stopped before recording finished.")
    return 1


def main(
    argv: list[str] | None = None,
    *,
    root: Path = DATASETS_ROOT,
    settings_path: Path = PROFILE_PATH,
    say: Callable[[str], None] = print,
    ask: Callable[[str], str] = input,
    config_loader: Callable[[], AppConfig] = load_config,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        profile = _read_profile(settings_path, say) if args.profile_id == DEFAULT_PROFILE_ID else None
        store = DatasetStore(root, args.profile_id, profile)
        return _run(args, store, say, ask, config_loader)
    except DatasetError as exc:
        say(f"Error: {exc}")
        return 2
    except (FileNotFoundError, RuntimeError) as exc:
        say(f"Error: {exc}")
        return 1


def _config(args: argparse.Namespace, config_loader) -> AppConfig:
    cfg = config_loader()
    if args.camera is not None:
        cfg.capture.camera_index = args.camera
    return cfg


def _run(args: argparse.Namespace, store: DatasetStore, say, ask, config_loader) -> int:
    command = args.command
    if command in ("list", "check"):
        report = store.validate()
        say(format_report(report))
        return 0 if command == "list" or report.ready_for_training else 1

    if command == "add":
        if bool(args.name) == bool(args.from_profile):
            raise DatasetError("Give either a name for the new gesture, or --from-profile with an existing id.")
        label = store.adopt_profile_gesture(args.from_profile) if args.from_profile else store.create_gesture(args.name)
        _, name = store.find_gesture(label)
        say(f'Enrolled "{name}" ({label}).')
        code = _record(_config(args, config_loader), store, gesture_plan(label, name, args.sessions), say)
        if code:
            say(f'"{name}" is enrolled but incomplete. Continue with: record "{name}"')
        return code

    if command == "record":
        label, name = store.find_gesture(args.gesture)
        count = args.sessions
        if count is None:
            have = next(g.sessions for g in store.list_gestures() if g.label == label)
            count = max(RECOMMENDED_SESSIONS - have, 1)
        return _record(_config(args, config_loader), store, gesture_plan(label, name, count), say)

    if command == "no-gesture":
        return _record(_config(args, config_loader), store, no_gesture_plan(args.rounds), say)

    if command == "delete":
        label, name = store.find_gesture(args.gesture)
        if not _confirm(f'This permanently deletes "{name}" and all of its recordings.', name, args.yes, ask):
            say("Nothing was deleted.")
            return 1
        say(f'Deleted "{name}" and {store.delete_gesture(label)} recording sessions.')
        return 0

    if command == "clear-no-gesture":
        if not _confirm("This permanently deletes the no-gesture recordings.", "no gesture", args.yes, ask):
            say("Nothing was deleted.")
            return 1
        say(f"Deleted {store.clear_no_gesture()} no-gesture recording sessions.")
        return 0
    raise AssertionError(command)  # pragma: no cover - argparse makes the command required


if __name__ == "__main__":
    sys.exit(main())
