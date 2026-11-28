"""Personalised gesture dataset: enrol your own gestures and store landmark samples for training.

This module only stores and checks data. It never touches the camera, MediaPipe or the actions the
app performs, and it trains nothing. gesture_control/enrolment.py records the samples.

Layout, under ``user_data/datasets/`` (that folder is already git-ignored)::

    <profile_id>/                      "default": the app has one profile, see below
        dataset.json                   manifest: gestures and an index of sessions, with checksums
        sessions/
            <gesture dir>/             "custom_<id>" for a gesture, "no_gesture" for the no-gesture class
                <session_id>.json      one recording session: a header and its frames

A *session* is one short recording (about three seconds) of one gesture, or of the no-gesture class.
Plan on 3 to 5 sessions per gesture. A session file holds, for every frame in which a hand was found::

    {"world":     21 x [x, y, z],   # MediaPipe world landmarks, metres around the hand's centre
     "raw_image": 21 x [x, y, z],   # MediaPipe image landmarks, x and y as a fraction of the frame
     "aspect":    frame width / height,
     "handedness": "Left" | "Right", "score": detector confidence}

These are the same arrays the live recognizer reads from detection.HandData, in MediaPipe's landmark
order, so nothing is converted or invented here:

* ``world`` is what the recognizer measures finger angles and distances on. It does not depend on how
  far the hand is from the camera, and the recognizer divides lengths by palm size to remove hand size.
* ``raw_image`` and ``aspect`` are what custom_gestures.pose_features uses for the direction a hand
  points. Together with ``world`` they let Phase 2 rebuild exactly the features the app uses today, or
  normalise the landmarks itself, from one stored copy. Smoothed ``HandData.image`` is not stored: it
  is only for drawing, and it lags behind the hand.

Frames without a hand carry no landmarks, so they are counted in the session's ``stats`` and never stored
as samples. That includes the no-gesture class: "no hand" is not "a hand doing nothing".

Profiles: the app keeps a single settings file, so there is one profile, ``default``. Datasets are stored per
``profile_id`` anyway, and the store never reads or writes another profile's folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

from config import ROOT
from gesture_control.custom_gestures import MIN_SAMPLES
from gesture_control.profile import BUILTINS, Profile, new_custom_id
from gesture_control.recognizer import MIDDLE_MCP, WRIST

log = logging.getLogger(__name__)

DATASETS_ROOT = ROOT / "user_data" / "datasets"
DEFAULT_PROFILE_ID = "default"

DATASET_FORMAT = "owlnyx-gesture-dataset"
SESSION_FORMAT = "owlnyx-gesture-session"
DATASET_VERSION = 1
MANIFEST_NAME = "dataset.json"

NUM_LANDMARKS = 21
COORD_DIMS = 3
LANDMARK_SPEC = {
    "num_landmarks": NUM_LANDMARKS,
    "dims": COORD_DIMS,
    "order": "MediaPipe hand landmarks 0 (wrist) to 20 (little finger tip)",
    "world": "metres, centred on the hand (detection.HandData.world)",
    "raw_image": "x and y as a fraction of the frame, z relative to the wrist (detection.HandData.raw_image)",
    "aspect": "frame width / frame height",
    "smoothed": "world is smoothed by the app's One-Euro filter, as it is when recognising live; raw_image is not",
}

# The no-gesture class. Gesture labels always start with "custom:", so this can never clash with one.
NO_GESTURE_LABEL = "__no_gesture__"
NO_GESTURE_DIR = "no_gesture"
NO_GESTURE_CATEGORIES = ("neutral", "movement", "transition", "other_pose")

MIN_SESSIONS = 3  # Sessions needed per gesture, and for the no-gesture class, before training.
RECOMMENDED_SESSIONS = 5
MIN_FRAMES_PER_SESSION = MIN_SAMPLES  # The same minimum the app uses when it records a custom pose.
MIN_VISIBLE_FRACTION = 0.7  # Of the frames in a session, at least this share must have a usable hand.
MAX_NAME_LENGTH = 40

_PROFILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_GESTURE_LABEL = re.compile(r"^custom:[A-Za-z0-9_-]{1,32}$")
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NAME_PUNCTUATION = " -_.'"
_RESERVED_NAMES = {"no gesture", "no_gesture", "__no_gesture__", "none"}

ERROR = "error"  # Data is invalid, corrupt or missing. Never trainable.
INCOMPLETE = "incomplete"  # Data is valid but there isn't enough of it yet.
WARNING = "warning"  # Worth knowing, does not block training.


class DatasetError(ValueError):
    """Base for everything wrong with a dataset, worded for the person using the app."""


class InvalidGestureName(DatasetError):
    pass


class DuplicateGesture(DatasetError):
    pass


class UnknownGesture(DatasetError):
    pass


class InvalidSample(DatasetError):
    pass


class RecordingRejected(DatasetError):
    pass


class CorruptDataset(DatasetError):
    pass


class DatasetNotReady(DatasetError):
    pass


class HandLike(Protocol):
    """What the engine's Sampler collects per frame: a detection.HandData."""

    world: np.ndarray
    raw_image: np.ndarray
    aspect: float
    handedness: str
    score: float


@dataclass(frozen=True)
class Frame:
    world: np.ndarray  # 21 x 3
    raw_image: np.ndarray  # 21 x 3
    aspect: float
    handedness: str
    score: float


@dataclass(frozen=True)
class Issue:
    severity: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.where}: {self.message}"


@dataclass
class ClassSummary:
    label: str
    name: str
    sessions: int = 0  # Valid sessions only.
    valid_frames: int = 0  # Only frames from sessions that passed every check.
    invalid_sessions: int = 0  # Sessions that are listed but failed a check (corrupt, missing, too short).
    complete: bool = False  # Enough valid sessions, and none that are invalid.


@dataclass
class DatasetReport:
    profile_id: str
    gestures: list[ClassSummary] = field(default_factory=list)
    no_gesture: ClassSummary = field(default_factory=lambda: ClassSummary(NO_GESTURE_LABEL, "No gesture"))
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def incomplete(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == INCOMPLETE]

    @property
    def ready_for_training(self) -> bool:
        """True only if there is a gesture and nothing is invalid, corrupt or missing."""
        return bool(self.gestures) and not self.errors and not self.incomplete


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    label: str
    valid_frames: int
    rejected_frames: int
    no_hand_frames: int


@dataclass
class TrainingData:
    """Everything a Phase 2 classifier needs, one row per frame. Only built from a ready dataset."""

    labels: list[str]  # Gesture id, or NO_GESTURE_LABEL, per frame.
    names: dict[str, str]  # Label -> display name.
    session_ids: list[str]  # Lets Phase 2 split train and test by session, not by frame.
    world: np.ndarray  # N x 21 x 3
    raw_image: np.ndarray  # N x 21 x 3
    aspect: np.ndarray  # N


# Names and landmarks


def normalise_name(name: str) -> str:
    return " ".join(name.split())


def _name_key(name: str) -> str:
    return normalise_name(name).casefold()


def validate_gesture_name(name: object, taken: Iterable[str] = ()) -> str:
    """The cleaned name, or an InvalidGestureName / DuplicateGesture that says what to change."""
    if not isinstance(name, str):
        raise InvalidGestureName("A gesture name must be text.")
    cleaned = normalise_name(name)
    if not cleaned:
        raise InvalidGestureName("Give the gesture a name.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise InvalidGestureName(f"Keep the gesture name to {MAX_NAME_LENGTH} characters or fewer.")
    bad = sorted({c for c in cleaned if not (c.isalnum() or c in _NAME_PUNCTUATION)})
    if bad:
        raise InvalidGestureName(f"The name can use letters, numbers, spaces and - _ . ' only. Remove: {' '.join(bad)}")
    if cleaned.casefold() in _RESERVED_NAMES:
        raise InvalidGestureName(f'"{cleaned}" is reserved. Choose another name.')
    if any(_name_key(t) == cleaned.casefold() for t in taken):
        raise DuplicateGesture(f'You already have a gesture called "{cleaned}". Choose another name.')
    return cleaned


def validate_landmarks(value: object, what: str = "landmarks") -> np.ndarray:
    """A 21 x 3 float array of finite numbers, or an InvalidSample."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidSample(f"{what} are not a table of numbers ({exc}).") from exc
    if array.shape != (NUM_LANDMARKS, COORD_DIMS):
        raise InvalidSample(
            f"{what} must be {NUM_LANDMARKS} landmarks with {COORD_DIMS} coordinates each, "
            f"but the shape is {tuple(array.shape)}."
        )
    if not np.isfinite(array).all():
        raise InvalidSample(f"{what} contain missing (NaN) or infinite values.")
    return array


def frame_from_hand(hand: HandLike) -> Frame:
    """Check one detector result and make a Frame from it. Raises InvalidSample if it can't be used."""
    try:
        world_in, image_in = hand.world, hand.raw_image
        aspect, handedness, score = hand.aspect, hand.handedness, hand.score
    except AttributeError as exc:
        raise InvalidSample(f"The hand result is incomplete: {exc}.") from exc
    return _checked_frame(world_in, image_in, aspect, handedness, score)


def _checked_frame(world, raw_image, aspect, handedness, score) -> Frame:
    world = validate_landmarks(world, "World landmarks")
    raw_image = validate_landmarks(raw_image, "Image landmarks")
    try:
        aspect, score = float(aspect), float(score)
    except (TypeError, ValueError) as exc:
        raise InvalidSample("Frame aspect ratio and score must be numbers.") from exc
    if not (np.isfinite(aspect) and aspect > 0):
        raise InvalidSample(f"Frame aspect ratio must be above zero, but it is {aspect}.")
    if not (np.isfinite(score) and 0.0 <= score <= 1.0):
        raise InvalidSample(f"Detector score must be between 0 and 1, but it is {score}.")
    if not isinstance(handedness, str) or not handedness:
        raise InvalidSample("Handedness must be text such as Left or Right.")
    # Every recognizer feature is divided by this length, so a hand without one can't be used.
    if float(np.linalg.norm(world[WRIST] - world[MIDDLE_MCP])) < 1e-6:
        raise InvalidSample("The wrist and middle knuckle are at the same point, so the hand has no size.")
    return Frame(world, raw_image, aspect, handedness, score)


def _frame_to_dict(frame: Frame) -> dict:
    return {
        "world": np.round(frame.world, 6).tolist(),
        "raw_image": np.round(frame.raw_image, 6).tolist(),
        "aspect": round(frame.aspect, 6),
        "handedness": frame.handedness,
        "score": round(frame.score, 4),
    }


def _frame_from_dict(data: object) -> Frame:
    if not isinstance(data, dict):
        raise InvalidSample("A frame must be an object.")
    missing = [k for k in ("world", "raw_image", "aspect", "handedness", "score") if k not in data]
    if missing:
        raise InvalidSample(f"A frame is missing: {', '.join(missing)}.")
    return _checked_frame(data["world"], data["raw_image"], data["aspect"], data["handedness"], data["score"])


# Paths and files


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _label_dir(label: str) -> str:
    return NO_GESTURE_DIR if label == NO_GESTURE_LABEL else label.replace(":", "_")


def _atomic_write(path: Path, text: str) -> None:
    """Via a temporary file, so a crash mid-save can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class _Manifest:
    created_utc: str
    gestures: list[dict]  # {"id", "name", "created_utc"}
    sessions: list[dict]  # {"session_id", "label", "category", "file", "frames", "sha256"}
    issues: list[Issue] = field(default_factory=list)  # Non-fatal problems found while reading.

    def gesture(self, label: str) -> dict | None:
        return next((g for g in self.gestures if g["id"] == label), None)

    def sessions_of(self, label: str) -> list[dict]:
        return [s for s in self.sessions if s["label"] == label]


class DatasetStore:
    """One profile's dataset. It only ever reads and writes inside that profile's own folder."""

    def __init__(
        self,
        root: Path = DATASETS_ROOT,
        profile_id: str = DEFAULT_PROFILE_ID,
        profile: Profile | None = None,
    ) -> None:
        """profile, if given, is only read: its custom gesture and built-in names can't be reused."""
        if not isinstance(profile_id, str) or not _PROFILE_ID.match(profile_id):
            raise DatasetError("A profile id can use letters, numbers, - and _ only, and must start with one.")
        self.root = Path(root)
        self.profile_id = profile_id
        self.profile = profile
        self.directory = self.root / profile_id
        self.manifest_path = self.directory / MANIFEST_NAME
        self._sessions_dir = self.directory / "sessions"

    # Enrolment

    def create_gesture(self, name: str) -> str:
        """Enrol a new gesture and return its stable id (the same "custom:..." form the app uses)."""
        manifest = self._load_for_update()
        cleaned = validate_gesture_name(name, self._taken_names(manifest))
        label = new_custom_id()
        while manifest.gesture(label) is not None:
            label = new_custom_id()
        return self._add_gesture(manifest, label, cleaned)

    def adopt_profile_gesture(self, gesture_id: str) -> str:
        """Collect samples for a custom gesture the profile already has, keeping its id and name."""
        profile_gesture = self.profile.find_custom(gesture_id) if self.profile else None
        if profile_gesture is None:
            raise UnknownGesture("That gesture isn't one of your custom gestures.")
        if not _GESTURE_LABEL.match(profile_gesture.id):
            raise DatasetError(f'The id of "{profile_gesture.name}" can\'t be used as a dataset label.')
        manifest = self._load_for_update()
        if manifest.gesture(profile_gesture.id) is not None:
            raise DuplicateGesture(f'"{profile_gesture.name}" is already enrolled.')
        cleaned = validate_gesture_name(profile_gesture.name, self._taken_names(manifest, skip=profile_gesture.id))
        return self._add_gesture(manifest, profile_gesture.id, cleaned)

    def add_session(
        self,
        label: str,
        hands: Sequence[HandLike],
        *,
        no_hand_frames: int = 0,
        category: str | None = None,
        started_utc: str | None = None,
        duration_s: float = 0.0,
    ) -> SessionResult:
        """Check and save one recording session. Raises RecordingRejected or InvalidSample, saving nothing.

        hands holds the detector result of every frame in which a hand was found; no_hand_frames counts the
        frames without one. Single frames with unusable landmarks are left out and counted in the result,
        and a session with too many of them is rejected.
        """
        manifest = self._load_for_update()
        if label == NO_GESTURE_LABEL:
            if category not in NO_GESTURE_CATEGORIES:
                raise DatasetError(f"A no-gesture session needs a category: {', '.join(NO_GESTURE_CATEGORIES)}.")
        else:
            if manifest.gesture(label) is None:
                raise UnknownGesture("That gesture isn't enrolled. Create it first.")
            if category is not None:
                raise DatasetError("Only no-gesture sessions have a category.")
        if not isinstance(no_hand_frames, int) or no_hand_frames < 0:
            raise DatasetError("The number of frames without a hand can't be negative.")

        frames: list[Frame] = []
        rejected: list[str] = []
        for index, hand in enumerate(hands):
            try:
                frames.append(frame_from_hand(hand))
            except InvalidSample as exc:
                rejected.append(f"frame {index}: {exc}")
        self._check_recording(len(frames), rejected, no_hand_frames)

        session_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{new_custom_id()[-6:]}"
        started = started_utc or _now()
        document = {
            "format": SESSION_FORMAT,
            "version": DATASET_VERSION,
            "profile_id": self.profile_id,
            "label": label,
            "category": category,
            "session_id": session_id,
            "started_utc": started,
            "duration_s": round(float(duration_s), 3),
            "stats": {
                "valid_frames": len(frames),
                "rejected_frames": len(rejected),
                "no_hand_frames": no_hand_frames,
            },
            "frames": [_frame_to_dict(f) for f in frames],
        }
        text = json.dumps(document, separators=(",", ":"))
        path = self._session_path(label, session_id)
        _atomic_write(path, text)
        manifest.sessions.append(
            {
                "session_id": session_id,
                "label": label,
                "category": category,
                "file": path.relative_to(self.directory).as_posix(),
                "frames": len(frames),
                "sha256": _sha256(text.encode("utf-8")),
            }
        )
        try:
            self._save_manifest(manifest)
        except OSError:
            path.unlink(missing_ok=True)  # Don't leave a file that nothing points at.
            raise
        return SessionResult(session_id, label, len(frames), len(rejected), no_hand_frames)

    @staticmethod
    def _check_recording(valid: int, rejected: list[str], no_hand: int) -> None:
        total = valid + len(rejected) + no_hand
        if total == 0:
            raise RecordingRejected("The recording is empty: no frames were captured. Check the camera and try again.")
        if valid == 0:
            detail = f" The first problem: {rejected[0]}" if rejected else ""
            raise RecordingRejected(f"No hand was detected during the recording.{detail}")
        if valid < MIN_FRAMES_PER_SESSION:
            raise RecordingRejected(
                f"Only {valid} usable frames were captured, and at least {MIN_FRAMES_PER_SESSION} are needed. "
                "Keep your hand in view for the whole recording."
            )
        if valid / total < MIN_VISIBLE_FRACTION:
            raise RecordingRejected(
                f"Your hand was usable in only {valid} of {total} frames "
                f"({no_hand} without a hand, {len(rejected)} with unusable landmarks). Keep it in view and try again."
            )

    # Management

    def find_gesture(self, reference: str) -> tuple[str, str]:
        """(id, name) of an enrolled gesture, found by its id or by its name (ignoring case and spacing)."""
        manifest = self._load_for_update() if self.manifest_path.exists() else None
        gestures = manifest.gestures if manifest else []
        for gesture in gestures:
            if gesture["id"] == reference:
                return gesture["id"], gesture["name"]
        key = _name_key(reference) if isinstance(reference, str) else ""
        for gesture in gestures:
            if _name_key(gesture["name"]) == key:
                return gesture["id"], gesture["name"]
        raise UnknownGesture(f'No enrolled gesture is called "{reference}".')

    def list_gestures(self) -> list[ClassSummary]:
        """Enrolled gestures with their session and valid-sample counts. Reads and checks every file."""
        return self.validate().gestures

    def delete_gesture(self, label: str) -> int:
        """Delete one gesture and all its samples, and nothing else. Returns the sessions removed."""
        if label == NO_GESTURE_LABEL:
            raise DatasetError("The no-gesture samples aren't a gesture. Use clear_no_gesture to remove them.")
        manifest = self._load_for_update()
        if manifest.gesture(label) is None:
            raise UnknownGesture("That gesture isn't enrolled.")
        return self._remove_label(manifest, label, drop_gesture=True)

    def clear_no_gesture(self) -> int:
        """Delete the recorded no-gesture samples, so they can be recorded again."""
        return self._remove_label(self._load_for_update(), NO_GESTURE_LABEL, drop_gesture=False)

    def _remove_label(self, manifest: _Manifest, label: str, drop_gesture: bool) -> int:
        removed = len(manifest.sessions_of(label))
        manifest.sessions = [s for s in manifest.sessions if s["label"] != label]
        if drop_gesture:
            manifest.gestures = [g for g in manifest.gestures if g["id"] != label]
        # The index goes first: a crash after it leaves unreferenced files, which are harmless.
        self._save_manifest(manifest)
        folder = self._sessions_dir / _label_dir(label)
        if folder.parent == self._sessions_dir and folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder, ignore_errors=True)
        return removed

    def validate(self) -> DatasetReport:
        """Check everything on disk. Never raises for bad data: it is reported as issues instead."""
        report = DatasetReport(self.profile_id)
        if not self.manifest_path.exists():
            report.issues.append(Issue(INCOMPLETE, "dataset", "No gestures are enrolled yet."))
            return report
        try:
            manifest = self._read_manifest()
        except CorruptDataset as exc:
            report.issues.append(Issue(ERROR, MANIFEST_NAME, str(exc)))
            return report
        report.issues.extend(manifest.issues)

        known = {g["id"] for g in manifest.gestures} | {NO_GESTURE_LABEL}
        good: dict[str, list[int]] = {label: [] for label in known}
        bad: dict[str, int] = {label: 0 for label in known}
        valid_sessions: set[str] = set()
        indexed_files = set()
        for entry in manifest.sessions:
            indexed_files.add(entry["file"])
            if entry["label"] not in known:
                report.issues.append(Issue(ERROR, entry["file"], "Its gesture isn't enrolled."))
                continue
            frames, issues = self._verify_session(entry)
            report.issues.extend(issues)
            if frames:
                good[entry["label"]].append(frames)
                valid_sessions.add(entry["session_id"])
            else:
                bad[entry["label"]] += 1

        seen = set()
        for gesture in manifest.gestures:
            if gesture["id"] in seen:
                continue
            seen.add(gesture["id"])
            report.gestures.append(self._summarise(gesture["id"], gesture["name"], good, bad, report.issues))
        report.no_gesture = self._summarise(NO_GESTURE_LABEL, "No gesture", good, bad, report.issues)
        self._check_no_gesture_categories(manifest, valid_sessions, report)
        self._check_orphans(indexed_files, report)
        return report

    @staticmethod
    def _summarise(
        label: str, name: str, good: dict[str, list[int]], bad: dict[str, int], issues: list[Issue]
    ) -> ClassSummary:
        counts = good.get(label, [])
        summary = ClassSummary(
            label, name, sessions=len(counts), valid_frames=sum(counts), invalid_sessions=bad.get(label, 0)
        )
        if len(counts) < MIN_SESSIONS:
            issues.append(
                Issue(
                    INCOMPLETE,
                    name,
                    f"Has {len(counts)} valid recording sessions, and needs at least {MIN_SESSIONS} "
                    f"(about {RECOMMENDED_SESSIONS} is better).",
                )
            )
        summary.complete = len(counts) >= MIN_SESSIONS and summary.invalid_sessions == 0
        return summary

    def _check_no_gesture_categories(
        self, manifest: _Manifest, valid_sessions: set[str], report: DatasetReport
    ) -> None:
        """Every kind of "not a gesture" must be represented by at least one valid session."""
        covered = set()
        for entry in manifest.sessions_of(NO_GESTURE_LABEL):
            category = entry.get("category")
            if category not in NO_GESTURE_CATEGORIES:
                report.issues.append(Issue(ERROR, entry["file"], f"Unknown no-gesture category {category!r}."))
                report.no_gesture.complete = False
            elif entry["session_id"] in valid_sessions:
                covered.add(category)
        for category in NO_GESTURE_CATEGORIES:
            if category not in covered:
                report.issues.append(Issue(INCOMPLETE, report.no_gesture.name, f"No valid {category!r} recording yet."))
                report.no_gesture.complete = False

    def _check_orphans(self, indexed: set[str], report: DatasetReport) -> None:
        if not self._sessions_dir.is_dir():
            return
        for path in sorted(self._sessions_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(self.directory).as_posix()
                if rel not in indexed:
                    report.issues.append(Issue(WARNING, rel, "Not listed in the dataset, so it is ignored."))

    def load_training_data(self) -> TrainingData:
        """All samples as arrays for Phase 2. Refuses unless the whole dataset is valid and complete."""
        report = self.validate()
        if not report.ready_for_training:
            problems = "; ".join(str(i) for i in (report.errors + report.incomplete)[:5])
            raise DatasetNotReady(f"The dataset isn't ready for training. {problems}")
        manifest = self._read_manifest()
        names = {g["id"]: g["name"] for g in manifest.gestures}
        names[NO_GESTURE_LABEL] = "No gesture"
        labels: list[str] = []
        session_ids: list[str] = []
        worlds, images, aspects = [], [], []
        for entry in manifest.sessions:
            for frame in self._load_session(entry)[1]:
                labels.append(entry["label"])
                session_ids.append(entry["session_id"])
                worlds.append(frame.world)
                images.append(frame.raw_image)
                aspects.append(frame.aspect)
        return TrainingData(labels, names, session_ids, np.array(worlds), np.array(images), np.array(aspects))

    # Reading and writing the manifest

    def _taken_names(self, manifest: _Manifest, skip: str | None = None) -> list[str]:
        names = [g["name"] for g in manifest.gestures if g["id"] != skip]
        if self.profile is not None:
            names += [g.name for g in self.profile.custom if g.id != skip]
        return names + [info.name for info in BUILTINS.values()]

    def _add_gesture(self, manifest: _Manifest, label: str, name: str) -> str:
        manifest.gestures.append({"id": label, "name": name, "created_utc": _now()})
        self._save_manifest(manifest)
        return label

    def _session_path(self, label: str, session_id: str) -> Path:
        if label != NO_GESTURE_LABEL and not _GESTURE_LABEL.match(label):
            raise DatasetError(f"{label!r} isn't a valid gesture id.")
        if not _SESSION_ID.match(session_id):
            raise DatasetError(f"{session_id!r} isn't a valid session id.")
        return self._sessions_dir / _label_dir(label) / f"{session_id}.json"

    def _load_for_update(self) -> _Manifest:
        """The manifest to change: a new one if there is none, and never one that has problems."""
        if not self.manifest_path.exists():
            return _Manifest(created_utc=_now(), gestures=[], sessions=[])
        manifest = self._read_manifest()
        if manifest.issues:
            raise CorruptDataset(
                f"The dataset has problems, so it wasn't changed: {manifest.issues[0].message} Fix or remove it first."
            )
        return manifest

    def _save_manifest(self, manifest: _Manifest) -> None:
        document = {
            "format": DATASET_FORMAT,
            "version": DATASET_VERSION,
            "profile_id": self.profile_id,
            "created_utc": manifest.created_utc,
            "updated_utc": _now(),
            "landmark_spec": LANDMARK_SPEC,
            "gestures": manifest.gestures,
            "sessions": manifest.sessions,
        }
        _atomic_write(self.manifest_path, json.dumps(document, indent=2))

    def _read_manifest(self) -> _Manifest:
        """Raises CorruptDataset if the file can't be used at all. Smaller problems go in .issues."""
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CorruptDataset(f"The dataset file can't be read ({exc}).") from exc
        if not isinstance(data, dict) or data.get("format") != DATASET_FORMAT:
            raise CorruptDataset("This isn't an OwlNyx gesture dataset file.")
        if data.get("version") != DATASET_VERSION:
            raise CorruptDataset(f"Unsupported dataset version {data.get('version')!r}. Expected {DATASET_VERSION}.")
        gestures, sessions = data.get("gestures"), data.get("sessions")
        if not isinstance(gestures, list) or not isinstance(sessions, list):
            raise CorruptDataset("The dataset file is missing its gesture or session list.")
        for item, keys in ((gestures, ("id", "name")), (sessions, ("session_id", "label", "file", "frames", "sha256"))):
            for entry in item:
                if not isinstance(entry, dict) or any(k not in entry for k in keys):
                    raise CorruptDataset(f"An entry in the dataset file is incomplete (needs {', '.join(keys)}).")
        manifest = _Manifest(str(data.get("created_utc", "")), gestures, sessions)
        self._check_manifest(manifest, data)
        return manifest

    def _check_manifest(self, manifest: _Manifest, data: dict) -> None:
        add = manifest.issues.append
        if data.get("profile_id") != self.profile_id:
            add(
                Issue(
                    ERROR,
                    MANIFEST_NAME,
                    f"This dataset belongs to profile {data.get('profile_id')!r}, not {self.profile_id!r}.",
                )
            )
        ids, names = set(), set()
        for gesture in manifest.gestures:
            label, name = gesture["id"], gesture["name"]
            if not isinstance(label, str) or not _GESTURE_LABEL.match(label):
                add(Issue(ERROR, MANIFEST_NAME, f"Gesture id {label!r} isn't valid."))
            if label in ids:
                add(Issue(ERROR, MANIFEST_NAME, f"Gesture id {label!r} appears more than once."))
            ids.add(label)
            if not isinstance(name, str) or not normalise_name(name):
                add(Issue(ERROR, MANIFEST_NAME, f"Gesture {label!r} has no name."))
                continue
            if _name_key(name) in names:
                add(Issue(ERROR, MANIFEST_NAME, f'Gesture name "{name}" appears more than once.'))
            names.add(_name_key(name))
        session_ids = set()
        for session in manifest.sessions:
            if session["session_id"] in session_ids:
                add(Issue(ERROR, MANIFEST_NAME, f"Session {session['session_id']!r} is listed more than once."))
            session_ids.add(session["session_id"])

    # Reading one session

    def _load_session(self, entry: dict) -> tuple[dict, list[Frame]]:
        """The session's header and frames. Raises CorruptDataset or InvalidSample if it can't be trusted."""
        label, session_id = entry["label"], entry["session_id"]
        expected = self._session_path(label, session_id)
        if entry["file"] != expected.relative_to(self.directory).as_posix():
            raise CorruptDataset(f"It points at {entry['file']!r}, outside where this gesture's files belong.")
        try:
            raw = expected.read_bytes()
        except OSError as exc:
            raise CorruptDataset(f"The file is missing or unreadable ({exc.strerror or exc}).") from exc
        if _sha256(raw) != entry["sha256"]:
            raise CorruptDataset("The file has changed since it was saved (checksum mismatch).")
        try:
            document = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise CorruptDataset(f"The file isn't valid JSON ({exc}).") from exc
        if not isinstance(document, dict) or document.get("format") != SESSION_FORMAT:
            raise CorruptDataset("It isn't an OwlNyx session file.")
        for key, value in (("profile_id", self.profile_id), ("label", label), ("session_id", session_id)):
            if document.get(key) != value:
                raise CorruptDataset(f"Its {key} is {document.get(key)!r}, but the dataset lists {value!r}.")
        raw_frames = document.get("frames")
        if not isinstance(raw_frames, list):
            raise CorruptDataset("It has no list of frames.")
        if not raw_frames:
            raise InvalidSample("The recording is empty.")
        return document, [_frame_from_dict(f) for f in raw_frames]

    def _verify_session(self, entry: dict) -> tuple[int, list[Issue]]:
        """(valid frame count, issues). The count is 0 for a session that failed any check."""
        where = entry["file"]
        try:
            document, frames = self._load_session(entry)
        except (CorruptDataset, InvalidSample, DatasetError) as exc:
            return 0, [Issue(ERROR, where, str(exc))]
        except Exception as exc:  # A damaged file must be reported, never crash the check.
            log.warning("Unexpected problem reading %s: %r", where, exc)
            return 0, [Issue(ERROR, where, f"The file can't be read ({exc!r}).")]
        if len(frames) != entry["frames"]:
            return 0, [Issue(ERROR, where, f"It has {len(frames)} frames, but the dataset lists {entry['frames']}.")]
        if len(frames) < MIN_FRAMES_PER_SESSION:
            return 0, [
                Issue(
                    INCOMPLETE, where, f"Only {len(frames)} frames, and at least {MIN_FRAMES_PER_SESSION} are needed."
                )
            ]
        return len(frames), []
