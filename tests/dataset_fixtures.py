"""Shared helpers for the personalised dataset tests. No camera and no MediaPipe model are used.

Hands are built from landmarks the real MediaPipe model produced from photos (the repo's own fixture), with a
tiny amount of noise so that frames differ the way live frames do.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gesture_control.dataset import (
    NO_GESTURE_CATEGORIES,
    NO_GESTURE_LABEL,
    DatasetStore,
)
from gesture_control.detection import HandData

FIXTURES = np.load(Path(__file__).parent / "fixtures" / "real_hand_landmarks.npz")
POSES = ("assets_fist", "assets_thumb_up", "assets_victory", "assets_pointing_up")
FRAMES = 30  # A real three second recording has about this many or more.


def _prefix(photo: str) -> str:
    return next(k for k in FIXTURES.files if f"|{photo}|raw|0|" in k).rsplit("|", 1)[0]


def hand_of(photo: str = "assets_thumb_up", rng: np.random.Generator | None = None) -> HandData:
    prefix = _prefix(photo)
    world = FIXTURES[f"{prefix}|world"].astype(float)
    image = FIXTURES[f"{prefix}|image"].astype(float)
    aspect = float(FIXTURES[f"{prefix}|aspect"])
    if rng is not None:
        world = world + rng.normal(0, 1e-4, world.shape)
        image = image + rng.normal(0, 1e-4, image.shape)
    return HandData(image, world, image, aspect, "Right", 0.93)


def hands_of(count: int = FRAMES, photo: str = "assets_thumb_up", seed: int = 0) -> list[HandData]:
    rng = np.random.default_rng(seed)
    return [hand_of(photo, rng) for _ in range(count)]


def bad_hand(kind: str = "nan") -> HandData:
    hand = hand_of()
    if kind == "nan":
        hand.world[3, 1] = np.nan
    elif kind == "inf":
        hand.raw_image[0, 0] = np.inf
    elif kind == "short":
        hand.world = hand.world[:20]
    elif kind == "flat":
        hand.raw_image = hand.raw_image[:, :2]
    elif kind == "no_size":
        hand.world[9] = hand.world[0]
    elif kind == "aspect":
        hand.aspect = 0.0
    elif kind == "score":
        hand.score = 2.0
    else:
        raise ValueError(kind)
    return hand


def record_gesture(store: DatasetStore, label: str, sessions: int = 3, photo: str = "assets_thumb_up"):
    return [store.add_session(label, hands_of(FRAMES, photo, seed=n), no_hand_frames=2) for n in range(sessions)]


def record_no_gesture(store: DatasetStore, categories=NO_GESTURE_CATEGORIES):
    return [
        store.add_session(NO_GESTURE_LABEL, hands_of(FRAMES, POSES[n % len(POSES)], seed=50 + n), category=category)
        for n, category in enumerate(categories)
    ]


def ready_store(root: Path, profile_id: str = "default", names=("Wave", "Salute")) -> tuple[DatasetStore, list[str]]:
    """A store whose dataset is complete: every gesture has three sessions and no-gesture has all four kinds."""
    store = DatasetStore(root, profile_id)
    labels = []
    for n, name in enumerate(names):
        label = store.create_gesture(name)
        record_gesture(store, label, 3, POSES[n % len(POSES)])
        labels.append(label)
    record_no_gesture(store)
    assert store.validate().ready_for_training
    return store, labels


# Damaging a saved dataset, as a crash, a bad disk or a person editing a file might.


def read_manifest(store: DatasetStore) -> dict:
    return json.loads(store.manifest_path.read_text(encoding="utf-8"))


def write_manifest(store: DatasetStore, data: dict) -> None:
    store.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def session_file(store: DatasetStore, index: int = 0) -> Path:
    return store.directory / read_manifest(store)["sessions"][index]["file"]


def rewrite_session(store: DatasetStore, index: int, change) -> None:
    """Change a session's content and make the manifest agree with it, so only the content is wrong."""
    import hashlib

    manifest = read_manifest(store)
    entry = manifest["sessions"][index]
    path = store.directory / entry["file"]
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    text = json.dumps(document, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    entry["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    entry["frames"] = len(document.get("frames", []))
    write_manifest(store, manifest)
