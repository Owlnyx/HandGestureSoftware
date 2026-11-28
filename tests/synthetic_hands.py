"""Synthetic hands for the personal-model tests. NOT real data: results on these say the code works, not that
the model will work on a real person's hand (see the report that goes with Phase 2).

A hand is 21 world landmarks built from a skeleton with a curl per finger (0 straight, 1 fully bent), then
given a per-session size and roll and per-frame jitter, the way different takes of a real gesture differ. They
go through the real DatasetStore, so the stored format is exactly Phase 1's.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from gesture_control.dataset import NO_GESTURE_CATEGORIES, NO_GESTURE_LABEL, DatasetStore

# Curl of (thumb, index, middle, ring, pinky).
GESTURES = {
    "Clench": (1.0, 1.0, 1.0, 1.0, 1.0),
    "Point": (1.0, 0.0, 1.0, 1.0, 1.0),
    "Peace": (1.0, 0.0, 0.0, 1.0, 1.0),
    "Call": (0.0, 1.0, 1.0, 1.0, 0.0),
    "Spread": (0.0, 0.0, 0.0, 0.0, 0.0),
}
_BASES = [(-0.035, -0.02), (-0.03, -0.09), (-0.01, -0.09), (0.01, -0.09), (0.03, -0.09)]
_SEGMENTS = [(0.04, 0.03, 0.025), (0.04, 0.025, 0.02), (0.045, 0.028, 0.022), (0.04, 0.025, 0.02), (0.032, 0.02, 0.018)]
_LEAN = [-0.6, 0.0, 0.0, 0.0, 0.0]


def hand_world(curls, scale: float = 1.0, roll: float = 0.0, rng=None, jitter: float = 0.002) -> np.ndarray:
    points = np.zeros((21, 3))
    for finger, curl in enumerate(curls):
        position = np.array([*_BASES[finger], 0.0])
        points[1 + 4 * finger] = position
        angle = 0.0
        for joint in range(3):
            angle += float(curl) * 1.3
            direction = np.array([np.sin(_LEAN[finger]), -np.cos(angle), np.sin(angle)])
            position = position + _SEGMENTS[finger][joint] * direction / np.linalg.norm(direction)
            points[2 + 4 * finger + joint] = position
    c, s = np.cos(roll), np.sin(roll)
    points = (points @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T) * scale
    if rng is not None:
        points = points + rng.normal(0, jitter, points.shape)
    return points


def make_hand(world: np.ndarray, aspect: float = 1.78):
    """What the detector gives: world landmarks plus image landmarks (placed in the frame, unrelated to world)."""
    image = np.column_stack([0.5 + world[:, 0] * 3, 0.5 + world[:, 1] * 3, world[:, 2]])
    return SimpleNamespace(world=world, raw_image=image, image=image, aspect=aspect, handedness="Right", score=0.9)


def _session_hands(kind, curls_for_frame, frames, rng):
    scale, roll = rng.uniform(0.85, 1.15), rng.normal(0, 0.15)
    offset = rng.normal(0, 0.05, 5)
    return [make_hand(hand_world(np.clip(curls_for_frame(i) + offset, 0, 1), scale, roll, rng)) for i in range(frames)]


def gesture_hands(name: str, frames: int = 40, rng=None):
    rng = rng or np.random.default_rng(0)
    base = np.array(GESTURES[name])
    return _session_hands(name, lambda i: base, frames, rng)


def no_gesture_hands(category: str, frames: int = 40, rng=None):
    """Things that are not any of the five gestures: relaxed, moving about, mid-change, and other shapes."""
    rng = rng or np.random.default_rng(0)
    if category == "neutral":
        return _session_hands(category, lambda i: np.full(5, 0.4), frames, rng)
    if category == "movement":
        return _session_hands(category, lambda i: rng.uniform(0.25, 0.75, 5), frames, rng)
    if category == "transition":
        a, b = np.array(GESTURES["Clench"]), np.array(GESTURES["Spread"])
        return _session_hands(category, lambda i: a + (b - a) * (0.3 + 0.4 * i / max(frames - 1, 1)), frames, rng)
    if category == "other_pose":
        return _session_hands(category, lambda i: np.array([0.5, 1.0, 0.0, 1.0, 0.5]), frames, rng)
    raise ValueError(category)


def build_dataset(
    store: DatasetStore,
    names=tuple(GESTURES),
    sessions: int = 4,
    frames: int = 40,
    seed: int = 0,
    no_gesture_rounds: int = 2,
) -> dict[str, str]:
    """Enrol and record a complete dataset. Returns gesture name -> id."""
    rng = np.random.default_rng(seed)
    ids = {}
    for name in names:
        ids[name] = store.create_gesture(name)
        for _ in range(sessions):
            store.add_session(ids[name], gesture_hands(name, frames, rng))
    for _ in range(no_gesture_rounds):
        for category in NO_GESTURE_CATEGORIES:
            store.add_session(NO_GESTURE_LABEL, no_gesture_hands(category, frames, rng), category=category)
    assert store.validate().ready_for_training
    return ids
