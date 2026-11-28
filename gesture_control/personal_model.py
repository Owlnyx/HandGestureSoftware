"""Personalised gesture classifier: features, training, evaluation, saving and live prediction (Phase 2).

It learns from the dataset recorded by dataset.py / enrolment.py and nothing else. It does not touch the camera,
MediaPipe, the existing recognizer or the actions the app performs: it only turns one detected hand into a
label and a confidence. What to do with that label (actions, cooldowns, safety) is not decided here.

Features (``FEATURE_VERSION`` 1). The same function builds them for training and for live frames, from the
stored ``world`` landmarks (detection.HandData.world, the arrays the recognizer already measures on):

* every landmark minus the wrist, divided by the palm size (wrist to middle knuckle), so the result does not
  depend on how big the hand is or where it is; the wrist row is always zero and is dropped: 20 x 3 = 60 values.
* Rotation is deliberately kept: a hand pointing up and one pointing sideways are different gestures.
* ``raw_image`` and ``aspect`` are not used. The palm is often almost edge-on in the image, which would make
  a divide-by-palm-size unstable, and ``world`` already carries the hand's orientation.

Classes: every enrolled gesture id plus ``NO_GESTURE_LABEL``. The model is only trained from a dataset that
dataset.py reports as ready, so there is always a no-gesture class to learn.

Evaluation never splits adjacent frames: a recording session is one unbroken take, and its frames are near
copies of each other, so splitting them at random would test the model on frames it has all but seen. Whole
sessions are held out instead, in every class. The model that is saved is then refit on all sessions.

Saved model, under ``user_data/models/<profile_id>/`` (git-ignored like the rest of user_data)::

    model-<hash>.joblib   the scikit-learn estimator, named by the start of its own SHA-256
    model.json            metadata: profile, classes, names, feature version, library versions, the evaluation,
                          the confidence threshold, a fingerprint of the dataset, and the model file and checksum

model.json is written last and is what makes a new model current, so a save that fails part-way leaves the
previous model exactly as it was.

A model is refused, never guessed at, if its metadata or checksum is wrong, it belongs to another profile, or
it was made by a different scikit-learn or feature version. The checksum catches damage; it is not protection
against someone who can already write to your user_data folder, since joblib files are pickles.

``python -m gesture_control.personal_model train`` trains and saves, and ``info`` describes the saved model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ROOT
from gesture_control.dataset import (
    _PROFILE_ID,
    DATASETS_ROOT,
    DEFAULT_PROFILE_ID,
    NO_GESTURE_LABEL,
    DatasetError,
    DatasetStore,
    InvalidSample,
    TrainingData,
    frame_from_hand,
)
from gesture_control.recognizer import MIDDLE_MCP, WRIST

log = logging.getLogger(__name__)

MODELS_ROOT = ROOT / "user_data" / "models"
MODEL_FORMAT = "owlnyx-gesture-model"
MODEL_VERSION = 1
METADATA_NAME = "model.json"
_MODEL_FILE = re.compile(r"^model-[0-9a-f]{12}\.joblib$")

FEATURE_VERSION = 1
NUM_FEATURES = 20 * 3

RANDOM_FOREST = "random_forest"
LOGISTIC_REGRESSION = "logistic_regression"
MODEL_TYPES = (RANDOM_FOREST, LOGISTIC_REGRESSION)

DEFAULT_TEST_FRACTION = 0.25
DEFAULT_SEED = 0
# Below this the model's best guess is not trusted. Forest probabilities are only roughly calibrated, so this is
# a starting point to check against the evaluation's "accepted" numbers, not a guarantee.
DEFAULT_MIN_CONFIDENCE = 0.7


class ModelError(ValueError):
    """Base for everything wrong with training or a saved model, worded for the person using the app."""


class TrainingError(ModelError):
    pass


class ModelNotFound(ModelError):
    pass


class ModelCorrupt(ModelError):
    pass


class ModelIncompatible(ModelError):
    pass


# Features


def landmark_features(world: np.ndarray) -> np.ndarray:
    """Feature vector(s) from world landmarks: 21 x 3 gives (60,), N x 21 x 3 gives (N, 60).

    The caller has already checked the landmarks (dataset.frame_from_hand does, and so does training); a hand
    with no size can't be normalised, so that raises InvalidSample here too.
    """
    points = np.asarray(world, dtype=np.float64)
    single = points.ndim == 2
    batch = points[None] if single else points
    if batch.ndim != 3 or batch.shape[1:] != (21, 3):
        raise InvalidSample(f"Landmarks must be 21 x 3 (or N x 21 x 3), but the shape is {points.shape}.")
    relative = batch - batch[:, WRIST : WRIST + 1]
    palm = np.linalg.norm(relative[:, MIDDLE_MCP], axis=1)
    if not (np.isfinite(palm).all() and (palm >= 1e-6).all()):
        raise InvalidSample("A hand has no size (or has missing values), so it can't be normalised.")
    features = (relative / palm[:, None, None])[:, 1:, :].reshape(len(batch), NUM_FEATURES)
    return features[0] if single else features


# Splitting by session


def split_sessions(
    labels: list[str],
    session_ids: list[str],
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    strata: Mapping[str, str] | None = None,
) -> tuple[set[str], set[str]]:
    """(train sessions, test sessions). Every class keeps at least one session on each side, and no session is cut.

    strata optionally names a kind for each session (the no-gesture categories). A session is only held out if
    another of its kind stays in training, so testing never removes a whole kind of "not a gesture" from what the
    model learns from. That is only impossible when a class has a single session of a kind, and then one is held
    out anyway, because every class must be tested.
    """
    if not 0.0 < test_fraction < 1.0:
        raise TrainingError("The test fraction must be between 0 and 1.")
    strata = strata or {}
    owner: dict[str, str] = {}
    for label, session in zip(labels, session_ids, strict=True):
        if owner.setdefault(session, label) != label:
            raise TrainingError(f"Session {session!r} has frames from more than one class.")
    by_label: dict[str, list[str]] = {}
    for session, label in sorted(owner.items()):
        by_label.setdefault(label, []).append(session)
    rng = np.random.default_rng(seed)
    train: set[str] = set()
    test: set[str] = set()
    for label in sorted(by_label):
        sessions = by_label[label]
        if len(sessions) < 2:
            raise TrainingError(
                f"{label!r} has only {len(sessions)} recording session, and at least 2 are needed to keep one "
                "back for testing. Record more sessions."
            )
        order = [sessions[i] for i in rng.permutation(len(sessions))]
        n_test = min(max(1, round(len(sessions) * test_fraction)), len(sessions) - 1)
        in_training = Counter(strata.get(s) for s in sessions)
        held = []
        for session in order:
            if len(held) == n_test:
                break
            if in_training[strata.get(session)] > 1:
                held.append(session)
                in_training[strata.get(session)] -= 1
        held = held or order[:1]
        test.update(held)
        train.update(s for s in sessions if s not in held)
    return train, test


# Models


def make_estimator(model_type: str, seed: int = DEFAULT_SEED):
    """Small and CPU-only: one thread, a hundred shallow-ish trees or a linear model."""
    if model_type == RANDOM_FOREST:
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed
        )
    if model_type == LOGISTIC_REGRESSION:
        return make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        )
    raise TrainingError(f"Unknown model type {model_type!r}. Choose one of: {', '.join(MODEL_TYPES)}.")


@dataclass
class Evaluation:
    """Held-out results. Frames are counted, but sessions were what was held out."""

    model_type: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    labels: list[str]
    per_class: dict[str, dict[str, float]]  # label -> precision, recall, f1, support
    confusion_matrix: list[list[int]]  # rows are the true class, columns the predicted, in `labels` order
    train_sessions: int
    test_sessions: int
    train_frames: int
    test_frames: int
    test_session_ids: list[str] = field(default_factory=list)
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    rejected_fraction: float = 0.0  # Share of test frames below min_confidence, which the predictor would refuse.
    accepted_accuracy: float = 0.0  # Accuracy over only the frames it would have accepted.

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate(estimator, features: np.ndarray, truth: list[str], min_confidence: float) -> dict:
    classes = [str(c) for c in estimator.classes_]
    proba = estimator.predict_proba(features)
    predicted = np.array(classes)[proba.argmax(axis=1)]
    y = np.array(truth)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=classes, zero_division=0)
    accepted = proba.max(axis=1) >= min_confidence
    return {
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "macro_precision": round(float(precision.mean()), 4),
        "macro_recall": round(float(recall.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "labels": classes,
        "per_class": {
            c: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(s),
            }
            for c, p, r, f, s in zip(classes, precision, recall, f1, support, strict=True)
        },
        "confusion_matrix": confusion_matrix(y, predicted, labels=classes).tolist(),
        "rejected_fraction": round(float(1.0 - accepted.mean()), 4),
        "accepted_accuracy": round(float((predicted[accepted] == y[accepted]).mean()), 4) if accepted.any() else 0.0,
    }


@dataclass
class PersonalModel:
    estimator: object
    labels: list[str]
    names: dict[str, str]
    profile_id: str
    metadata: dict

    @property
    def min_confidence(self) -> float:
        return float(self.metadata.get("min_confidence", DEFAULT_MIN_CONFIDENCE))

    def matches(self, data: TrainingData) -> bool:
        """True if the dataset still has exactly the sessions and gestures this model was trained on."""
        return self.metadata.get("dataset", {}).get("fingerprint") == dataset_fingerprint(data)


@dataclass
class TrainingResult:
    model: PersonalModel
    evaluation: Evaluation
    comparison: dict[str, Evaluation]  # Every model type that was evaluated, including the one deployed.


def dataset_fingerprint(data: TrainingData) -> str:
    frames = Counter(data.session_ids)
    owner = dict(zip(data.session_ids, data.labels, strict=True))
    parts = [[s, owner[s], frames[s]] for s in sorted(frames)] + [sorted(data.names.items())]
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def _checked_data(data: TrainingData) -> np.ndarray:
    """The feature matrix, after refusing anything that couldn't train a trustworthy model."""
    n = len(data.labels)
    if n == 0:
        raise TrainingError("There are no samples to train on.")
    if not (len(data.session_ids) == n == len(data.world)):
        raise TrainingError("The labels, sessions and landmarks don't line up.")
    if np.shape(data.world) != (n, 21, 3):
        raise TrainingError(f"Landmarks must be N x 21 x 3, but the shape is {np.shape(data.world)}.")
    if not np.isfinite(np.asarray(data.world, dtype=np.float64)).all():
        raise TrainingError("The landmarks contain missing (NaN) or infinite values.")
    if NO_GESTURE_LABEL not in set(data.labels):
        raise TrainingError(
            "There are no no-gesture samples. Record them first, or the model can't say 'not a gesture'."
        )
    if len(set(data.labels)) < 2:
        raise TrainingError("Training needs at least one gesture as well as the no-gesture class.")
    unnamed = set(data.labels) - set(data.names)
    if unnamed:
        raise TrainingError(f"These classes have no name: {sorted(unnamed)}.")
    try:
        return landmark_features(data.world)
    except InvalidSample as exc:
        raise TrainingError(str(exc)) from exc


def train_from_data(
    data: TrainingData,
    profile_id: str,
    *,
    model_type: str = RANDOM_FOREST,
    compare: bool = True,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    strata: Mapping[str, str] | None = None,
) -> TrainingResult:
    """Evaluate on held-out sessions, then refit the chosen model type on everything.

    compare also evaluates the other model type, for the report only: the model that is deployed is always the
    one asked for, never picked by its test score, so the reported numbers aren't flattered by the choice.
    """
    if model_type not in MODEL_TYPES:
        make_estimator(model_type)  # Raises with the list of choices.
    if not _PROFILE_ID.match(str(profile_id)):
        raise TrainingError("A profile id can use letters, numbers, - and _ only, and must start with one.")
    _check_confidence(min_confidence)
    features = _checked_data(data)
    labels = np.array(data.labels)
    sessions = np.array(data.session_ids)
    train_ids, test_ids = split_sessions(data.labels, data.session_ids, test_fraction, seed, strata)
    train_mask = np.isin(sessions, list(train_ids))
    test_mask = ~train_mask
    assert not (set(sessions[train_mask]) & set(sessions[test_mask]))  # The point of the split.

    evaluations: dict[str, Evaluation] = {}
    for kind in MODEL_TYPES if compare else (model_type,):
        fitted = make_estimator(kind, seed).fit(features[train_mask], labels[train_mask])
        scores = evaluate(fitted, features[test_mask], labels[test_mask].tolist(), min_confidence)
        evaluations[kind] = Evaluation(
            model_type=kind,
            train_sessions=len(train_ids),
            test_sessions=len(test_ids),
            train_frames=int(train_mask.sum()),
            test_frames=int(test_mask.sum()),
            test_session_ids=sorted(test_ids),
            min_confidence=min_confidence,
            **scores,
        )
    evaluation = evaluations[model_type]
    estimator = make_estimator(model_type, seed).fit(features, labels)
    classes = [str(c) for c in estimator.classes_]
    metadata = {
        "format": MODEL_FORMAT,
        "version": MODEL_VERSION,
        "profile_id": profile_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_type": model_type,
        "feature_version": FEATURE_VERSION,
        "num_features": NUM_FEATURES,
        "labels": classes,
        "names": {c: data.names[c] for c in classes},
        "min_confidence": min_confidence,
        "seed": seed,
        "dataset": {
            "fingerprint": dataset_fingerprint(data),
            "sessions": len(set(data.session_ids)),
            "frames": len(data.labels),
        },
        "evaluation": evaluation.to_dict(),
        "evaluation_note": (
            "Held-out sessions of this profile's own recordings; the saved model was then refit on all sessions."
        ),
        "libraries": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
    }
    model = PersonalModel(estimator, classes, dict(metadata["names"]), profile_id, metadata)
    return TrainingResult(model, evaluation, evaluations)


def train_profile(store: DatasetStore, **options) -> TrainingResult:
    """Train from a profile's dataset. Raises DatasetNotReady (from dataset.py) unless it is valid and complete."""
    options.setdefault("strata", _session_categories(store))
    return train_from_data(store.load_training_data(), store.profile_id, **options)


def _session_categories(store: DatasetStore) -> dict[str, str]:
    """Session id -> no-gesture category, from the dataset's own index. Empty if it can't be read."""
    try:
        sessions = json.loads(store.manifest_path.read_text(encoding="utf-8"))["sessions"]
        return {x["session_id"]: x["category"] for x in sessions if isinstance(x, dict) and x.get("category")}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


# Saving and loading


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class ModelStore:
    """One profile's saved model. It only ever reads and writes inside that profile's own folder."""

    def __init__(self, root: Path = MODELS_ROOT, profile_id: str = DEFAULT_PROFILE_ID) -> None:
        if not isinstance(profile_id, str) or not _PROFILE_ID.match(profile_id):
            raise ModelError("A profile id can use letters, numbers, - and _ only, and must start with one.")
        self.profile_id = profile_id
        self.directory = Path(root) / profile_id
        self.metadata_path = self.directory / METADATA_NAME

    def exists(self) -> bool:
        return self.metadata_path.exists()

    def save(self, model: PersonalModel) -> None:
        if model.profile_id != self.profile_id:
            raise ModelError(f"This model belongs to profile {model.profile_id!r}, not {self.profile_id!r}.")
        buffer = io.BytesIO()
        joblib.dump(model.estimator, buffer, compress=3)
        blob = buffer.getvalue()
        digest = hashlib.sha256(blob).hexdigest()
        name = f"model-{digest[:12]}.joblib"
        metadata = dict(model.metadata, model_sha256=digest, model_file=name)
        # The model goes under its own name and the metadata that points at it is written last, so until that
        # final step the previous model and its metadata are untouched.
        _atomic_write(self.directory / name, blob)
        _atomic_write(self.metadata_path, json.dumps(metadata, indent=2).encode("utf-8"))
        for old in self.directory.glob("model-*.joblib"):
            if old.name != name and _MODEL_FILE.match(old.name):
                old.unlink(missing_ok=True)

    def read_metadata(self) -> dict:
        """The saved metadata, checked for shape and ownership but without loading the model itself."""
        if not self.metadata_path.exists():
            raise ModelNotFound(f"There is no trained model for profile {self.profile_id!r}. Train one first.")
        try:
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelCorrupt(f"The model's details can't be read ({exc}).") from exc
        if not isinstance(meta, dict) or meta.get("format") != MODEL_FORMAT:
            raise ModelCorrupt("This isn't an OwlNyx gesture model file.")
        if meta.get("version") != MODEL_VERSION:
            raise ModelIncompatible(f"Unsupported model version {meta.get('version')!r}. Train the model again.")
        if meta.get("profile_id") != self.profile_id:
            raise ModelCorrupt(f"This model belongs to profile {meta.get('profile_id')!r}, not {self.profile_id!r}.")
        if meta.get("feature_version") != FEATURE_VERSION or meta.get("num_features") != NUM_FEATURES:
            raise ModelIncompatible("This model used different features than this version of the app. Train it again.")
        libraries = meta.get("libraries")
        if not isinstance(libraries, dict) or libraries.get("scikit-learn") != sklearn.__version__:
            raise ModelIncompatible(
                f"This model was made with scikit-learn {libraries.get('scikit-learn') if isinstance(libraries, dict) else '?'}, "
                f"but {sklearn.__version__} is installed. Train it again."
            )
        labels, names = meta.get("labels"), meta.get("names")
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(x, str) for x in labels)
            or len(set(labels)) != len(labels)
            or not isinstance(names, dict)
            or set(names) != set(labels)
            or NO_GESTURE_LABEL not in labels
        ):
            raise ModelCorrupt("The model's list of gestures is missing or invalid.")
        if not isinstance(meta.get("model_sha256"), str) or not _MODEL_FILE.match(str(meta.get("model_file"))):
            raise ModelCorrupt("The model's file name or checksum is missing or invalid.")
        return meta

    def load(self) -> PersonalModel:
        meta = self.read_metadata()
        try:
            blob = (self.directory / meta["model_file"]).read_bytes()
        except OSError as exc:
            raise ModelCorrupt(f"The model file is missing or unreadable ({exc.strerror or exc}).") from exc
        if hashlib.sha256(blob).hexdigest() != meta["model_sha256"]:
            raise ModelCorrupt("The model file has changed since it was saved (checksum mismatch). Train it again.")
        try:
            estimator = joblib.load(io.BytesIO(blob))
            classes = [str(c) for c in estimator.classes_]
            features_in = int(estimator.n_features_in_)
            estimator.predict_proba  # noqa: B018 - it must be able to give probabilities.
        except Exception as exc:
            raise ModelCorrupt(f"The model file can't be loaded ({exc!r}).") from exc
        if classes != meta["labels"] or features_in != NUM_FEATURES:
            raise ModelCorrupt("The model doesn't match its own details (classes or feature count).")
        return PersonalModel(estimator, classes, dict(meta["names"]), self.profile_id, meta)


# Prediction

GESTURE, NO_GESTURE, LOW_CONFIDENCE, NO_HAND, INVALID_INPUT, ERROR = (
    "gesture",
    "no_gesture",
    "low_confidence",
    "no_hand",
    "invalid_input",
    "error",
)


@dataclass(frozen=True)
class Prediction:
    """What the model made of one frame.

    status is "gesture" only for a confident enrolled gesture. Everything else means: do nothing with this frame.
    label is the model's best guess when there is one (even if it wasn't trusted), and None when there was no
    usable hand to guess from.
    """

    status: str
    label: str | None = None
    name: str | None = None
    confidence: float = 0.0
    reason: str = ""

    @property
    def gesture_id(self) -> str | None:
        """The enrolled gesture to treat as shown, or None. This is the only field a caller needs to act on."""
        return self.label if self.status == GESTURE else None


def _check_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) <= 1.0:
        raise ModelError("The confidence threshold must be a number above 0 and up to 1.")
    return float(value)


class GesturePredictor:
    """Turns one detected hand into a Prediction. predict_hand never raises for bad input: it refuses it."""

    def __init__(self, model: PersonalModel, min_confidence: float | None = None) -> None:
        self.model = model
        self.min_confidence = _check_confidence(model.min_confidence if min_confidence is None else min_confidence)
        self._classes = list(model.labels)

    @classmethod
    def from_store(cls, store: ModelStore, min_confidence: float | None = None) -> GesturePredictor:
        """Raises ModelNotFound, ModelCorrupt or ModelIncompatible. A missing model is never papered over."""
        return cls(store.load(), min_confidence)

    def predict_hand(self, hand) -> Prediction:
        """hand is a detection.HandData (or anything with its fields), or None when no hand was found."""
        if hand is None:
            return Prediction(NO_HAND, reason="No hand was detected.")
        try:
            frame = frame_from_hand(hand)
            features = landmark_features(frame.world)
        except InvalidSample as exc:
            return Prediction(INVALID_INPUT, reason=str(exc))
        return self._predict(features)

    def predict_landmarks(self, world: np.ndarray) -> Prediction:
        """Like predict_hand, from world landmarks alone."""
        try:
            from gesture_control.dataset import validate_landmarks

            features = landmark_features(validate_landmarks(world))
        except InvalidSample as exc:
            return Prediction(INVALID_INPUT, reason=str(exc))
        return self._predict(features)

    def _predict(self, features: np.ndarray) -> Prediction:
        try:
            proba = np.asarray(self.model.estimator.predict_proba(features[None])[0], dtype=np.float64)
            if proba.shape != (len(self._classes),):
                raise ValueError(f"the model gave {proba.shape} probabilities for {len(self._classes)} classes")
            best = int(np.argmax(proba))
            confidence = float(proba[best])
            label = self._classes[best]
            if not np.isfinite(confidence):
                raise ValueError("the model gave a confidence that isn't a number")
        except Exception as exc:  # A broken model must refuse the frame, not take the app down.
            log.warning("Prediction failed: %r", exc)
            return Prediction(ERROR, reason=f"The model couldn't make a prediction ({exc!r}).")
        name = self.model.names.get(label)
        if confidence < self.min_confidence:
            return Prediction(
                LOW_CONFIDENCE,
                label,
                name,
                confidence,
                f"Confidence {confidence:.2f} is below {self.min_confidence:.2f}.",
            )
        if label == NO_GESTURE_LABEL:
            return Prediction(NO_GESTURE, label, name, confidence)
        return Prediction(GESTURE, label, name, confidence)


# Command line


def format_evaluation(evaluation: Evaluation, names: dict[str, str]) -> str:
    def name(label: str) -> str:
        return names.get(label, label)

    lines = [
        f"{evaluation.model_type}: accuracy {evaluation.accuracy:.3f}, macro precision {evaluation.macro_precision:.3f}, "
        f"recall {evaluation.macro_recall:.3f}, F1 {evaluation.macro_f1:.3f}",
        f"  held out {evaluation.test_sessions} sessions ({evaluation.test_frames} frames); "
        f"trained on {evaluation.train_sessions} sessions ({evaluation.train_frames} frames)",
        f"  at confidence {evaluation.min_confidence:.2f}: {evaluation.rejected_fraction:.1%} of frames refused, "
        f"accuracy of the rest {evaluation.accepted_accuracy:.3f}",
    ]
    for label in evaluation.labels:
        c = evaluation.per_class[label]
        lines.append(
            f"  {name(label):<24} precision {c['precision']:.3f}  recall {c['recall']:.3f}  F1 {c['f1']:.3f}  frames {c['support']}"
        )
    lines.append("  confusion matrix (rows: true, columns: predicted):")
    lines.append("    " + " ".join(f"{name(c)[:10]:>10}" for c in evaluation.labels))
    for label, row in zip(evaluation.labels, evaluation.confusion_matrix, strict=True):
        lines.append("    " + " ".join(f"{v:>10}" for v in row) + f"   {name(label)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gesture_control.personal_model", description="Train and inspect your personal gesture model."
    )
    parser.add_argument("--profile-id", default=DEFAULT_PROFILE_ID, help="whose model to use (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train from your recorded dataset and save the model")
    train.add_argument("--model", choices=MODEL_TYPES, default=RANDOM_FOREST, help="the model to save")
    train.add_argument("--no-compare", action="store_true", help="skip evaluating the other model type")
    train.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sub.add_parser("info", help="describe the saved model")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    datasets_root: Path = DATASETS_ROOT,
    models_root: Path = MODELS_ROOT,
    say: Callable[[str], None] = print,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        models = ModelStore(models_root, args.profile_id)
        store = DatasetStore(datasets_root, args.profile_id)
        if args.command == "train":
            result = train_profile(
                store,
                model_type=args.model,
                compare=not args.no_compare,
                seed=args.seed,
                min_confidence=args.min_confidence,
            )
            names = result.model.names
            for kind, evaluation in result.comparison.items():
                say(("* " if kind == args.model else "  ") + format_evaluation(evaluation, names).lstrip())
            models.save(result.model)
            say(f"Saved the {args.model} model to {models.directory}.")
            say("These scores come from sessions held out of your own recordings; they are not a test on other people.")
            return 0
        meta = models.read_metadata()
        say(f"Profile {meta['profile_id']!r}: {meta['model_type']}, trained {meta['created_utc']}")
        say("Gestures: " + ", ".join(meta["names"][label] for label in meta["labels"]))
        say(
            f"Confidence threshold {meta['min_confidence']}; dataset {meta['dataset']['sessions']} sessions, {meta['dataset']['frames']} frames"
        )
        ev = meta["evaluation"]
        say(f"Held-out accuracy {ev['accuracy']}, macro F1 {ev['macro_f1']}")
        report = store.validate()
        if report.ready_for_training:
            say(
                "The dataset is unchanged since training."
                if PersonalModel(None, meta["labels"], meta["names"], args.profile_id, meta).matches(
                    store.load_training_data()
                )
                else "The dataset has changed since training. Train again."
            )
        models.load()  # Checks the checksum and that the model really loads.
        say("The model file is intact.")
        return 0
    except (DatasetError, ModelError) as exc:
        say(f"Error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
