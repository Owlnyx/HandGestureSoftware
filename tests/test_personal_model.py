"""Personal gesture model: features, session split, training, evaluation, saving and prediction.

Every dataset here is SYNTHETIC (tests/synthetic_hands.py): skeleton hands with per-session size and roll. Passing
means the code does what it says. It says nothing about accuracy on a real person's recordings.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time

import numpy as np
import pytest
import sklearn

from config import ROOT
from gesture_control import personal_model as pm
from gesture_control.dataset import NO_GESTURE_LABEL, DatasetNotReady, DatasetStore, InvalidSample
from gesture_control.personal_model import (
    ERROR,
    GESTURE,
    INVALID_INPUT,
    LOW_CONFIDENCE,
    NO_GESTURE,
    NO_HAND,
    GesturePredictor,
    ModelCorrupt,
    ModelError,
    ModelIncompatible,
    ModelNotFound,
    ModelStore,
    PersonalModel,
    TrainingError,
    landmark_features,
    split_sessions,
    train_from_data,
    train_profile,
)
from tests.dataset_fixtures import bad_hand
from tests.synthetic_hands import GESTURES, build_dataset, gesture_hands, hand_world, make_hand, no_gesture_hands


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    store = DatasetStore(root / "datasets")
    ids = build_dataset(store)
    return store, ids, train_profile(store)


@pytest.fixture
def saved(trained, tmp_path):
    _, _, result = trained
    models = ModelStore(tmp_path / "models")
    models.save(result.model)
    return models


# Features


def test_features_are_60_numbers_and_the_same_for_one_frame_or_a_batch():
    worlds = np.array([hand_world(GESTURES[g]) for g in GESTURES])
    batch = landmark_features(worlds)
    assert batch.shape == (len(GESTURES), pm.NUM_FEATURES) == (5, 60)
    assert np.allclose(batch[2], landmark_features(worlds[2]))
    assert np.isfinite(batch).all()


def test_features_ignore_where_the_hand_is_and_how_big_it_is():
    world = hand_world(GESTURES["Peace"])
    base = landmark_features(world)
    assert np.allclose(base, landmark_features(world + np.array([0.3, -0.2, 0.5])))
    assert np.allclose(base, landmark_features(world * 1.7))
    assert np.allclose(base, landmark_features(world * 0.6 + 0.05))


def test_features_keep_the_shape_and_the_direction_of_the_hand():
    a = landmark_features(hand_world(GESTURES["Peace"]))
    assert not np.allclose(a, landmark_features(hand_world(GESTURES["Point"])))
    assert not np.allclose(a, landmark_features(hand_world(GESTURES["Peace"], roll=1.0)))  # Rotation is meaningful.


def test_features_are_measured_in_palm_lengths():
    world = hand_world(GESTURES["Spread"])
    # The middle knuckle (landmark 9) sits one palm length from the wrist, whatever the size.
    assert np.isclose(np.linalg.norm(landmark_features(world * 3)[(9 - 1) * 3 : (9 - 1) * 3 + 3]), 1.0)


@pytest.mark.parametrize("shape", [(20, 3), (21, 2), (21,), (2, 3, 21, 3)])
def test_features_refuse_the_wrong_shape(shape):
    with pytest.raises(InvalidSample):
        landmark_features(np.zeros(shape))


def test_features_refuse_a_hand_with_no_size_or_missing_values():
    flat = np.zeros((21, 3))
    with pytest.raises(InvalidSample, match="no size"):
        landmark_features(flat)
    broken = hand_world(GESTURES["Peace"])
    broken[9, 0] = np.nan
    with pytest.raises(InvalidSample):
        landmark_features(broken)


# Splitting by session, never by frame


def toy_sessions(per_class=4, frames=10, classes=("a", "b", NO_GESTURE_LABEL)):
    labels, sessions = [], []
    for c in classes:
        for n in range(per_class):
            labels += [c] * frames
            sessions += [f"{c}-{n}"] * frames
    return labels, sessions


def test_a_split_never_cuts_a_session_and_keeps_every_class_on_both_sides():
    labels, sessions = toy_sessions()
    train, test = split_sessions(labels, sessions)
    assert train and test and not train & test and train | test == set(sessions)
    for c in ("a", "b", NO_GESTURE_LABEL):
        assert any(s.startswith(c) for s in train) and any(s.startswith(c) for s in test)


@pytest.mark.parametrize("per_class", [2, 3, 4, 5, 8])
def test_every_class_keeps_a_session_back_whatever_its_size(per_class):
    labels, sessions = toy_sessions(per_class)
    train, test = split_sessions(labels, sessions, 0.25)
    for c in ("a", "b", NO_GESTURE_LABEL):
        mine = {s for s in sessions if s.startswith(c)}
        assert len(mine & test) >= 1 and len(mine & train) >= 1


def test_the_split_is_repeatable_and_the_seed_changes_it():
    labels, sessions = toy_sessions(8)
    assert split_sessions(labels, sessions, 0.25, 1) == split_sessions(labels, sessions, 0.25, 1)
    assert any(
        split_sessions(labels, sessions, 0.25, s) != split_sessions(labels, sessions, 0.25, 1) for s in range(2, 8)
    )


def test_a_split_that_would_leave_nothing_to_test_or_train_on_is_refused():
    labels, sessions = toy_sessions(1)
    with pytest.raises(TrainingError, match="at least 2"):
        split_sessions(labels, sessions)
    labels, sessions = toy_sessions()
    for bad in (0.0, 1.0, -0.1, 2):
        with pytest.raises(TrainingError):
            split_sessions(labels, sessions, bad)


def test_a_session_claiming_two_classes_is_refused():
    with pytest.raises(TrainingError, match="more than one class"):
        split_sessions(["a", "b"], ["s", "s"])


def no_gesture_sessions(per_category=2, frames=10):
    """No-gesture sessions of four kinds, plus gesture sessions, as (labels, session ids, kind of each session)."""
    labels, sessions = toy_sessions(4, frames, classes=("a",))
    kinds = {}
    for kind in ("neutral", "movement", "transition", "other_pose"):
        for n in range(per_category):
            labels += [NO_GESTURE_LABEL] * frames
            sessions += [f"{kind}-{n}"] * frames
            kinds[f"{kind}-{n}"] = kind
    return labels, sessions, kinds


@pytest.mark.parametrize("seed", range(40))
def test_testing_never_removes_a_whole_kind_of_no_gesture_from_training(seed):
    # Before this rule, about 1 split in 80 held out both "other_pose" sessions, so the model never saw one.
    labels, sessions, kinds = no_gesture_sessions()
    train, test = split_sessions(labels, sessions, 0.25, seed, strata=kinds)
    assert {kinds[s] for s in train if s in kinds} == set(kinds.values())
    assert any(s in kinds for s in test)


def test_a_kind_with_a_single_session_still_leaves_every_class_tested():
    labels, sessions, kinds = no_gesture_sessions(per_category=1)
    train, test = split_sessions(labels, sessions, 0.25, 0, strata=kinds)
    assert any(s in kinds for s in test) and any(s in kinds for s in train) and not train & test


def test_the_split_without_kinds_is_unchanged():
    labels, sessions = toy_sessions(8)
    _, kinds = split_sessions(labels, sessions, 0.25, 1), {}
    assert split_sessions(labels, sessions, 0.25, 1, strata={}) == split_sessions(
        labels, sessions, 0.25, 1, strata=None
    )
    assert kinds == {}


def test_training_from_a_profile_keeps_every_no_gesture_kind_in_training(tmp_path):
    store = DatasetStore(tmp_path)
    build_dataset(store, names=("Peace", "Call"), sessions=3)
    kinds = pm._session_categories(store)
    assert len(kinds) == 8 and set(kinds.values()) == {"neutral", "movement", "transition", "other_pose"}
    for seed in range(12):
        held = train_profile(store, compare=False, seed=seed).evaluation.test_session_ids
        assert {k for s, k in kinds.items() if s not in held} == set(kinds.values()), seed


def test_an_unreadable_dataset_index_gives_no_kinds_instead_of_an_error(tmp_path):
    store = DatasetStore(tmp_path)
    assert pm._session_categories(store) == {}
    build_dataset(store, names=("Peace",), sessions=3, no_gesture_rounds=1)
    store.manifest_path.write_text("{broken", encoding="utf-8")
    assert pm._session_categories(store) == {}


def test_training_holds_out_whole_sessions_and_no_frame_is_in_both(trained):
    store, _, result = trained
    data = store.load_training_data()
    held_out = set(result.evaluation.test_session_ids)
    sessions = np.array(data.session_ids)
    test_frames = int(np.isin(sessions, list(held_out)).sum())
    assert result.evaluation.test_frames == test_frames
    assert result.evaluation.train_frames == len(sessions) - test_frames
    assert len(held_out) == result.evaluation.test_sessions
    assert result.evaluation.test_sessions + result.evaluation.train_sessions == len(set(sessions))
    labels_in_test = {lab for lab, s in zip(data.labels, data.session_ids, strict=True) if s in held_out}
    assert labels_in_test == set(data.labels)  # Every class, including no-gesture, is tested on unseen sessions.


# Training and evaluation


def test_training_learns_every_gesture_and_the_explicit_no_gesture_class(trained):
    store, ids, result = trained
    model = result.model
    assert set(model.labels) == set(ids.values()) | {NO_GESTURE_LABEL}
    assert model.names[NO_GESTURE_LABEL] == "No gesture" and model.names[ids["Peace"]] == "Peace"
    assert model.profile_id == "default" and model.metadata["model_type"] == pm.RANDOM_FOREST


def test_evaluation_reports_the_standard_scores_and_a_consistent_confusion_matrix(trained):
    _, _, result = trained
    ev = result.evaluation
    matrix = np.array(ev.confusion_matrix)
    n = len(ev.labels)
    assert matrix.shape == (n, n) and matrix.sum() == ev.test_frames
    assert np.isclose(ev.accuracy, matrix.trace() / matrix.sum(), atol=1e-4)
    for i, label in enumerate(ev.labels):
        c = ev.per_class[label]
        assert c["support"] == matrix[i].sum()
        precision = matrix[i, i] / matrix[:, i].sum() if matrix[:, i].sum() else 0.0
        recall = matrix[i, i] / matrix[i].sum()
        assert np.isclose(c["precision"], precision, atol=1e-4) and np.isclose(c["recall"], recall, atol=1e-4)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        assert np.isclose(c["f1"], f1, atol=1e-4)
    assert np.isclose(ev.macro_f1, np.mean([ev.per_class[lab]["f1"] for lab in ev.labels]), atol=1e-3)
    assert 0.0 <= ev.rejected_fraction <= 1.0 and 0.0 <= ev.accepted_accuracy <= 1.0


def test_on_clean_synthetic_hands_held_out_sessions_are_recognised(trained):
    # This only shows the pipeline works. Real hands are noisier and less consistent than these.
    _, _, result = trained
    assert result.evaluation.macro_f1 > 0.95 and result.evaluation.per_class[NO_GESTURE_LABEL]["recall"] > 0.95


def test_a_second_model_type_is_evaluated_for_comparison_but_the_requested_one_is_deployed(trained):
    store, _, result = trained
    assert set(result.comparison) == set(pm.MODEL_TYPES)
    assert result.model.metadata["model_type"] == pm.RANDOM_FOREST
    other = train_profile(store, model_type=pm.LOGISTIC_REGRESSION, compare=False)
    assert (
        set(other.comparison) == {pm.LOGISTIC_REGRESSION}
        and other.model.metadata["model_type"] == pm.LOGISTIC_REGRESSION
    )
    assert (
        result.comparison[pm.RANDOM_FOREST].test_session_ids
        == result.comparison[pm.LOGISTIC_REGRESSION].test_session_ids
    )


def test_training_is_repeatable_for_a_seed(trained):
    store, _, result = trained
    again = train_profile(store)
    assert again.evaluation.to_dict() == result.evaluation.to_dict()
    other = train_profile(store, seed=3, compare=False)
    assert other.evaluation.test_session_ids != result.evaluation.test_session_ids or other.model.metadata["seed"] == 3


def test_the_saved_model_is_refit_on_every_session(trained):
    store, _, result = trained
    assert result.model.metadata["dataset"]["sessions"] == len({s for s in store.load_training_data().session_ids})
    assert result.model.metadata["dataset"]["frames"] == len(store.load_training_data().labels)
    assert "held-out" in result.model.metadata["evaluation_note"].lower()


def test_a_dataset_that_isnt_ready_is_refused_by_phase_1_and_trains_nothing(tmp_path):
    store = DatasetStore(tmp_path)
    label = store.create_gesture("Wave")
    for hands in (gesture_hands("Peace"),) * 3:
        store.add_session(label, hands)
    with pytest.raises(DatasetNotReady, match="No gesture"):
        train_profile(store)


def test_a_damaged_dataset_cant_be_trained_on(tmp_path):
    store = DatasetStore(tmp_path)
    build_dataset(store, names=("Peace",), sessions=3, no_gesture_rounds=1)
    next(store.directory.rglob("custom_*/*.json")).write_text("garbage", encoding="utf-8")
    with pytest.raises(DatasetNotReady):
        train_profile(store)


def test_training_data_that_would_be_unsafe_is_refused(trained):
    store, _, _ = trained
    data = store.load_training_data()
    n = len(data.labels)
    no_nogesture = dataclasses.replace(
        data,
        labels=[
            lab if lab != NO_GESTURE_LABEL else next(x for x in data.labels if x != NO_GESTURE_LABEL)
            for lab in data.labels
        ],
    )
    with pytest.raises(TrainingError, match="no-gesture"):
        train_from_data(no_nogesture, "default")
    only_nogesture = dataclasses.replace(data, labels=[NO_GESTURE_LABEL] * n)
    with pytest.raises(TrainingError, match="at least one gesture"):
        train_from_data(only_nogesture, "default")
    nan_world = data.world.copy()
    nan_world[5, 3, 1] = np.nan
    with pytest.raises(TrainingError, match="NaN"):
        train_from_data(dataclasses.replace(data, world=nan_world), "default")
    with pytest.raises(TrainingError, match="line up"):
        train_from_data(dataclasses.replace(data, session_ids=data.session_ids[:-1]), "default")
    with pytest.raises(TrainingError, match="no size"):
        train_from_data(dataclasses.replace(data, world=np.zeros_like(data.world)), "default")
    with pytest.raises(TrainingError, match="no name"):
        train_from_data(dataclasses.replace(data, names={}), "default")
    empty = dataclasses.replace(
        data, labels=[], session_ids=[], world=data.world[:0], raw_image=data.raw_image[:0], aspect=data.aspect[:0]
    )
    with pytest.raises(TrainingError, match="no samples"):
        train_from_data(empty, "default")


@pytest.mark.parametrize("bad", ["forest", "", None])
def test_an_unknown_model_type_is_refused(trained, bad):
    store, _, _ = trained
    with pytest.raises(TrainingError, match="Unknown model type"):
        train_profile(store, model_type=bad)


@pytest.mark.parametrize("bad", [0, -0.5, 1.5, float("nan"), "high", None, True])
def test_a_confidence_threshold_must_be_above_0_and_at_most_1(trained, bad):
    store, _, _ = trained
    with pytest.raises(ModelError):
        train_profile(store, min_confidence=bad)


def test_a_bad_profile_id_cant_train(trained):
    data = trained[0].load_training_data()
    with pytest.raises(TrainingError):
        train_from_data(data, "../escape")


# Saving and loading


def test_a_model_is_saved_in_its_profiles_folder_with_its_details(saved, trained):
    _, ids, result = trained
    meta = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
    assert saved.directory.name == "default" and saved.directory.parent.name == "models"
    assert sorted(p.name for p in saved.directory.iterdir()) == sorted(["model.json", meta["model_file"]])
    assert meta["format"] == pm.MODEL_FORMAT and meta["profile_id"] == "default"
    assert meta["feature_version"] == pm.FEATURE_VERSION and meta["num_features"] == 60
    assert (
        set(meta["labels"]) == set(ids.values()) | {NO_GESTURE_LABEL}
        and meta["names"][NO_GESTURE_LABEL] == "No gesture"
    )
    assert meta["libraries"]["scikit-learn"] == sklearn.__version__ and len(meta["model_sha256"]) == 64
    assert meta["evaluation"]["macro_f1"] == result.evaluation.macro_f1 and meta["created_utc"]


def test_a_reloaded_model_predicts_exactly_like_the_original(saved, trained):
    _, _, result = trained
    loaded = saved.load()
    X = landmark_features(
        np.array([hand_world(c, rng=np.random.default_rng(i)) for i, c in enumerate(GESTURES.values())])
    )
    assert np.array_equal(loaded.estimator.predict_proba(X), result.model.estimator.predict_proba(X))
    assert (
        loaded.labels == result.model.labels and loaded.names == result.model.names and loaded.profile_id == "default"
    )


def test_a_model_is_still_there_after_the_app_restarts(saved, tmp_path):
    again = ModelStore(saved.directory.parent, "default")
    assert again.exists() and again.load().labels
    assert GesturePredictor.from_store(again).predict_hand(gesture_hands("Peace", 1)[0]).status == GESTURE


def test_saving_again_replaces_the_model_and_leaves_one_file(saved, trained):
    store, _, _ = trained
    first = json.loads(saved.metadata_path.read_text(encoding="utf-8"))["model_file"]
    retrained = train_profile(store, model_type=pm.LOGISTIC_REGRESSION, compare=False)
    saved.save(retrained.model)
    meta = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
    assert meta["model_file"] != first and meta["model_type"] == pm.LOGISTIC_REGRESSION
    assert [p.name for p in saved.directory.glob("*.joblib")] == [meta["model_file"]]
    assert saved.load().metadata["model_type"] == pm.LOGISTIC_REGRESSION


def test_a_failed_save_leaves_the_previous_model_working(saved, trained, monkeypatch):
    store, _, _ = trained
    before = saved.load().metadata["created_utc"], saved.metadata_path.read_bytes()
    retrained = train_profile(store, model_type=pm.LOGISTIC_REGRESSION, compare=False)
    real = pm._atomic_write

    def fail_on_metadata(path, data):
        if path.name == pm.METADATA_NAME:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(pm, "_atomic_write", fail_on_metadata)
    with pytest.raises(OSError):
        saved.save(retrained.model)
    monkeypatch.undo()
    assert (saved.load().metadata["created_utc"], saved.metadata_path.read_bytes()) == before
    assert GesturePredictor.from_store(saved).predict_hand(gesture_hands("Call", 1)[0]).status == GESTURE


def test_there_is_no_model_until_one_is_trained(tmp_path):
    models = ModelStore(tmp_path)
    assert not models.exists()
    with pytest.raises(ModelNotFound, match="Train one first"):
        models.load()
    with pytest.raises(ModelNotFound):
        GesturePredictor.from_store(models)


def test_each_profile_has_its_own_model_and_cant_load_anothers(trained, tmp_path):
    _, _, result = trained
    other = dataclasses.replace(
        result.model, profile_id="other", metadata=dict(result.model.metadata, profile_id="other")
    )
    alice, bob = ModelStore(tmp_path, "default"), ModelStore(tmp_path, "other")
    alice.save(result.model)
    bob.save(other)
    assert (
        alice.directory != bob.directory and alice.load().profile_id == "default" and bob.load().profile_id == "other"
    )
    with pytest.raises(ModelError, match="belongs to profile"):
        alice.save(other)
    import shutil

    shutil.copytree(bob.directory, tmp_path / "third")
    with pytest.raises(ModelCorrupt, match="belongs to profile 'other'"):
        ModelStore(tmp_path, "third").load()


@pytest.mark.parametrize("bad", ["", "../escape", "a/b", ".hidden", "x" * 65, "has space", None, 3])
def test_a_profile_id_cant_point_outside_the_models_folder(tmp_path, bad):
    with pytest.raises(ModelError):
        ModelStore(tmp_path, bad)
    assert list(tmp_path.iterdir()) == []


def edit_metadata(models, change):
    meta = json.loads(models.metadata_path.read_text(encoding="utf-8"))
    change(meta)
    models.metadata_path.write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"format": "other"}'])
def test_unreadable_or_foreign_metadata_is_refused(saved, text):
    saved.metadata_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelCorrupt):
        saved.load()


def test_a_model_file_changed_after_saving_is_refused(saved):
    path = saved.directory / json.loads(saved.metadata_path.read_text(encoding="utf-8"))["model_file"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ModelCorrupt, match="checksum"):
        saved.load()
    with pytest.raises(ModelCorrupt):
        GesturePredictor.from_store(saved)


def test_a_missing_or_truncated_model_file_is_refused(saved):
    path = saved.directory / json.loads(saved.metadata_path.read_text(encoding="utf-8"))["model_file"]
    path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(ModelCorrupt):
        saved.load()
    path.unlink()
    with pytest.raises(ModelCorrupt, match="missing or unreadable"):
        saved.load()


def test_a_model_file_that_isnt_a_model_is_refused_even_with_a_matching_checksum(saved):
    import hashlib

    path = saved.directory / json.loads(saved.metadata_path.read_text(encoding="utf-8"))["model_file"]
    path.write_bytes(b"not a joblib file")
    edit_metadata(saved, lambda m: m.update(model_sha256=hashlib.sha256(b"not a joblib file").hexdigest()))
    with pytest.raises(ModelCorrupt, match="can't be loaded"):
        saved.load()


def test_a_model_that_disagrees_with_its_details_is_refused(saved, trained):
    import hashlib
    import io

    import joblib
    from sklearn.dummy import DummyClassifier

    dummy = DummyClassifier(strategy="prior").fit(np.zeros((4, 60)), ["x", "x", "y", "y"])
    buffer = io.BytesIO()
    joblib.dump(dummy, buffer)
    name = json.loads(saved.metadata_path.read_text(encoding="utf-8"))["model_file"]
    (saved.directory / name).write_bytes(buffer.getvalue())
    edit_metadata(saved, lambda m: m.update(model_sha256=hashlib.sha256(buffer.getvalue()).hexdigest()))
    with pytest.raises(ModelCorrupt, match="doesn't match its own details"):
        saved.load()


@pytest.mark.parametrize(
    "change, error, message",
    [
        (lambda m: m.update(version=99), ModelIncompatible, "Unsupported model version"),
        (lambda m: m.update(feature_version=99), ModelIncompatible, "different features"),
        (lambda m: m.update(num_features=61), ModelIncompatible, "different features"),
        (lambda m: m["libraries"].update({"scikit-learn": "0.0.1"}), ModelIncompatible, "scikit-learn"),
        (lambda m: m.pop("libraries"), ModelIncompatible, "scikit-learn"),
        (lambda m: m.update(labels=[]), ModelCorrupt, "list of gestures"),
        (lambda m: m.update(labels=["a", "a", NO_GESTURE_LABEL]), ModelCorrupt, "list of gestures"),
        (
            lambda m: m.update(labels=[lab for lab in m["labels"] if lab != NO_GESTURE_LABEL]),
            ModelCorrupt,
            "list of gestures",
        ),
        (lambda m: m.update(names={}), ModelCorrupt, "list of gestures"),
        (lambda m: m.update(model_file="../../evil.joblib"), ModelCorrupt, "file name"),
        (lambda m: m.update(model_file="model.joblib"), ModelCorrupt, "file name"),
        (lambda m: m.pop("model_sha256"), ModelCorrupt, "checksum"),
    ],
)
def test_metadata_that_is_wrong_or_from_another_version_is_refused(saved, change, error, message):
    edit_metadata(saved, change)
    with pytest.raises(error, match=message):
        saved.load()


def test_a_model_knows_when_the_dataset_has_changed_since_training(trained, tmp_path):
    store, ids, result = trained
    data = store.load_training_data()
    assert result.model.matches(data)
    assert not result.model.matches(dataclasses.replace(data, names={**data.names, ids["Peace"]: "Renamed"}))
    keep = [i for i, g in enumerate(data.labels) if g != ids["Call"]]
    fewer = dataclasses.replace(
        data,
        labels=[data.labels[i] for i in keep],
        session_ids=[data.session_ids[i] for i in keep],
        world=data.world[keep],
        raw_image=data.raw_image[keep],
        aspect=data.aspect[keep],
    )
    assert not result.model.matches(fewer)


# Prediction


@pytest.fixture
def predictor(saved):
    return GesturePredictor.from_store(saved)


def test_a_confident_gesture_comes_back_with_its_label_name_and_confidence(predictor, trained):
    _, ids, _ = trained
    rng = np.random.default_rng(11)
    results = [predictor.predict_hand(h) for h in gesture_hands("Point", 30, rng)]
    assert sum(r.gesture_id == ids["Point"] for r in results) >= 27
    best = max(results, key=lambda r: r.confidence)
    assert (best.status, best.label, best.name) == (GESTURE, ids["Point"], "Point") and 0.7 <= best.confidence <= 1.0


@pytest.mark.parametrize("category", ["neutral", "movement", "transition", "other_pose"])
def test_things_that_are_not_gestures_are_not_reported_as_gestures(predictor, category):
    results = [predictor.predict_hand(h) for h in no_gesture_hands(category, 40, np.random.default_rng(21))]
    assert sum(r.gesture_id is not None for r in results) <= 4  # A few stray frames, not a pattern.
    assert sum(r.status == NO_GESTURE for r in results) >= 20


def test_each_enrolled_gesture_is_found_by_its_own_hand(predictor, trained):
    _, ids, _ = trained
    for name in GESTURES:
        results = [predictor.predict_hand(h) for h in gesture_hands(name, 20, np.random.default_rng(31))]
        assert sum(r.gesture_id == ids[name] for r in results) >= 17, name


def test_a_hand_of_a_different_size_and_place_is_still_recognised(predictor, trained):
    _, ids, _ = trained
    world = hand_world(GESTURES["Peace"], scale=1.0) * 1.3 + np.array([0.2, 0.1, -0.3])
    assert predictor.predict_landmarks(world).gesture_id == ids["Peace"]


class Stub:
    """A model that answers with chosen probabilities, to test the thresholds exactly."""

    n_features_in_ = 60

    def __init__(self, classes, proba):
        self.classes_, self.proba = np.array(classes), proba

    def predict_proba(self, X):
        if isinstance(self.proba, Exception):
            raise self.proba
        return np.tile(self.proba, (len(X), 1))


def stub_predictor(proba, min_confidence=0.7, classes=("custom:a", "custom:b", NO_GESTURE_LABEL)):
    names = {"custom:a": "A", "custom:b": "B", NO_GESTURE_LABEL: "No gesture"}
    model = PersonalModel(Stub(classes, proba), list(classes), names, "default", {"min_confidence": 0.7})
    return GesturePredictor(model, min_confidence)


HAND = make_hand(hand_world(GESTURES["Peace"]))


@pytest.mark.parametrize(
    "proba, status, gesture",
    [
        ([0.9, 0.05, 0.05], GESTURE, "custom:a"),
        ([0.7, 0.2, 0.1], GESTURE, "custom:a"),  # Exactly on the threshold is trusted.
        ([0.69, 0.2, 0.11], LOW_CONFIDENCE, None),
        ([0.4, 0.35, 0.25], LOW_CONFIDENCE, None),
        ([0.05, 0.05, 0.9], NO_GESTURE, None),
        ([0.2, 0.2, 0.6], LOW_CONFIDENCE, None),  # Not even sure it is nothing: still no action.
    ],
)
def test_only_a_confident_enrolled_gesture_counts_as_a_gesture(proba, status, gesture):
    result = stub_predictor(np.array(proba)).predict_hand(HAND)
    assert result.status == status and result.gesture_id == gesture
    assert np.isclose(result.confidence, max(proba))


def test_a_low_confidence_guess_is_reported_but_never_offered_as_a_gesture():
    result = stub_predictor(np.array([0.5, 0.3, 0.2])).predict_hand(HAND)
    assert result.status == LOW_CONFIDENCE and result.label == "custom:a" and result.gesture_id is None
    assert "below 0.70" in result.reason


def test_the_threshold_can_be_changed_per_predictor_and_defaults_to_the_models():
    proba = np.array([0.8, 0.1, 0.1])
    assert stub_predictor(proba, 0.9).predict_hand(HAND).status == LOW_CONFIDENCE
    assert stub_predictor(proba, 0.5).predict_hand(HAND).status == GESTURE
    model = PersonalModel(
        Stub(["custom:a", NO_GESTURE_LABEL], [0.8, 0.2]),
        ["custom:a", NO_GESTURE_LABEL],
        {},
        "default",
        {"min_confidence": 0.9},
    )
    assert (
        GesturePredictor(model).min_confidence == 0.9
        and GesturePredictor(model).predict_hand(HAND).status == LOW_CONFIDENCE
    )


@pytest.mark.parametrize("bad", [0, -1, 1.01, float("nan"), float("inf"), "0.5", True])
def test_an_invalid_threshold_is_refused(bad):
    with pytest.raises(ModelError):
        stub_predictor(np.array([0.9, 0.05, 0.05]), bad)


def test_no_hand_is_not_a_prediction(predictor):
    result = predictor.predict_hand(None)
    assert result.status == NO_HAND and result.gesture_id is None and result.label is None and result.confidence == 0.0


@pytest.mark.parametrize("kind", ["nan", "inf", "short", "flat", "no_size", "aspect", "score"])
def test_invalid_hands_are_refused_without_raising(predictor, kind):
    result = predictor.predict_hand(bad_hand(kind))
    assert result.status == INVALID_INPUT and result.gesture_id is None and result.reason


def test_a_result_with_missing_fields_or_the_wrong_type_is_refused_without_raising(predictor):
    from types import SimpleNamespace

    for junk in (
        SimpleNamespace(),
        SimpleNamespace(world=np.zeros((21, 3))),
        object(),
        "hand",
        5,
        [1, 2, 3],
        {"world": 1},
    ):
        result = predictor.predict_hand(junk)
        assert result.status == INVALID_INPUT and result.gesture_id is None, junk


@pytest.mark.parametrize(
    "value", [None, "abc", np.zeros((21, 2)), np.full((21, 3), np.nan), np.zeros((21, 3)), [[0, 0, 0]] * 21]
)
def test_invalid_landmarks_are_refused_without_raising(predictor, value):
    result = predictor.predict_landmarks(value)
    assert result.status == INVALID_INPUT and result.gesture_id is None


def test_a_model_that_fails_gives_an_error_result_not_a_crash():
    for failure in (RuntimeError("boom"), ValueError("bad shape")):
        result = stub_predictor(failure).predict_hand(HAND)
        assert result.status == ERROR and result.gesture_id is None and repr(failure) in result.reason
    nan = stub_predictor(np.array([np.nan, np.nan, np.nan])).predict_hand(HAND)
    assert nan.status == ERROR and nan.gesture_id is None


def test_a_model_with_the_wrong_number_of_outputs_is_never_trusted():
    # Two probabilities for three classes would otherwise be matched to the wrong labels.
    result = stub_predictor(np.array([0.1, 0.9])).predict_hand(HAND)
    assert result.status == ERROR and result.gesture_id is None and "3 classes" in result.reason


def test_prediction_is_fast_enough_for_live_use_on_a_cpu(predictor):
    hands = gesture_hands("Peace", 100, np.random.default_rng(2))
    predictor.predict_hand(hands[0])
    start = time.perf_counter()
    for hand in hands:
        predictor.predict_hand(hand)
    per_frame_ms = (time.perf_counter() - start) / len(hands) * 1000
    assert per_frame_ms < 50, per_frame_ms  # A 30 fps camera gives about 33 ms per frame.


def test_the_model_modules_dont_load_the_camera_or_mediapipe_libraries():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from gesture_control import personal_model;"
        "bad = [m for m in ('mediapipe', 'cv2', 'PySide6', 'pynput') if m in sys.modules];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


# Command line


class Cli:
    def __init__(self, tmp_path):
        self.datasets, self.models, self.said = tmp_path / "datasets", tmp_path / "models", []

    def run(self, *argv):
        return pm.main(list(argv), datasets_root=self.datasets, models_root=self.models, say=self.said.append)

    @property
    def output(self):
        return "\n".join(self.said)


def test_the_command_line_trains_saves_and_describes_the_model(tmp_path):
    cli = Cli(tmp_path)
    build_dataset(DatasetStore(cli.datasets), names=("Peace", "Call"), sessions=3, no_gesture_rounds=1)
    assert cli.run("info") == 2 and "no trained model" in cli.output
    cli.said.clear()
    assert cli.run("train") == 0
    for part in ("random_forest", "logistic_regression", "confusion matrix", "accuracy", "not a test on other people"):
        assert part in cli.output
    assert ModelStore(cli.models).exists()
    cli.said.clear()
    assert (
        cli.run("info") == 0
        and "Peace" in cli.output
        and "unchanged since training" in cli.output
        and "intact" in cli.output
    )


def test_the_command_line_says_when_the_dataset_changed_since_training(tmp_path):
    cli = Cli(tmp_path)
    store = DatasetStore(cli.datasets)
    build_dataset(store, names=("Peace", "Call"), sessions=3, no_gesture_rounds=1)
    cli.run("train")
    store.delete_gesture(store.find_gesture("Call")[0])
    cli.said.clear()
    assert cli.run("info") == 0 and "has changed since training" in cli.output


def test_the_command_line_wont_train_on_an_unready_dataset_and_saves_nothing(tmp_path):
    cli = Cli(tmp_path)
    DatasetStore(cli.datasets).create_gesture("Wave")
    assert cli.run("train") == 2 and "isn't ready for training" in cli.output
    assert not cli.models.exists()


def test_the_command_line_can_deploy_the_other_model_and_skip_the_comparison(tmp_path):
    cli = Cli(tmp_path)
    build_dataset(DatasetStore(cli.datasets), names=("Peace",), sessions=3, no_gesture_rounds=1)
    assert cli.run("train", "--model", "logistic_regression", "--no-compare") == 0
    assert (
        "random_forest" not in cli.output
        and ModelStore(cli.models).load().metadata["model_type"] == "logistic_regression"
    )


def test_the_command_line_refuses_a_bad_threshold_and_profile(tmp_path):
    cli = Cli(tmp_path)
    build_dataset(DatasetStore(cli.datasets), names=("Peace",), sessions=3, no_gesture_rounds=1)
    assert cli.run("train", "--min-confidence", "2") == 2 and not cli.models.exists()
    assert cli.run("--profile-id", "../x", "info") == 2
    with pytest.raises(SystemExit):
        cli.run("train", "--model", "deep_net")


def test_a_damaged_model_is_reported_by_the_command_line(tmp_path):
    cli = Cli(tmp_path)
    build_dataset(DatasetStore(cli.datasets), names=("Peace",), sessions=3, no_gesture_rounds=1)
    cli.run("train")
    next(ModelStore(cli.models).directory.glob("*.joblib")).write_bytes(b"x")
    cli.said.clear()
    assert cli.run("info") == 2 and "checksum" in cli.output
