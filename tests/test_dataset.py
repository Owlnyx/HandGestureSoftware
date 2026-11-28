"""The personalised gesture dataset: enrolment, samples, no-gesture class, isolation, deletion and corruption."""

from __future__ import annotations

import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from gesture_control import dataset
from gesture_control.dataset import (
    MIN_FRAMES_PER_SESSION,
    NO_GESTURE_CATEGORIES,
    NO_GESTURE_LABEL,
    CorruptDataset,
    DatasetError,
    DatasetNotReady,
    DatasetStore,
    DuplicateGesture,
    InvalidGestureName,
    InvalidSample,
    RecordingRejected,
    UnknownGesture,
    frame_from_hand,
    validate_gesture_name,
    validate_landmarks,
)
from gesture_control.profile import BUILTINS, CustomGesture, Profile
from tests.dataset_fixtures import (
    FRAMES,
    POSES,
    bad_hand,
    hand_of,
    hands_of,
    read_manifest,
    ready_store,
    record_gesture,
    record_no_gesture,
    rewrite_session,
    session_file,
    write_manifest,
)


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path)


def issues_of(store, severity=None):
    report = store.validate()
    return [i for i in report.issues if severity is None or i.severity == severity]


def sessions_on_disk(store):
    folder = store.directory / "sessions"
    return sorted(p for p in folder.rglob("*.json")) if folder.exists() else []


# Gesture creation and validation


def test_a_gesture_gets_a_stable_id_in_the_apps_own_form(store):
    label = store.create_gesture("My wave")
    assert label.startswith("custom:") and label != NO_GESTURE_LABEL
    assert DatasetStore(store.root).find_gesture("my wave") == (label, "My wave")


def test_several_gestures_for_one_profile_have_different_ids(store):
    labels = {store.create_gesture(name) for name in ("One", "Two", "Three")}
    assert len(labels) == 3
    assert [g.name for g in store.list_gestures()] == ["One", "Two", "Three"]


def test_names_are_cleaned_up():
    assert validate_gesture_name("  My   wave ") == "My wave"
    assert validate_gesture_name("tab\tand\nnewline") == "tab and newline"


@pytest.mark.parametrize(
    "name",
    ["", "   ", "x" * 41, "bad/name", "semi;colon", "nul\x00byte", "emoji 👋", "no gesture", "None", "__no_gesture__", None, 7],
)
def test_invalid_gesture_names_are_refused_with_a_reason(store, name):
    with pytest.raises(InvalidGestureName) as caught:
        store.create_gesture(name)
    assert str(caught.value)
    assert not store.manifest_path.exists()


@pytest.mark.parametrize("again", ["Wave", "wave", "  WAVE  ", "Wave "])
def test_duplicate_names_are_refused_ignoring_case_and_spacing(store, again):
    store.create_gesture("Wave")
    with pytest.raises(DuplicateGesture):
        store.create_gesture(again)
    assert len(store.list_gestures()) == 1


def test_a_name_used_by_a_builtin_gesture_is_refused(store):
    with pytest.raises(DuplicateGesture):
        store.create_gesture(BUILTINS["fist"].name)


def test_a_name_used_by_a_custom_gesture_in_the_profile_is_refused(tmp_path):
    profile = Profile(custom=[CustomGesture("custom:abc", "Salute", [], 0.0)])
    store = DatasetStore(tmp_path, profile=profile)
    with pytest.raises(DuplicateGesture):
        store.create_gesture("salute")


def test_a_gesture_the_profile_already_has_can_be_enrolled_with_its_own_id(tmp_path):
    profile = Profile(custom=[CustomGesture("custom:abc123", "Salute", [], 0.0)])
    store = DatasetStore(tmp_path, profile=profile)
    assert store.adopt_profile_gesture("custom:abc123") == "custom:abc123"
    assert store.find_gesture("Salute") == ("custom:abc123", "Salute")
    with pytest.raises(DuplicateGesture):
        store.adopt_profile_gesture("custom:abc123")
    with pytest.raises(UnknownGesture):
        store.adopt_profile_gesture("custom:nothere")
    with pytest.raises(UnknownGesture):
        DatasetStore(tmp_path / "other").adopt_profile_gesture("custom:abc123")


def test_an_unknown_gesture_is_reported_not_guessed(store):
    store.create_gesture("Wave")
    with pytest.raises(UnknownGesture):
        store.find_gesture("Waves")
    with pytest.raises(UnknownGesture):
        store.add_session("custom:missing", hands_of())


# Landmark shape and validity


def test_good_landmarks_are_accepted_as_21_by_3():
    assert validate_landmarks(hand_of().world).shape == (21, 3)


@pytest.mark.parametrize(
    "value",
    [np.zeros((20, 3)), np.zeros((22, 3)), np.zeros((21, 2)), np.zeros((21, 4)), np.zeros(63), np.zeros((1, 21, 3)), [], None, "abc", [[1, 2], [3]]],
)
def test_landmarks_with_the_wrong_shape_or_type_are_refused(value):
    with pytest.raises(InvalidSample):
        validate_landmarks(value)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_landmarks_with_missing_or_infinite_values_are_refused(bad):
    landmarks = hand_of().world
    landmarks[5, 2] = bad
    with pytest.raises(InvalidSample, match="NaN|infinite"):
        validate_landmarks(landmarks)


@pytest.mark.parametrize("kind", ["nan", "inf", "short", "flat", "no_size", "aspect", "score"])
def test_a_detector_result_with_a_problem_is_refused(kind):
    with pytest.raises(InvalidSample):
        frame_from_hand(bad_hand(kind))


def test_a_detector_result_missing_a_field_is_refused():
    incomplete = SimpleNamespace(world=hand_of().world, raw_image=hand_of().raw_image)
    with pytest.raises(InvalidSample, match="incomplete"):
        frame_from_hand(incomplete)


def test_a_valid_result_keeps_all_21_landmarks_in_both_forms():
    hand = hand_of("assets_victory")
    frame = frame_from_hand(hand)
    assert frame.world.shape == frame.raw_image.shape == (21, 3)
    assert np.array_equal(frame.world, hand.world) and np.array_equal(frame.raw_image, hand.raw_image)
    assert frame.aspect == hand.aspect and frame.handedness == "Right"


# Recording sessions


def test_several_sessions_of_one_gesture_are_stored_and_counted(store):
    label = store.create_gesture("Wave")
    results = record_gesture(store, label, 4)
    assert [r.valid_frames for r in results] == [FRAMES] * 4
    assert len({r.session_id for r in results}) == 4
    (summary,) = store.list_gestures()
    assert (summary.sessions, summary.valid_frames, summary.complete) == (4, 4 * FRAMES, True)


def test_a_session_keeps_its_gesture_its_profile_and_its_details(store):
    label = store.create_gesture("Wave")
    result = store.add_session(label, hands_of(), no_hand_frames=3, started_utc="2026-01-02T03:04:05+00:00", duration_s=3.01)
    document = json.loads(session_file(store).read_text(encoding="utf-8"))
    assert (document["profile_id"], document["label"], document["session_id"]) == ("default", label, result.session_id)
    assert document["started_utc"] == "2026-01-02T03:04:05+00:00" and document["duration_s"] == 3.01
    assert document["stats"] == {"valid_frames": FRAMES, "rejected_frames": 0, "no_hand_frames": 3}
    assert len(document["frames"]) == FRAMES
    assert set(document["frames"][0]) == {"world", "raw_image", "aspect", "handedness", "score"}
    assert np.array(document["frames"][0]["world"]).shape == (21, 3)


def test_the_dataset_records_its_version_and_how_landmarks_are_stored(store):
    store.create_gesture("Wave")
    manifest = read_manifest(store)
    assert manifest["format"] == dataset.DATASET_FORMAT and manifest["version"] == dataset.DATASET_VERSION
    assert manifest["landmark_spec"]["num_landmarks"] == 21 and manifest["landmark_spec"]["dims"] == 3
    assert manifest["created_utc"] and manifest["updated_utc"] and manifest["profile_id"] == "default"


def test_no_video_or_picture_is_ever_written(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 3)
    record_no_gesture(store)
    suffixes = {p.suffix for p in store.directory.rglob("*") if p.is_file()}
    assert suffixes == {".json"}


@pytest.mark.parametrize(
    "hands, no_hand, message",
    [
        ([], 0, "empty"),
        ([], 40, "No hand was detected"),
        (hands_of(MIN_FRAMES_PER_SESSION - 1), 0, "usable frames"),
        (hands_of(25), 20, "only 25 of 45"),
        ([bad_hand("nan")] * 25, 0, "No hand was detected"),
    ],
)
def test_a_recording_that_cant_be_used_is_refused_and_saves_nothing(store, hands, no_hand, message):
    label = store.create_gesture("Wave")
    before = store.manifest_path.read_bytes()
    with pytest.raises(RecordingRejected, match=message):
        store.add_session(label, hands, no_hand_frames=no_hand)
    assert store.manifest_path.read_bytes() == before
    assert sessions_on_disk(store) == []


def test_a_few_unusable_frames_are_left_out_and_counted_not_hidden(store):
    label = store.create_gesture("Wave")
    hands = hands_of(30) + [bad_hand("nan"), bad_hand("short"), bad_hand("no_size")]
    result = store.add_session(label, hands)
    assert (result.valid_frames, result.rejected_frames) == (30, 3)
    document = json.loads(session_file(store).read_text(encoding="utf-8"))
    assert document["stats"]["rejected_frames"] == 3 and len(document["frames"]) == 30


def test_frames_without_a_hand_are_counted_but_never_stored_as_samples(store):
    label = store.create_gesture("Wave")
    store.add_session(label, hands_of(30), no_hand_frames=8)
    document = json.loads(session_file(store).read_text(encoding="utf-8"))
    assert document["stats"]["no_hand_frames"] == 8 and len(document["frames"]) == 30
    assert store.list_gestures()[0].valid_frames == 30


def test_a_negative_no_hand_count_is_refused(store):
    label = store.create_gesture("Wave")
    with pytest.raises(DatasetError):
        store.add_session(label, hands_of(), no_hand_frames=-1)


def test_a_failed_index_update_leaves_no_stray_session_file(store, monkeypatch):
    label = store.create_gesture("Wave")
    real = dataset._atomic_write
    calls = []

    def fail_on_manifest(path, text):
        calls.append(path.name)
        if path.name == dataset.MANIFEST_NAME:
            raise OSError("disk full")
        real(path, text)

    monkeypatch.setattr(dataset, "_atomic_write", fail_on_manifest)
    with pytest.raises(OSError):
        store.add_session(label, hands_of())
    monkeypatch.undo()
    assert sessions_on_disk(store) == [] and read_manifest(store)["sessions"] == []
    assert calls[-1] == dataset.MANIFEST_NAME


# The no-gesture class


def test_no_gesture_has_its_own_label_that_cant_clash_with_a_gesture(store):
    assert not NO_GESTURE_LABEL.startswith("custom:")
    labels = {store.create_gesture(f"G{n}") for n in range(20)}
    assert NO_GESTURE_LABEL not in labels
    with pytest.raises(InvalidGestureName):
        store.create_gesture("No gesture")


def test_no_gesture_sessions_need_a_known_category(store):
    with pytest.raises(DatasetError, match="category"):
        store.add_session(NO_GESTURE_LABEL, hands_of())
    with pytest.raises(DatasetError, match="category"):
        store.add_session(NO_GESTURE_LABEL, hands_of(), category="sleeping")
    assert sessions_on_disk(store) == []


def test_only_no_gesture_sessions_have_a_category(store):
    label = store.create_gesture("Wave")
    with pytest.raises(DatasetError, match="Only no-gesture"):
        store.add_session(label, hands_of(), category="neutral")


def test_no_gesture_sessions_are_stored_apart_from_gestures_with_their_category(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 1)
    results = record_no_gesture(store)
    assert len(results) == len(NO_GESTURE_CATEGORIES)
    manifest = read_manifest(store)
    no_gesture = [s for s in manifest["sessions"] if s["label"] == NO_GESTURE_LABEL]
    assert sorted(s["category"] for s in no_gesture) == sorted(NO_GESTURE_CATEGORIES)
    assert all(s["file"].startswith("sessions/no_gesture/") for s in no_gesture)
    assert not any(s["file"].startswith("sessions/no_gesture/") for s in manifest["sessions"] if s["label"] == label)


def test_no_gesture_is_not_ready_until_every_kind_has_been_recorded(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 3)
    record_no_gesture(store, NO_GESTURE_CATEGORIES[:3])
    report = store.validate()
    assert not report.ready_for_training and not report.no_gesture.complete
    assert any("other_pose" in i.message for i in report.incomplete)
    record_no_gesture(store, NO_GESTURE_CATEGORIES[3:])
    assert store.validate().ready_for_training


def test_a_dataset_without_any_no_gesture_samples_is_not_ready(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 5)
    report = store.validate()
    assert not report.ready_for_training and report.no_gesture.sessions == 0


def test_no_gesture_can_be_cleared_and_recorded_again_without_touching_gestures(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 3)
    record_no_gesture(store)
    assert store.clear_no_gesture() == len(NO_GESTURE_CATEGORIES)
    assert store.validate().no_gesture.sessions == 0 and store.list_gestures()[0].sessions == 3
    assert not (store.directory / "sessions" / "no_gesture").exists()
    with pytest.raises(DatasetError):
        store.delete_gesture(NO_GESTURE_LABEL)


# Listing, counts and readiness


def test_listing_gives_each_gestures_sessions_and_valid_samples(store):
    a, b = store.create_gesture("Wave"), store.create_gesture("Salute")
    record_gesture(store, a, 4)
    record_gesture(store, b, 2, "assets_victory")
    wave, salute = store.list_gestures()
    assert (wave.name, wave.sessions, wave.valid_frames, wave.complete) == ("Wave", 4, 4 * FRAMES, True)
    assert (salute.name, salute.sessions, salute.valid_frames, salute.complete) == ("Salute", 2, 2 * FRAMES, False)


def test_an_incomplete_gesture_is_identified_and_blocks_training(store):
    a, b = store.create_gesture("Wave"), store.create_gesture("Salute")
    record_gesture(store, a, 3)
    record_gesture(store, b, 2)
    record_no_gesture(store)
    report = store.validate()
    assert not report.ready_for_training
    assert [i.where for i in report.incomplete] == ["Salute"]
    with pytest.raises(DatasetNotReady, match="Salute"):
        store.load_training_data()


def test_nothing_enrolled_is_never_ready(store):
    assert not store.validate().ready_for_training
    store.create_gesture("Wave")
    assert not store.validate().ready_for_training
    with pytest.raises(DatasetNotReady):
        store.load_training_data()


def test_a_complete_dataset_is_ready(tmp_path):
    store, _ = ready_store(tmp_path)
    report = store.validate()
    assert report.ready_for_training and not report.issues
    assert all(g.complete for g in report.gestures) and report.no_gesture.complete


def test_a_session_with_too_few_frames_on_disk_counts_as_incomplete(tmp_path):
    store, _ = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc.update(frames=doc["frames"][:5]))
    report = store.validate()
    assert not report.ready_for_training and report.gestures[0].sessions == 2 and report.gestures[0].invalid_sessions == 1
    assert not report.gestures[0].complete


# Deleting


def test_deleting_a_gesture_removes_it_and_only_its_samples(tmp_path):
    store, (wave, salute) = ready_store(tmp_path)
    gone = [p for p in sessions_on_disk(store) if p.parent.name == wave.replace(":", "_")]
    kept = [p for p in sessions_on_disk(store) if p not in gone]
    assert len(gone) == 3
    assert store.delete_gesture(wave) == 3
    assert not any(p.exists() for p in gone) and all(p.exists() for p in kept)
    assert [g.name for g in store.list_gestures()] == ["Salute"]
    assert all(s["label"] != wave for s in read_manifest(store)["sessions"])
    assert store.validate().ready_for_training


def test_deleting_an_unknown_gesture_changes_nothing(tmp_path):
    store, _ = ready_store(tmp_path)
    before = store.manifest_path.read_bytes(), sessions_on_disk(store)
    with pytest.raises(UnknownGesture):
        store.delete_gesture("custom:nothere")
    assert (store.manifest_path.read_bytes(), sessions_on_disk(store)) == before


def test_a_deleted_gestures_name_can_be_used_again_with_a_new_id(store):
    old = store.create_gesture("Wave")
    record_gesture(store, old, 3)
    store.delete_gesture(old)
    new = store.create_gesture("Wave")
    assert new != old and store.list_gestures()[0].sessions == 0


def test_a_gesture_with_a_damaged_session_can_still_be_deleted(tmp_path):
    store, (wave, _) = ready_store(tmp_path)
    session_file(store, 0).write_text("garbage", encoding="utf-8")
    store.delete_gesture(wave)
    assert [g.name for g in store.list_gestures()] == ["Salute"]
    assert not any(i.severity == "error" for i in store.validate().issues)


# Profiles stay separate


def test_profiles_are_stored_in_separate_folders_and_listed_separately(tmp_path):
    alice, bob = DatasetStore(tmp_path, "alice"), DatasetStore(tmp_path, "bob")
    a, b = alice.create_gesture("Wave"), bob.create_gesture("Wave")
    record_gesture(alice, a, 3)
    record_gesture(bob, b, 4)
    assert alice.directory != bob.directory and alice.directory.parent == bob.directory.parent == tmp_path
    assert [(g.name, g.sessions) for g in alice.list_gestures()] == [("Wave", 3)]
    assert [(g.name, g.sessions) for g in bob.list_gestures()] == [("Wave", 4)]
    with pytest.raises(UnknownGesture):
        alice.find_gesture(b)


def test_deleting_in_one_profile_leaves_another_exactly_as_it_was(tmp_path):
    alice, a_labels = ready_store(tmp_path, "alice")
    bob, _ = ready_store(tmp_path, "bob")
    before = {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "bob").rglob("*") if p.is_file()}
    alice.delete_gesture(a_labels[0])
    alice.clear_no_gesture()
    record_gesture(alice, alice.create_gesture("Extra"), 3)
    after = {p.relative_to(tmp_path): p.read_bytes() for p in (tmp_path / "bob").rglob("*") if p.is_file()}
    assert before == after and bob.validate().ready_for_training


@pytest.mark.parametrize("bad", ["", "../escape", "a/b", "a\\b", ".hidden", "x" * 65, "has space", None, 3])
def test_a_profile_id_cant_point_outside_the_datasets_folder(tmp_path, bad):
    with pytest.raises(DatasetError):
        DatasetStore(tmp_path, bad)
    assert list(tmp_path.iterdir()) == []


def test_a_dataset_copied_into_another_profile_is_refused_not_adopted(tmp_path):
    bob, _ = ready_store(tmp_path, "bob")
    shutil.copytree(bob.directory, tmp_path / "alice")
    alice = DatasetStore(tmp_path, "alice")
    report = alice.validate()
    assert not report.ready_for_training and any("belongs to profile 'bob'" in i.message for i in report.errors)
    with pytest.raises(CorruptDataset):
        alice.create_gesture("New")
    with pytest.raises(CorruptDataset):
        alice.delete_gesture(next(iter(read_manifest(alice)["gestures"]))["id"])
    assert bob.validate().ready_for_training


# Corrupt, damaged and incomplete datasets


def damage_manifest(store, change):
    data = read_manifest(store)
    change(data)
    write_manifest(store, data)


def assert_refused(store, message):
    report = store.validate()
    assert not report.ready_for_training
    assert any(message in i.message for i in report.errors + report.incomplete), report.issues
    with pytest.raises(DatasetNotReady):
        store.load_training_data()


@pytest.mark.parametrize("text", ["", "not json", "{", "[]", '{"format": "something else"}', "null"])
def test_an_unreadable_or_foreign_dataset_file_is_reported_not_crashed_on(tmp_path, text):
    store, _ = ready_store(tmp_path)
    store.manifest_path.write_text(text, encoding="utf-8")
    report = store.validate()
    assert not report.ready_for_training and report.errors
    with pytest.raises(CorruptDataset):
        store.create_gesture("New")
    with pytest.raises(CorruptDataset):
        store.add_session(NO_GESTURE_LABEL, hands_of(), category="neutral")


def test_a_dataset_file_that_is_missing_entirely_is_not_ready(tmp_path):
    store, _ = ready_store(tmp_path)
    store.manifest_path.unlink()
    assert not store.validate().ready_for_training


def test_a_newer_dataset_version_is_refused(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d.update(version=99))
    assert_refused(store, "Unsupported dataset version")


def test_a_manifest_missing_its_lists_or_fields_is_refused(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d.pop("sessions"))
    assert_refused(store, "missing its gesture or session list")
    store, _ = ready_store(tmp_path / "b")
    damage_manifest(store, lambda d: d["gestures"][0].pop("name"))
    assert_refused(store, "incomplete")


def test_a_session_changed_after_it_was_saved_is_caught_by_its_checksum(tmp_path):
    store, _ = ready_store(tmp_path)
    path = session_file(store, 0)
    path.write_text(path.read_text(encoding="utf-8").replace("0.", "9.", 3), encoding="utf-8")
    assert_refused(store, "checksum mismatch")


def test_a_truncated_session_file_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    path = session_file(store, 1)
    path.write_bytes(path.read_bytes()[:200])
    assert_refused(store, "checksum mismatch")


def test_a_missing_session_file_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    session_file(store, 2).unlink()
    assert_refused(store, "missing or unreadable")


def test_a_session_that_isnt_valid_json_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    path = session_file(store, 0)
    text = "{broken"
    path.write_text(text, encoding="utf-8")
    damage_manifest(store, lambda d: d["sessions"][0].update(sha256=hashlib.sha256(text.encode()).hexdigest()))
    assert_refused(store, "isn't valid JSON")


def test_a_saved_frame_with_the_wrong_landmark_count_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc["frames"][4].update(world=doc["frames"][4]["world"][:20]))
    assert_refused(store, "must be 21 landmarks with 3 coordinates")


def test_a_saved_frame_with_two_coordinates_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc["frames"][0].update(raw_image=[p[:2] for p in doc["frames"][0]["raw_image"]]))
    assert_refused(store, "must be 21 landmarks with 3 coordinates")


def test_a_saved_frame_with_missing_values_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)

    def blank(doc):
        doc["frames"][2]["world"][7][1] = None

    rewrite_session(store, 0, blank)
    assert_refused(store, "World landmarks contain missing")


def test_a_saved_frame_missing_a_field_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc["frames"][0].pop("handedness"))
    assert_refused(store, "missing: handedness")


def test_an_empty_saved_recording_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc.update(frames=[]))
    assert_refused(store, "recording is empty")


def test_a_frame_count_that_disagrees_with_the_index_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["sessions"][0].update(frames=999))
    assert_refused(store, "lists 999")


def test_a_session_for_a_gesture_that_isnt_enrolled_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["sessions"][0].update(label="custom:ghost"))
    assert_refused(store, "isn't enrolled")


def test_a_session_file_claiming_another_gesture_is_caught(tmp_path):
    store, (wave, salute) = ready_store(tmp_path)
    rewrite_session(store, 0, lambda doc: doc.update(label=salute))
    assert_refused(store, "label is")


def test_duplicate_gesture_ids_are_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["gestures"].append(dict(d["gestures"][0], name="Copy")))
    assert_refused(store, "appears more than once")


def test_duplicate_gesture_names_are_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["gestures"][1].update(name=d["gestures"][0]["name"].upper()))
    assert_refused(store, "appears more than once")


def test_a_gesture_id_that_could_clash_with_no_gesture_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["gestures"][0].update(id=NO_GESTURE_LABEL))
    assert_refused(store, "isn't valid")


def test_a_gesture_without_a_name_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["gestures"][0].update(name="   "))
    assert_refused(store, "has no name")


def test_duplicate_session_ids_are_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["sessions"][1].update(session_id=d["sessions"][0]["session_id"]))
    assert_refused(store, "listed more than once")


@pytest.mark.parametrize("target", ["../../outside.json", "/etc/passwd", "sessions/../../x.json", "dataset.json"])
def test_an_index_entry_pointing_outside_its_folder_is_never_read(tmp_path, target):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["sessions"][0].update(file=target))
    assert_refused(store, "outside where this gesture's files belong")


def test_an_unknown_no_gesture_category_is_caught(tmp_path):
    store, _ = ready_store(tmp_path)
    index = next(i for i, s in enumerate(read_manifest(store)["sessions"]) if s["label"] == NO_GESTURE_LABEL)
    damage_manifest(store, lambda d: d["sessions"][index].update(category="napping"))
    assert_refused(store, "Unknown no-gesture category")


def test_a_stray_file_is_only_a_warning_and_never_used(tmp_path):
    store, _ = ready_store(tmp_path)
    (store.directory / "sessions" / "stray.json").write_text("{}", encoding="utf-8")
    report = store.validate()
    assert report.ready_for_training and [i.severity for i in report.issues] == ["warning"]
    assert len(store.load_training_data().labels) == len(sessions_on_disk(store)) * FRAMES - FRAMES


def test_a_damaged_dataset_cant_be_added_to(tmp_path):
    store, _ = ready_store(tmp_path)
    damage_manifest(store, lambda d: d["gestures"].append(dict(d["gestures"][0])))
    before = store.manifest_path.read_bytes()
    with pytest.raises(CorruptDataset):
        store.add_session(NO_GESTURE_LABEL, hands_of(), category="neutral")
    assert store.manifest_path.read_bytes() == before


def test_validation_never_raises_on_damage_it_reports_it(tmp_path):
    store, _ = ready_store(tmp_path)
    for index in range(len(read_manifest(store)["sessions"])):
        path = session_file(store, index)
        path.write_bytes(bytes(range(256)))
    report = store.validate()
    assert not report.ready_for_training and len(report.errors) == len(read_manifest(store)["sessions"])


# Surviving a restart, and what Phase 2 receives


def test_everything_is_still_there_after_the_app_restarts(tmp_path):
    store, labels = ready_store(tmp_path)
    expected = [(g.name, g.sessions, g.valid_frames) for g in store.list_gestures()]
    reopened = DatasetStore(tmp_path)
    assert [(g.name, g.sessions, g.valid_frames) for g in reopened.list_gestures()] == expected
    assert reopened.validate().ready_for_training
    assert reopened.find_gesture(labels[1])[1] == "Salute"
    reopened.add_session(labels[0], hands_of(), no_hand_frames=1)
    assert DatasetStore(tmp_path).list_gestures()[0].sessions == 4


def test_training_data_is_the_stored_landmarks_with_labels_and_sessions(tmp_path):
    store, (wave, salute) = ready_store(tmp_path)
    data = DatasetStore(tmp_path).load_training_data()
    n = len(data.labels)
    assert n == len(read_manifest(store)["sessions"]) * FRAMES
    assert data.world.shape == data.raw_image.shape == (n, 21, 3) and data.aspect.shape == (n,)
    assert len(data.session_ids) == n and len(set(data.session_ids)) == len(read_manifest(store)["sessions"])
    assert set(data.labels) == {wave, salute, NO_GESTURE_LABEL}
    assert data.names == {wave: "Wave", salute: "Salute", NO_GESTURE_LABEL: "No gesture"}
    assert np.isfinite(data.world).all() and np.isfinite(data.raw_image).all()


def test_stored_landmarks_match_what_the_detector_produced(store):
    label = store.create_gesture("Wave")
    sent = hands_of(25, "assets_victory", seed=7)
    store.add_session(label, sent, no_hand_frames=1)
    record_gesture(store, label, 2)
    record_no_gesture(store)
    data = store.load_training_data()
    first = [i for i, s in enumerate(data.session_ids) if s == data.session_ids[0]]
    assert len(first) == 25
    assert np.allclose(data.world[first], np.array([h.world for h in sent]), atol=1e-6)
    assert np.allclose(data.raw_image[first], np.array([h.raw_image for h in sent]), atol=1e-6)
    assert np.allclose(data.aspect[first], [h.aspect for h in sent])


def test_training_data_is_refused_for_a_dataset_that_isnt_ready(store):
    label = store.create_gesture("Wave")
    record_gesture(store, label, 3)
    with pytest.raises(DatasetNotReady, match="No gesture"):
        store.load_training_data()


def test_poses_used_by_the_tests_are_distinct_real_hands():
    worlds = [hand_of(p).world for p in POSES]
    assert all(not np.allclose(a, b) for i, a in enumerate(worlds) for b in worlds[i + 1 :])
