# Changelog

Notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Personalised gesture data collection (Phase 1 of adaptive gestures). `python -m gesture_control.enrolment` enrols
  your own gestures and records short landmark sessions through the existing camera and detector, plus a "no gesture"
  set for what is not a gesture. Samples are saved locally under `user_data/datasets/` as landmarks only, never video,
  and a dataset is only reported ready for training when every file checks out. Nothing is trained or recognised yet,
  and the desktop app and its settings are unchanged.
- Personal gesture model (Phase 2 of adaptive gestures). `python -m gesture_control.personal_model train` learns your
  own gestures and a "no gesture" class from the recorded dataset, tests them on whole recording sessions held out
  (never on neighbouring frames), prints accuracy, precision, recall, F1 and a confusion matrix, and saves the model
  per profile. It can name a hand and say how confident it is, and refuses a missing, damaged or outdated model, an
  unusable hand, or a low-confidence guess. Nothing acts on these predictions yet, and the app is unchanged. This
  needs scikit-learn, which is now in requirements.txt.
- The pinned camera. While the app is running and minimized or in the tray, a small always-on-top window shows your
  hand, the gesture it can see, and where your finger lands on the screen. Clicks pass through it. Settings can move it
  to another corner or turn it off.

## [1.0.0] - 2026-10-31

First public release.

### Added

- Desktop app with Home, Gestures, Apps, Permissions and Settings pages, and a system tray icon.
- Built-in gestures for the air mouse, click, drag, double click, media, volume, virtual desktops, and opening apps
  and websites.
- Your own gestures, from a list of poses or recorded with your camera, which can run several steps in a row.
- Per-app rules, a permission for each kind of action, and a Practice mode where nothing really happens.
- Windows `HandGestureControl.exe`, built by `scripts/build_exe.py`, with a self-test of the built app.
- The version number in Settings, and `main.py --version`.
- MIT license, contribution guidelines, security policy, and automated tests and release builds.

### Fixed

- Text typed by a gesture no longer appears in the activity feed or `user_data/app.log`, as it may be private.
- A gesture with one invalid step, such as an unknown key in a hand-edited settings file, no longer stops gesture
  control. It is reported as blocked instead.
- A damaged `calibration.json` no longer stops the app from starting gesture control. It is ignored with a warning.
