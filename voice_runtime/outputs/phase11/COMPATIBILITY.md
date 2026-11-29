# Cross-platform inference preparation

| Component | Voice artifact training and verified Windows inference | Reported macOS Facial Attendance environment |
| --- | --- | --- |
| Python | 3.12.10 | 3.13.17 |
| NumPy | 2.2.6 | 2.2.6 |
| scikit-learn | 1.6.1 | 1.9.1 |
| SciPy | 1.15.3 | 1.18.1 |
| Joblib | 1.5.1 | 1.6.0 |

The trained Joblib contains a scikit-learn Pipeline, StandardScaler and RBF SVC. The supported way to load the local artifact is with the training library versions. The voice loader checks scikit-learn and Joblib versions and the exact audio source and feature dependency fingerprint, including SciPy. The reported Facial Attendance environment fails those version requirements. scikit-learn does not support loading persisted estimators across scikit-learn versions. [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)

The separate pinned inference requirements match the Windows training runtime for the relevant libraries. The Windows Python 3.12.10 parity probe ran successfully. A binary-only download found and verified availability of all 26 wheels for standard CPython 3.13 on macOS ARM64 12.0 or later. This includes the actual scikit-learn 1.6.1 ARM64 wheel and the SciPy 1.15.3 macOS 12 ARM64 wheel. Binary resolution and hashes are evidence of packaging availability. Execution, numerical parity and PortAudio capture on macOS still need native testing. [Pinned requirements](requirements.inference.txt) · [Wheel SHA-256 manifest](macos_wheel_hashes.json) · [Wheel resolution log](macos-wheel-resolution.log) · [scikit-learn release wheels](https://pypi.org/project/scikit-learn/1.6.1/) · [SciPy release wheels](https://pypi.org/project/scipy/1.15.3/) · [Windows parity log](windows-parity.log)

## Next native Apple Silicon check

Run these commands only in the individual project on macOS. Confirm that `python3.13` is a native arm64 Python 3.13.17 and that the machine runs macOS 12 or newer. Copy the trusted local model, both original and Phase 1.1 freeze files, original `src/`, `demo/`, `enroll.py` and the Phase 1.1 folder while preserving source file bytes. The frozen feature signature includes the exact bytes of `src/audio.py`. For an offline installation, also transfer the downloaded wheel directory separately.

```bash
python3.13 -c 'import platform, sys; print(sys.version, platform.machine(), platform.mac_ver()[0])'
python3.13 -m venv .venv-voice-phase11
./.venv-voice-phase11/bin/python -m pip install --only-binary=:all: -r outputs/phase11/requirements.inference.txt
./.venv-voice-phase11/bin/python -m pip check
./.venv-voice-phase11/bin/python -m outputs.phase11.portability_probe
./.venv-voice-phase11/bin/python -m outputs.phase11.microphone devices
```

For offline installation replace the install line with:

```bash
./.venv-voice-phase11/bin/python -m pip install --no-index --find-links data/phase11/macos-wheels -r outputs/phase11/requirements.inference.txt
```

The parity probe compares deterministic resampled feature vectors and SVM scores against the Windows reference with documented numerical tolerances and exact decision agreement. It is a software check. After it passes on the Mac, enroll a fresh consenting test profile and exercise the microphone protocol. Load only local trusted Joblib artifacts. Keep the Facial Attendance environment independent. If a future integration requires a single process with a newer scikit-learn, retrain and export in that supported environment and validate the new artifact and threshold in a separate experiment.
