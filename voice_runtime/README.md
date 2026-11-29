# Speaker verification macOS transfer

Phase 1.3A transfers the original RBF SVM and the Phase 1.1 threshold **0.1328387753555281** unchanged. The bundle uses three enrolled feature vectors and an inclusive threshold on the mean of three decision scores. Use the Phase 1.1 CLI commands below.

The target is native Apple Silicon macOS 12 or later with standard CPython 3.13.17 installed separately. The supplied wheelhouse allows package installation without a network connection. The separate virtual environment uses the model's original library versions. See the [compatibility notes](outputs/phase11/COMPATIBILITY.md) for the version comparison and [Windows microphone observations](WINDOWS_MICROPHONE_NOTES.md) for the scope of the live demo.

## 1. Extract, verify and install

From the directory containing the ZIP, such as Downloads, use a new extraction directory. Verify SHA-256 before running the model. Use only this trusted locally generated Joblib artifact.

```bash
cd ~/Downloads
mkdir speaker-verification-transfer
unzip speaker-verification-macos.zip -d speaker-verification-transfer
cd speaker-verification-transfer/speaker-verification-macos
shasum -a 256 -c SHA256SUMS
python3.13 -c 'import platform, sys; print(sys.version.split()[0], platform.machine(), platform.mac_ver()[0]); assert sys.version_info[:3] == (3, 13, 17) and platform.machine() == "arm64" and int(platform.mac_ver()[0].split(".")[0]) >= 12'
python3.13 -m venv .venv-macos
./.venv-macos/bin/python -m pip install --no-index --only-binary=:all: --find-links data/phase11/macos-wheels -r outputs/phase11/requirements.inference.txt
./.venv-macos/bin/python -m pip check
```

Continue after the checksum, platform and installation commands pass. If the extraction directory already exists, choose a fresh directory to keep any prior local profiles and logs intact.

## 2. Run offline inference checks

```bash
./.venv-macos/bin/python -m unittest discover -s tests -v
./.venv-macos/bin/python -m outputs.phase11.portability_probe
./.venv-macos/bin/python -m outputs.phase11.microphone devices
```

The five automated fixture tests exercise WAV loading and resampling, 120-dimensional feature vectors, match and mismatch scores, threshold identity, invalid audio and profile storage. `fixtures/expected.json` contains the Windows reference data and tolerances. All six WAV files contain generated numerical signals, including one silent file. The older Phase 1.1 in-memory probe compares a second set of expected Windows outputs. Scores may vary slightly across numeric backends within the recorded tolerance. Match decisions must agree exactly. Device enumeration is followed by a separate real capture check.

## 3. Try the microphone CLI

Grant microphone access to the terminal or application running Python if macOS prompts. Use `--device INDEX` if you need to select a particular input. Type `YES` when prompted for consent. The second person should claim the same profile during the impostor attempt.

```bash
./.venv-macos/bin/python -m outputs.phase11.microphone enroll mic01 "Demo Participant"
./.venv-macos/bin/python -m outputs.phase11.microphone verify mic01 --session MAC01 --participant P01 --expected genuine --language en --condition fresh-phrase
./.venv-macos/bin/python -m outputs.phase11.microphone verify mic01 --session MAC01 --participant P01 --expected genuine --language vi --condition fresh-phrase
./.venv-macos/bin/python -m outputs.phase11.microphone verify mic01 --session MAC01 --participant P02 --expected impostor --language en --condition other-speaker
./.venv-macos/bin/python -m outputs.phase11.microphone verify mic01 --session MAC01 --participant P01 --expected invalid --language none --condition silence
./.venv-macos/bin/python -m outputs.phase11.microphone delete mic01
```

The CLI captures four seconds per attempt. Profiles store only extracted features and associated profile metadata locally. Verification appends to a new local `outputs/phase11/microphone_trials.csv` in this copy, including failed and unscored attempts. The shipped microphone CSV is a blank template. These tests use the inference bundle and require neither LibriSpeech nor training. Changes to the Facial Attendance environment are unnecessary.

## Verification status

The ZIP was extracted and tested on Windows with the pinned Python 3.12.10 environment. All macOS dependencies were resolved offline against the bundled wheelhouse using macOS ARM64 and CPython 3.13 tags. Native Apple Silicon runtime and microphone tests must still be run on the destination Mac.
