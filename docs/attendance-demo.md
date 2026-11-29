# Webcam attendance: run and review

Run from the repository root using the Python 3.13 environment in [setup](setup.md). Tk, camera access and a graphical desktop are required. Face, Emotion, AENet-Full and YuNet inference files are [bundled](../README.md#run-the-demo); no training dataset is needed.

## Launch

The commands below start **manual attendance testing** on CPU. Registration and attendance use separate local test databases.

### Windows PowerShell

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m facial_attendance.ui.webcam_app `
  --local-workspace --attendance --attendance-verification-test `
  --camera 0 --detector yunet `
  --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt `
  --emotion-checkpoint artifacts/models/emotion/best.pt `
  --local-profile-db artifacts/attendance-verification-test/demo-box/profiles.sqlite3 `
  --attendance-db artifacts/attendance-verification-test/demo-box/attendance.sqlite3 `
  --opencv-threads 1
```

### Linux / macOS

```sh
PYTHONPATH=src .venv/bin/python -m facial_attendance.ui.webcam_app \
  --local-workspace --attendance --attendance-verification-test \
  --camera 0 --detector yunet \
  --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt \
  --emotion-checkpoint artifacts/models/emotion/best.pt \
  --local-profile-db artifacts/attendance-verification-test/demo-box/profiles.sqlite3 \
  --attendance-db artifacts/attendance-verification-test/demo-box/attendance.sqlite3 \
  --opencv-threads 1
```

### Run options

Modify the launch command above; append options to the same command before running it.

| Mode or option | Change |
| --- | --- |
| Automatic recording | Add `--attendance-auto-record-test`. Records after at least three seconds of continuous qualifying verification. |
| One automatic retry after spoof | Add `--attendance-auto-retry-test`; another spoof requires **Retry verification**. Can be combined with automatic recording. |
| Preview and registration only | Remove `--attendance`, `--attendance-verification-test` and `--attendance-db PATH`; omit both automatic attendance flags. Keep `--local-workspace` and the profile database. |
| Attendance controls without recording | Remove `--attendance-verification-test` and both automatic flags; retain `--attendance`. Controls alone cannot authorize writes. |
| Another camera | Replace `--camera 0` with `--camera INDEX`. |
| Another test gallery/session store | Change both database paths to separate files below `artifacts/attendance-verification-test/`. |
| Model or detector location | Change `--face-checkpoint PATH` / `--emotion-checkpoint PATH`; add `--liveness-checkpoint PATH` or `--yunet-model PATH`. The selected release checksums still apply. |
| GPU liveness / detection | Add `--liveness-device cuda` and/or `--detector-device cuda`; see [CUDA setup](#cpu-and-cuda-execution). |
| Minimum face size | Add `--minimum-face-area-fraction 0.10` for 10% of frame area, or `0` to disable. Default: `0.0875` (8.75% of frame area, equivalent to 128 x 210 pixels in a 640 x 480 frame). Restart after changing it. |
| Console performance counters | Add `--diagnostics`. Developer Mode separately controls the review window. |
| Trace location / disable tracing | Add `--runtime-trace-db PATH` **or** `--no-runtime-trace`. |

Both automatic attendance flags require `--attendance-verification-test`. That mode requires `--attendance`, YuNet, the released liveness model and explicit separate profile/attendance paths under the test directory. It cannot use experimental `--liveness-trial-checkpoint` models.

For the complete CLI, run after activating the environment and setting `PYTHONPATH=src`:

```sh
python -m facial_attendance.ui.webcam_app --help
```

### CPU and CUDA execution

CPU is the default. CUDA requires the [CUDA environment](setup.md); recognition and Emotion remain on CPU. CUDA detection additionally requires:

```sh
python -m pip install -r requirements-detector-cuda.txt
```

Then append `--detector-device cuda --liveness-device cuda` to a launch command. The detector uses ONNX Runtime CUDA with the pinned YuNet weights; unavailable CUDA fails explicitly without CPU fallback. Linux RTX 3050 execution is recorded; native Windows CUDA detection remains unverified, and macOS has no NVIDIA CUDA route.

## Reviewer walkthrough

1. **Register:** In Developer Mode, show one person until a fresh live/Unknown result enables **Register new person**. Select it, enter the consenting participant's name and capture the five guided poses. Each reference must pass its own liveness and pose checks. Select **Save profile**.
2. **Recognize:** Switch to Standard Mode and show one registered person. Check the name, liveness and Sad/Happy/Neutral display. Unknown people must not receive an enrolled identity.
3. **Record:** Select **Start session**. In manual mode, select **Record attendance** when enabled. Automatic mode records once continuous verification qualifies; three seconds is a minimum, not a guaranteed completion time.
4. **Check duplicates:** Reverify the same person in the same session; only one row should remain. A new session permits a new record.
5. **Check rejection and recovery:** Try an unknown participant, consented print/screen attacks, face loss, replacement and multiple faces. Require fresh verification after interruptions. A wrong-person record is a failed check even if the UI reports success.
6. **Inspect:** Developer Mode → **Review details** shows scores, batch status and device information; **Technical details** provides diagnostics. **Pause updates** freezes diagnostics only. **Export snapshot** produces the allowlisted sharing format; **Copy JSON** can contain identity metadata.

## How verification works

- **Liveness preview:** Publishes the median of exactly 45 new valid inference completions from one continuous subject, using threshold `0.46483826637268066`. Batches do not overlap. A completed liveness display lasts up to 3.5 seconds; face loss/change, invalid results or stale evidence can clear it sooner. A previous display never authorizes a new capture.
- **Scheduling:** Camera preview continues independently. Inference consumes fresh frames without a backlog; after two seconds with no face, detection polls at most five times per second. Emotion is sampled every three seconds.
- **Recognition:** Local references and probes use tight detector boxes. Naming requires cosine score ≥ 0.69 and a 0.10 lead over other profiles. The selected pair threshold is `0.4619967254593038`; naming and registration entry follow their separate rules. See [recognition configuration](../configs/recognition.toml).
- **Registration:** Entry requires a confirmed Unknown identity and fresh live evidence. Once registration opens, its identity remains Unknown until Save/Cancel; gallery matching, cross-reference identity similarity and duplicate-face matching are not run in that active workflow. Five individually live, pose-accepted references form one averaged template. Raw liveness and Emotion inference continue; held feedback never admits a reference without selected-frame checks. **Retry**, face changes and verification errors reset the attempt. Earlier square-crop profiles are incompatible: use a fresh database and register again.
- **Attendance:** Requires at least five consecutive live samples spanning one second, gaps ≤ 0.5 seconds, and a fresh median live decision plus recognition from the exact gate-passing capture. Unknown identities, mismatched/stale results and multiple faces cannot carry authorization forward. Emotion never determines attendance eligibility.
- **Face size:** Smaller-than-default crops return uncertain with **Move face closer**, produce no spoof score and reset the attendance streak. The default is a user-selected trial boundary, not a calibrated physical distance or population threshold. Brightness and blur diagnostics do not establish lighting rejection rules.

The recognition card, overlay and profile message share a confirmed display held for up to 2.5 seconds; new raw completions do not extend its deadline. Freshness, face continuity and camera/action changes can clear it sooner. Registration rechecks entry eligibility, and attendance still requires exact-capture evidence.

## Where records are stored

The launch examples write `profiles.sqlite3` and `attendance.sqlite3` under `artifacts/attendance-verification-test/demo-box/`. SQLite permits one attendance row per person per session; success is displayed after the transaction completes. Profiles, attendance records and diagnostic exports remain local.

Check counts in the attendance database without printing names:

```sql
SELECT session_id, COUNT(*) AS records
FROM attendance
GROUP BY session_id;
```

## Runtime trace and diagnosis

Local workspaces enable a separate `runtime.sqlite3` trace under the generated diagnostics directory in `artifacts/`. It records model/source versions, capture IDs, scores, timing, pose and verification transitions, without images or embeddings. Queue drops, writer errors or an absent session-end entry can indicate incomplete traces. The trace is diagnostic data, not attendance authorization.

With the environment activated and `PYTHONPATH=src`, inspect it read-only:

```sh
python -m facial_attendance.ui.runtime_trace --limit 30
python -m facial_attendance.ui.runtime_trace --session SESSION_ID --sequence FRAME_SEQUENCE
python -m facial_attendance.ui.runtime_trace --session SESSION_ID --attempt ATTEMPT_ID
```

Use `--db PATH` for another trace and `--kind inference`, `capture_pose` or `preview` to filter. Compare events from the same capture when distinguishing model rejection from pose or freshness failures. [Trace implementation](../src/facial_attendance/ui/runtime_trace.py).

## Verification

Recorded macOS checks include five-reference registration, matching and SQLite writes. Historical replay rejected all eight screen clips in a 17-clip set but also produced wrong-person attendance. A paired crop replay recorded 6/15 known attempts with tight boxes, 1/15 stranger attempts and 0/48 screen attempts; these are attributed historical runs, not current webcam error rates. The historical macOS suite passed 538 tests with one optional skip. [Later source verification](../evidence/README.md#source-verification--29-november-2026) records its own revision and platform limits.

Comprehensive physical testing of the latest workflow, Windows/Linux webcam checks and independent acceptance remain pending. Model metrics and replay outcomes do not establish real-world attendance accuracy. Use separate enrollment/test captures, several participants and lighting conditions, and physical print/screen attempts.

Selected performance evidence: [YuNet CPU/CUDA benchmark](../evidence/SYS-05/2026-11-29/yunet-device-benchmark.json), [liveness preview benchmark](../evidence/SYS-05/2026-11-29/liveness-preview-benchmark.json) and [saved-score streak analysis](../evidence/SYS-05/2026-11-29/camera-prediction-streaks.json). These measurements are not physical webcam FPS or independently annotated frame accuracy.

<details>
<summary>Regression and benchmark commands</summary>

Activate the project environment and set `PYTHONPATH=src`. Standard behavior tests:

```sh
python -m unittest discover -s tests -t . -v
```

Optional native/model paths on Linux/macOS with a graphical desktop:

```sh
FA_NATIVE_ATTENDANCE_TESTS=1 \
FA_FACE_CHECKPOINT="$PWD/artifacts/models/recognition/face-recognition-resnet18.pt" \
FA_LIVENESS_RELEASE="$PWD/artifacts/models/liveness/liveness-inference.pt" \
FA_LIVENESS_YUNET="$PWD/artifacts/detectors/face_detection_yunet_2023mar.onnx" \
python -m unittest discover -s tests -t . -v
```

Bundled Emotion tests load the final checkpoint directly. `FA_EMOTION_CHECKPOINT` selects a separate legacy checkpoint; `FA_TRIAL_FULL` and `FA_TRIAL_BASELINE` enable the historical two-checkpoint comparison. Report skips with results.

Use new output paths for benchmarks; the GPU commands require CUDA:

```sh
python scripts/evaluation/benchmark_yunet_devices.py --output artifacts/yunet-device-recheck.json
python scripts/benchmark_liveness_preview.py --devices cpu cuda --output artifacts/liveness-preview-recheck.json
python scripts/evaluation/analyze_camera_streaks.py --input PATH_TO_REPLAY_OUTPUT --output artifacts/camera-streaks-recheck.json
```

Use `--devices cpu` for CPU-only liveness timing. [Camera replay](../scripts/evaluation/benchmark_camera_inference.py) supports `--detector-device cuda`; run its `--help` for input/output arguments.

</details>

## Historical checkpoint comparison

For read-only experimental scoring, use the preview-only command variant and pass `--liveness-trial-checkpoint PATH` once per original experiment checkpoint. Omit attendance flags and any `--liveness-checkpoint` override. Scores appear in Developer Mode → **Technical details → Model details** and cannot authorize registration or attendance. This mode does not replace the released AENet-Full workflow.
