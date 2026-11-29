# Webcam attendance: run and review

Register consenting participants in Developer Mode, then use **Check attendance** in Standard Mode to verify one live person and save their arrival time. **Today’s check-ins** persists after restart; repeated checks on the same local calendar day show the original arrival time. This guide covers the current daily workflow, its verification rules and local diagnostics. Historical replay results do not establish current webcam accuracy.

## Launch

From the repository root, activate the Python 3.13 environment in [setup](setup.md). A graphical desktop, Tk and camera access are required. The Face, Emotion, liveness and YuNet files are bundled; no training dataset or model download is needed. These commands use CPU and keep profiles, attendance and runtime traces in separate databases.

### Windows PowerShell

```powershell
$env:PYTHONPATH = "src"
python -m facial_attendance.ui.webcam_app `
  --local-workspace --attendance `
  --camera 0 --detector yunet `
  --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt `
  --emotion-checkpoint artifacts/models/emotion/best.pt `
  --local-profile-db artifacts/local-recognition/profiles-box.sqlite3 `
  --attendance-db artifacts/attendance/check-ins.sqlite3 `
  --opencv-threads 1
```

### Linux / macOS

```sh
PYTHONPATH=src python -m facial_attendance.ui.webcam_app \
  --local-workspace --attendance \
  --camera 0 --detector yunet \
  --face-checkpoint artifacts/models/recognition/face-recognition-resnet18.pt \
  --emotion-checkpoint artifacts/models/emotion/best.pt \
  --local-profile-db artifacts/local-recognition/profiles-box.sqlite3 \
  --attendance-db artifacts/attendance/check-ins.sqlite3 \
  --opencv-threads 1
```

Keep `--local-profile-db` pointed at your registered profiles: a new empty file does not copy registrations. `--attendance-db` independently selects the daily check-in database. Earlier square-crop profiles are incompatible with the current tight-box recognition; use a fresh profile database and register again.

Do not add `--attendance-verification-test`, `--attendance-auto-retry-test` or `--attendance-auto-record-test` for daily check-in. Those flags select the separate historical session-testing workflow described [below](#historical-test-modes).

## Reviewer walkthrough

1. **Register:** Open Developer Mode and show one unregistered live participant. Wait for a fresh live/Unknown result to enable **Register new person**, enter their name and capture the five guided poses. Each reference must pass its own liveness and pose checks. Select **Save profile**.
2. **Recognize:** Return to Standard Mode. Check the registered name, liveness and Sad/Happy/Neutral display. An unknown person must not receive an enrolled identity.
3. **Check in:** Select **Check attendance** and keep one registered live face in view until verification finishes. Success adds the name and arrival time to **Today’s check-ins**. The informational preview alone never writes attendance.
4. **Check persistence and duplicates:** Verify the same person again; the list must retain one row and the original time. Restart the app with the same databases and confirm the saved list reloads. A new local calendar day permits a new record.
5. **Check rejection and recovery:** Try an unknown participant, consented print/screen attacks, face loss, replacement and multiple faces. Unknown, spoof or uncertain verification must stop without a write. Use **Try again** for fresh verification or **Cancel check-in** to stop an attempt; restarting the camera is unnecessary. A wrong-person record is a failed check even if the UI reports success.
6. **Inspect:** In Developer Mode, **Review details** shows scores, batch status and device information; **Technical details** provides diagnostics. **Pause updates** freezes diagnostics only. **Export snapshot** uses an allowlist for sharing; **Copy JSON** can contain identity metadata.

For a fresh demo, select **Clear local profiles** in Developer Mode and confirm deletion. This removes all local profiles and all dates of records in the configured daily check-in database, clears the receipt and refreshes the list. Register again before checking in. Runtime traces and the historical session database remain intact.

## How verification works

### Preview and registration

Liveness uses the median of exactly 45 new valid inference completions from one continuous subject, with threshold 0.46483826637268066. Batches do not overlap. The completed display lasts up to 3.5 seconds; face loss/change, stale evidence or invalid results can clear it sooner. A held result never authorizes a new capture.

Recognition uses tight detector boxes. Naming requires cosine score ≥ 0.69 and a lead of at least 0.10 over competing profiles; with only one profile, the comparison baseline is the selected pair threshold, 0.4619967254593038. Pair verification, gallery naming and registration entry have distinct rules; see [recognition configuration](../configs/recognition.toml). The confirmed recognition card, name overlay and profile message share a display held for up to 2.5 seconds. Raw completions do not extend that deadline; freshness, face continuity and camera/action changes can clear it sooner.

Registration entry requires confirmed Unknown identity and fresh live evidence. During registration, identity stays Unknown until Save/Cancel; gallery matching, cross-reference identity similarity and duplicate-face matching do not run. The same 45-result liveness presentation and normal Emotion preview remain active, while each selected reference independently passes liveness and pose checks. Five accepted references form one averaged template. **Retry**, face changes and verification errors reset the attempt. The intentional Unknown result retains the loaded Face model provenance.

Camera preview runs independently of inference. Inference takes fresh frames without a backlog; after two seconds without a face, detection polls at most five times per second. Emotion is sampled every three seconds and never determines attendance eligibility.

### Attendance authorization

A check-in uses only captures acquired after the button press. It requires at least five consecutive live samples spanning one second, with gaps ≤ 0.5 seconds, plus a fresh median live decision and recognition from the exact capture that passes the temporal gate. Unknown identities, multiple faces and mismatched or stale results cannot carry authorization forward. A write succeeds only after the database transaction completes.

### Face size and lighting

The current [webcam liveness implementation](../src/facial_attendance/ui/liveness_preview.py) defaults to a minimum face area of **0.0875 of the source frame** (128 × 210 at 640 × 480). Equality is accepted. Smaller crops return uncertain with **Move face closer**, produce no spoof score and reset the attendance streak. While the same face remains continuously detected, they preserve the pending count of valid median samples; face loss/change, camera discontinuity and other invalid results discard the batch.

Append `--minimum-face-area-fraction 0.10` to use 10% of frame area, or `--minimum-face-area-fraction 0` to disable the filter, then restart the app. An explicit launch value overrides the default; the effective value is recorded in trace session metadata. **Move face closer** persists during the next inference and clears on an acceptable-size result, face loss or stale evidence. The standalone adapter and historical camera evaluator retain their original input policy.

This is a personal trial boundary, not a validated population threshold or physical distance measurement. The earlier trial setting of 0.13015625 came from a 168 × 238 face in a 640 × 480 frame, captured on 29 November 2026 at 12:08:12 UTC+07:00 (capture ID `94c5da753b874b7eb4de586440a400d9`, trace inference event 73567). It is not the current source default.

Area normalization handles proportional resizing, not different camera fields of view. Diagnostics measure image geometry and brightness/contrast/blur, not distance or ambient lux. Observed errors near 30 cm, 65 cm and in dim light require paired, timestamped live/print/screen testing. They do not establish automatic closer/further/lighting rejection rules beyond the configured face-size filter.

## Where records are stored

The launch examples use these generated locations under [artifacts](../artifacts/):

| Data | File | Purpose |
| --- | --- | --- |
| Profiles | **local-recognition/profiles-box.sqlite3** | Registered names and recognition references |
| Daily attendance | **attendance/check-ins.sqlite3** | Persistent arrivals; also the default daily file |
| Runtime trace | **diagnostics/runtime.sqlite3** | Observational events, separate from verification data |

The previous session-based **attendance.sqlite3** is neither migrated nor erased. Unsupported or unrelated databases are refused rather than overwritten.

The `check_ins` table contains `id`, `person_id`, `person_name`, `checked_in_at` (UTC) and `check_in_date` (the computer’s local date). SQLite enforces one row per `(person_id, check_in_date)` within a transaction. The UI displays arrival times in the computer’s local timezone and reloads today’s records after restart. This feature records arrivals only; it does not calculate working hours.

```sql
SELECT person_name, checked_in_at, check_in_date
FROM check_ins
ORDER BY checked_in_at DESC;
```

## Runtime trace and diagnosis

Local workspace launches persist a separate trace by default. Use `--runtime-trace-db PATH` to change its location or `--no-runtime-trace` to disable it. **Review details → Technical details** shows the session ID, path, written/queued/dropped counts and writer error. Privacy-safe exports retain the session ID and counters, excluding the path and error text.

The versioned schema has `trace_sessions` and `trace_events`. It stores no images or embeddings; recognition subjects use session-specific hashes without names or stored profile IDs.

| Trace content | Recorded information |
| --- | --- |
| Session | UTC start/end, Python/package versions, source fingerprints, model release, device/precision, sampling limits and recognition settings |
| Capture and inference | Camera generation/sequence, capture token/time/age, registration attempt, detection and inference latency, spoof score/threshold, recognition score/acceptance and Emotion sampling |
| Quality and pose | Crop geometry, bounded 224 × 224 diagnostic-crop statistics, brightness/contrast/sharpness and dark/bright fractions; observational pose ratios, required/neutral pose and accepted-reference count |
| Decisions | Preview transitions, source capture tokens for completed medians, temporal-gate count/duration and attendance transitions |
| Daily check-in | Started/cancelled/failure/write outcomes, attempt ID and saved record ID when available; running-attempt inference events share the attempt ID and original capture token |

Observational pose is attached only when detection and scoring use the identical frame and box; capture attempts retain their own pose validation. Compare events from the same capture to distinguish model rejection from pose or freshness failures.

A bounded background writer batches inserts without blocking the UI on SQLite transactions. Queue saturation increases the dropped count; write errors appear in diagnostics and stderr as `RUNTIME_TRACE_ERROR`. A successful shutdown flush records the end time. Missing end times or dropped events mean the trace may be incomplete. History remains local until its owner removes it and never authorizes app actions.

From the repository root, with the project environment active, read events while the app remains open:

```sh
PYTHONPATH=src python -m facial_attendance.ui.runtime_trace --limit 30
PYTHONPATH=src python -m facial_attendance.ui.runtime_trace --session SESSION_ID --sequence FRAME_SEQUENCE
PYTHONPATH=src python -m facial_attendance.ui.runtime_trace --session SESSION_ID --attempt ATTEMPT_ID
```

Use `--db PATH` for another file and `--kind inference`, `capture_pose` or `preview` to filter. The [reader](../src/facial_attendance/ui/runtime_trace.py) opens SQLite read-only.

## Verification and evidence limits

Recorded macOS checks covered five-reference registration, matching and SQLite writes; that historical suite passed 538 tests with one optional skip. Historical replay rejected all eight screen clips in a 17-clip set but also recorded wrong-person attendance. A paired crop replay recorded 6/15 known attempts with tight boxes, 1/15 stranger attempts and 0/48 screen attempts. These results belong to those runs and do not measure the current webcam workflow. [Later source verification](../evidence/README.md#source-verification--29-november-2026) records its revision, results and platform limits separately.

Comprehensive physical testing of the latest workflow, Windows/Linux webcam checks and independent acceptance remain unverified. Use separate enrollment/test captures, several participants and lighting conditions, and physical print/screen attacks. Model metrics and replay outcomes do not establish real-world attendance accuracy.

Selected performance evidence includes the [YuNet CPU/CUDA benchmark](../evidence/SYS-05/2026-11-29/yunet-device-benchmark.json), [liveness preview benchmark](../evidence/SYS-05/2026-11-29/liveness-preview-benchmark.json) and [saved-score streak analysis](../evidence/SYS-05/2026-11-29/camera-prediction-streaks.json). These do not measure physical webcam FPS or independently annotated frame accuracy.

The streak analysis compares predictions with each recording’s declared live/spoof label. It reports initial, first and longest correct runs, incorrect/unavailable runs and strictly opposite-label runs, with frame indices and timestamps. Dense runs require consecutive decoded frames; uncertain/error/missing predictions break correct runs. Uniform-64 runs count consecutive selected samples across skipped frames. A correct whole-video median does not establish correctness for every frame or shorter batch, and saved scores do not measure webcam inference cadence.

<details>
<summary>Regression and benchmark commands</summary>

Activate the project environment and set `PYTHONPATH=src`. Run behavior tests:

```sh
python -m unittest discover -s tests -t . -v
```

Optional native/model paths on Linux/macOS require a graphical desktop:

```sh
FA_NATIVE_ATTENDANCE_TESTS=1 \
FA_FACE_CHECKPOINT="$PWD/artifacts/models/recognition/face-recognition-resnet18.pt" \
FA_LIVENESS_RELEASE="$PWD/artifacts/models/liveness/liveness-inference.pt" \
FA_LIVENESS_YUNET="$PWD/artifacts/detectors/face_detection_yunet_2023mar.onnx" \
python -m unittest discover -s tests -t . -v
```

Bundled Emotion tests load the final checkpoint directly. `FA_EMOTION_CHECKPOINT` selects a separate legacy checkpoint; `FA_TRIAL_FULL` and `FA_TRIAL_BASELINE` enable the historical two-checkpoint comparison. Report skips with results.

Choose fresh benchmark output paths. GPU commands require CUDA:

```sh
python scripts/evaluation/benchmark_yunet_devices.py --output artifacts/yunet-device-recheck.json
python scripts/benchmark_liveness_preview.py --devices cpu cuda --output artifacts/liveness-preview-recheck.json
python scripts/evaluation/analyze_camera_streaks.py --input PATH_TO_REPLAY_OUTPUT --output artifacts/camera-streaks-recheck.json
```

Use `--devices cpu` for CPU-only liveness timing. The streak input is a saved output directory from [camera replay](../scripts/evaluation/benchmark_camera_inference.py); that evaluator supports `--detector-device cuda`. Run its `--help` for input/output arguments.

</details>

## Historical test modes

These modes are separate from daily check-in and do not redefine its controls or duplicate rule.

- **Session attendance harness:** Add `--attendance-verification-test` with `--attendance` and two distinct profile/attendance files under the generated **attendance-verification-test** directory in [artifacts](../artifacts/). Select **Start session**, then **Record attendance** when enabled. Records are unique per person/session; a new session permits another record. `--attendance-auto-retry-test` retries once after spoof with fresh samples; `--attendance-auto-record-test` records after continuous verification qualifies. Three seconds is a minimum, not a guaranteed completion time.
- **Two-checkpoint liveness comparison:** Pass `--liveness-trial-checkpoint PATH` twice with the original experiment files, retain the Face/Emotion checkpoint options and omit attendance test flags. **Technical details → Model details** shows scores and thresholds. Experimental scores do not authorize registration or attendance. Without `--local-workspace`, comparison test enrollment remains in memory for that app run.
