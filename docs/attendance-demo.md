# Webcam attendance: run and review

Standard Mode records who checked in and when. Select **Check attendance** to start fresh identity/liveness verification; a successful transaction adds the name and arrival time to **Today’s check-ins**. Historical replay findings below are attributed to those runs and do not establish current webcam error rates.

## Launch

The commands below start **manual attendance testing** on CPU. Registration and attendance use separate local test databases.

### Windows PowerShell

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m facial_attendance.ui.webcam_app `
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

Use `--attendance` for daily check-in without test flags. Keep `--local-profile-db` pointed at the database containing your registered profiles; selecting a new empty profile file does not copy existing registrations. `--attendance-db` selects the new daily database independently. The default daily file is **check-ins.sqlite3** under the generated attendance directory of [artifacts](../artifacts/). Do not pass the three `--attendance-…-test` flags for this flow: they retain the separate historical test harness.

A check-in attempt uses only captures acquired after the button press. **Cancel check-in** cancels that attempt. Unknown, spoof or uncertain verification stops without a write and offers **Try again**; restarting the camera is unnecessary. The large informational preview result alone never writes attendance.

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

Daily check-in uses a new database, separate from profiles and runtime traces. The launch examples use **profiles-box.sqlite3** in the generated local-recognition directory and **check-ins.sqlite3** in the generated attendance directory of [artifacts](../artifacts/). Existing registration paths can be supplied explicitly. The previous **attendance.sqlite3** session database is neither migrated nor erased; an incompatible file is refused.

For a fresh demo, select **Clear local profiles** in Developer Mode and confirm deletion. This deletes all local profiles and all records across all dates in the configured daily check-in database, clears the displayed receipt and refreshes the arrivals list. Register again to check in on the same day. Runtime logs and the historical session database remain intact.

The `check_ins` table contains `id`, `person_id`, `person_name`, `checked_in_at` (UTC) and `check_in_date` (the computer’s local calendar date). SQLite enforces one row per `(person_id, check_in_date)` in a transaction. The UI displays arrival times in the computer’s local timezone and reloads today’s saved rows, including after restart. Repeated verification returns the original time. This feature records arrivals only; it does not calculate working hours.

```sql
SELECT person_name, checked_in_at, check_in_date
FROM check_ins
ORDER BY checked_in_at DESC;
```

## Runtime trace and diagnosis

Local workspace launches record a separate SQLite runtime trace in a generated diagnostics subdirectory of [artifacts](../artifacts/), using **runtime.sqlite3**. Profiles retain their existing format; daily check-ins use the new separate database described above. Use `--runtime-trace-db PATH` to choose another trace file, or `--no-runtime-trace` to disable persistence. Unsupported or unrelated databases are refused rather than migrated or overwritten. **Review details → Technical details** shows the trace session ID, path, written/queued/dropped counts and writer error; privacy-safe exports include the session ID and counters, excluding the path and error text.

The versioned trace schema has `trace_sessions` and `trace_events`. Sessions retain UTC start/end times, Python/package versions, source fingerprints, model release and device/precision, sampling limits and recognition settings. Events link a camera generation/sequence to its capture ID and registration attempt. They retain raw spoof scores and threshold, observational pose ratios, neutral/required pose, accepted-reference count, detection, liveness and total inference latency, whether Emotion was sampled, capture time/age, crop geometry, aggregate brightness/contrast/sharpness on a bounded 224 × 224 diagnostic crop, preview transitions, the source capture tokens for each completed median decision, and attendance state transitions. Recognition subjects use a session-specific hash, without names or stored profile IDs. The trace stores no images or embeddings. Capture attempts retain their own pose validation; observational pose is attached only when detection and scoring use the identical frame and box.

A bounded background writer batches inserts; the UI does not wait for SQLite transactions. Queue saturation increments the dropped count, and write errors appear in diagnostics and stderr as `RUNTIME_TRACE_ERROR`. A shutdown flush records the session end when it succeeds. An absent end time or nonzero dropped count means the trace may be incomplete. Trace history is retained locally until the owner chooses to remove it; it is never used as verification evidence by the app.

From the repository root, use the prepared Python 3.13 environment to inspect recent events. The reader opens SQLite in read-only mode and can run while the app remains open:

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

For the earlier two-checkpoint liveness comparison, pass `--liveness-trial-checkpoint PATH` twice with the original experiment files. Keep the Face and Emotion checkpoint options and omit the Attendance test flags. Developer Mode's **Technical details → Model details** shows the comparison scores and thresholds. The experimental scores do not authorize registration or attendance. Without `--local-workspace`, test enrollment in this comparison stays in memory for the running app.


### Distance and lighting guidance limits

Current diagnostics record source resolution, face dimensions and frame-area fraction, edge contact, and image brightness/contrast/blur and dark/bright fractions. They do not measure physical distance or ambient lux. Observed errors near 30 cm, near 65 cm and under dim illumination identify conditions needing paired, timestamped live/print/screen observations; they do not establish size or illumination rejection thresholds. The app therefore does not automatically issue closer/further/lighting instructions or convert a prediction to uncertain from uncalibrated distance or lighting cutoffs. Detection, model error, presentation state and temporal-gate evidence remain separately traceable.


### Consecutive camera predictions

The [per-trial streak analysis](../reports/sys05/2026-11-29/camera-prediction-streaks.json) counts predictions against each recording’s declared live/spoof label. It reports initial, first and longest correct runs, incorrect/unavailable runs, and strictly opposite-label runs, including frame indices and timestamps. Dense runs require consecutive decoded frames; uncertain/error/missing predictions break correct runs. Uniform-64 runs instead count consecutive selected samples across skipped camera frames. These are saved-score diagnostics, not independently verified frame-level annotations or measured webcam inference cadence. A correct whole-video median does not establish that every frame or shorter batch was correct.

Reproduce the analysis from a saved output directory of the [camera replay](../scripts/evaluation/benchmark_camera_inference.py), choosing a fresh output file:

```sh
.venv/bin/python scripts/evaluation/analyze_camera_streaks.py --input /path/to/replay-output --output /tmp/camera-prediction-streaks.json
```


### User-selected minimum face size

The local webcam trial rejects detected crops smaller than 0.13015625 of the source-frame area, before AENet scoring. This boundary comes from the final capture of the scan completed on 2026-11-29 at 12:08:12 UTC+07:00: source 640 × 480, face 168 × 238, capture ID `94c5da753b874b7eb4de586440a400d9`, trace inference event 73567. Equality is accepted. Smaller crops return uncertain with **Move face closer** and reset the attendance live streak. They contribute no score and preserve the pending count of valid median samples while the same face remains continuously detected. Face loss/change, camera discontinuity and other invalid inference results still discard the batch. Source-area normalization preserves the boundary under proportional resizing, but does not calibrate physical distance or different camera fields of view. This is the user-selected personal trial boundary, not a validated population threshold. The standalone adapter and historical camera evaluator retain their original input policy.


To test another minimum face area, append `--minimum-face-area-fraction 0.10` to the webcam launch command (10% of frame area), or use `--minimum-face-area-fraction 0` to disable this filter. Restart the app after changing the launch argument. The effective value is recorded in runtime session metadata; changing a constructor default does not override an explicit launch value. The default is 0.13015625. **Move face closer** remains visible while the next frame is processed and clears on a fresh acceptable-size result, face loss or stale evidence.


During active registration, the card, overlay and summary use the same fixed-45 median and result-hold presentation as Standard Mode, including live, spoof, uncertain and Checking/Collecting frames. There is no separate raw-frame registration display scheduler. Emotion inference and its normal expression preview remain active. The intentional Unknown completion carries the loaded Face model provenance so the controller accepts it without running gallery recognition. Capture admission still checks the selected image’s own liveness and pose independently of any held label.


### Readable recognition results

The local workspace holds an already-confirmed recognition display for up to 2.5 seconds from publication while background inference continues. New completions do not extend that deadline; a newly confirmed decision may replace it after the hold. Existing preview/detection freshness, single-face appearance/geometry continuity, camera generation and action boundaries still clear the display. The recognition card, name overlay and Local profiles message use the same presentation result rather than switching back to a raw per-frame name. This informational hold does not alter cosine scores, matching thresholds, registration eligibility or attendance capture verification. Active registration retains its separate Unknown/liveness presentation.


### Check-in trace events

`check_in` events retain started/cancelled/failure/write outcomes, attempt ID and the saved record ID when available. During a running daily attempt, inference events carry the same attempt ID and original capture token, recognition score/acceptance, spoof score/threshold and quality measurements. Existing `temporal_gate`, preview and attendance events retain the gate count/duration, median evidence and decision context. The trace remains observational and separate from the five-field check-in table. Database writes are considered successful only after the service transaction completes.
