# Webcam and Attendance demo

Standard Mode records who checked in and when. Select **Check attendance** to start fresh identity/liveness verification; a successful transaction adds the name and arrival time to **Today’s check-ins**. Historical replay findings below are attributed to those runs and do not establish current webcam error rates.

## Launch

Use Python 3.13.x and a working Tk installation. Install or reuse an environment from [runtime setup](setup.md), then verify the bundled [model files](../README.md#run-the-demo). Run the [Linux/macOS launch command](../README.md#run-the-demo) from the repository root.

For a Windows review, use the equivalent PowerShell command below and the Windows CPU environment from the setup guide. The current version has not been verified end to end with a physical Windows webcam.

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

Select the camera with `--camera INDEX`. For a different checkpoint location, pass `--liveness-checkpoint PATH` or `--yunet-model PATH` explicitly. The demo uses the selected AENet-Full epoch 18 release and YuNet. An existing compatible Python environment can replace the example interpreter.

Use `--attendance` for daily check-in without test flags. Keep `--local-profile-db` pointed at the database containing your registered profiles; selecting a new empty profile file does not copy existing registrations. `--attendance-db` selects the new daily database independently. The default daily file is **check-ins.sqlite3** under the generated attendance directory of [artifacts](../artifacts/). Do not pass the three `--attendance-…-test` flags for this flow: they retain the separate historical test harness.

A check-in attempt uses only captures acquired after the button press. **Cancel check-in** cancels that attempt. Unknown, spoof or uncertain verification stops without a write and offers **Try again**; restarting the camera is unnecessary. The large informational preview result alone never writes attendance.

## Reviewer walkthrough

Registration belongs to **Developer Mode** by the team's role design. **Standard Mode** serves recognition and attendance; the placement of registration controls is intentional project scope.

| Check | What to do | What to look for |
| --- | --- | --- |
| Register a consenting person | Open **Developer Mode**, dismiss **Review details** if it covers the main window, and select **Register new person**. Show exactly one unregistered face, enter a name, and confirm consent. Follow the five poses and select **Save profile**. | **Registration saved** and the name appears on a subsequent preview match. Each retained reference passed its own liveness check. |
| Show preview and review | Switch to **Standard Mode**. Return to **Developer Mode** and open **Review details**. | The main view shows the name, fresh liveness preview, and expression. The review window shows score, threshold, raw liveness sample, completed-batch time and count, and attendance mode. **Technical details** opens the optional diagnostic views. |
| Record an enrolled person | Select **Check attendance** and keep one enrolled person in frame until verification finishes. | The name and confirmed check-in time appear above **Today’s check-ins**. No second Record button is required. |
| Check duplicate prevention | Check in again, then restart the app and repeat on the same day. | One row remains and the original check-in time is shown. A new local calendar day permits a new check-in. |
| Check rejection | Select Check attendance for an unknown person, an authorized phone-screen replay, or an authorized printed photo. Leave the frame before changing inputs. | No record is expected for these cases. Treat a record for the wrong person as a failed check even if the app reports success. |
| Check interruption | Leave the frame, add another face, or change the person while the test is waiting to record. | The app discards the previous verification. The next successful record requires a fresh attempt. |

**Pause updates** only freezes diagnostics. **Export snapshot** produces an allowlisted JSON report. **Copy JSON** in Technical details copies the current technical tab and can include identity metadata. Use the export for sharing review evidence.

## How verification works

- **Preview.** This trial uses fixed, non-overlapping batches of exactly 45 new, completed, valid single-face inference results from one continuous subject. Only the 45th valid result publishes the batch median against the unchanged threshold `0.46483826637268066`; early stopping is disabled. Completed scores are cleared before the next batch, so individual completions do not continuously change the label. The large card result and overlay retain each completed decision for 2.5 seconds from inference completion while the next batch collects in the background. Once that deadline passes, an incomplete next batch shows Checking/Collecting frames. Fresh samples do not extend the display deadline; face loss/change, uncertain/error or stale evidence can invalidate the result earlier. The card shows the completed label and timestamp separately as Last completed while its current status shows collection progress. This history cannot authorize a newer capture. The display timer never pauses inference or extends attendance permission. An uncertain model result shows **uncertain** and resets collection. Missing/error results, camera or subject changes, and gaps beyond 0.8 seconds invalidate the batch and displayed decision. Original **Collecting frames**, **Scoring error**, live/spoof/uncertain labels remain. The face badge and card show the same result, and the centered badge uses the face-box width for names and statuses alike.

  Webcam batches count valid inference completions as they arrive, not decoded camera frames or samples uniformly spread across a whole recording. The 45-result setting is an interactive trial, not an established accuracy or latency guarantee. The earlier 28–52 early-stop counts remain historical finite-video analysis.
- **Sampling and load.** Camera preview remains independent of inference. The released-model route takes the latest frame when both detector and inference slots are free, after rendering the previous completion once. While a face is present it has no additional sampling timer, no pending backlog and no dispatch of duplicate camera frames. After two seconds of continuously valid no-face detections, the released YuNet route polls at most five times per second; camera capture and preview continue. Any detected face immediately clears idle mode, and the current frame can proceed to inference. Camera failure/restart resets idle evidence. Scheduler traces identify idle polling and the no-face duration. The GUI event loop and actual worker completion control the cadence. Scheduler events record actual dispatch gaps; diagnostics retain worker latency and GUI event-loop delay. The legacy simulated route retains its 0.4-second interval. Faster dispatch alone does not establish faster physical webcam performance or better classification accuracy.
- **Recognition crop.** The local webcam workspace resizes the tight YuNet box for both reference and probe embeddings. Liveness and Emotion receive the original detector crop through their existing adapters. The recognition sandbox and read-only JSON gallery keep the square crop associated with their existing templates.
- **Naming a face.** The preview and Attendance name the best-matching profile only if its cosine score reaches 0.69 (`min_score` in the [decision configuration](../configs/recognition.toml)) and beats every other profile by 0.10 (`margin`). Otherwise the result is unknown. The FAC threshold `0.4619967254593038` was chosen for comparing one pair of faces; against a whole class an unregistered person gets one chance per profile, so it alone named most unregistered people in an LFW test (see the config notes). The naming rule governs preview and attendance; persistent registration performs no gallery matching once its Unknown/live entry check has passed.
- **Registration.** A fresh single-face frame enables **Capture reference** without waiting for the median batch result. The five poses cover center, slight left and right, and gentle chin raises/lowers. Every retained photo must independently pass the unchanged liveness threshold and match its pose on the selected frame. The frontal photo supplies the neutral reference; vertical movement needs a ratio change of 0.04 from neutral rather than the earlier 0.08. These are landmark ratios, not rotation angles. Wrong pose, missing landmarks, uncertain and spoof results reject only that photo; earlier accepted references stay available for a fresh capture. The same rejected frame cannot be reclassified or reused. **Retry** explicitly discards all references and resets neutral; face loss/change and verification errors also reset the attempt. Direction uses [YuNet’s five landmarks](https://docs.opencv.org/4.13.0/df/d20/classcv_1_1FaceDetectorYN.html) and does not supply the liveness decision. The gallery stores one averaged template. Register new person is enabled after a fresh model-recognized Unknown/live result in Developer Mode. The button uses the same confirmed Unknown identity as the recognition display, rather than alternating raw match labels. Eligibility survives worker handoffs within the existing capture freshness limit; a confirmed Known display, fresh non-live result, face loss, multiple faces, camera generation change or expiry revokes it. The click rechecks eligibility; held recognition text alone never opens registration without fresh live evidence. Once opened, the registration identity remains Unknown until Save/Cancel. Gallery recognition, cross-reference identity similarity and duplicate-face checks do not run in this active workflow; live/spoof, single-face continuity, source freshness and pose checks still govern the selected captures. Face embeddings are still extracted from accepted reference images to create the template required for subsequent recognition. The existing sandbox keeps its independent identity-verification rules.
- **Attendance.** A button press begins one fresh attempt. The unchanged temporal gate consumes raw predictions while the same frames contribute to the fixed 45-result median. At least five consecutive live observations spanning one second, gaps no greater than 0.5 seconds, a live median completed on the current capture and a valid recognition result for that exact capture are required. Accepted recognition must carry the current attempt/action/capture/face context. A retained name or held live label cannot authorize a write. Daily check-in records automatically when these conditions meet; it adds no extra three-second wait. Emotion remains informational.
- **Failure and retry.** Unknown, spoof, uncertain and verification errors stop the attempt without recording presence. Try again discards previous evidence and begins a fresh attempt. No face/multiple faces display guidance while the attempt waits. SQLite failure does not show a success receipt. Cancel stops the attempt. The historical isolated test flags keep their separate session/retry/three-second policies.


Registration and Attendance message areas reserve space for their current message families using native Tk wrapping at the inspector's actual width. Reservation is recalculated on resize and gallery changes, including the registered display names. Status text can wrap without moving the registration button or clipping the instructions.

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
PYTHONPATH=src .venv/bin/python -m facial_attendance.ui.runtime_trace --limit 30
PYTHONPATH=src .venv/bin/python -m facial_attendance.ui.runtime_trace --session SESSION_ID --sequence FRAME_SEQUENCE
PYTHONPATH=src .venv/bin/python -m facial_attendance.ui.runtime_trace --session SESSION_ID --attempt ATTEMPT_ID
```

Use `--db PATH` for a custom trace and `--kind inference`, `--kind capture_pose` or `--kind preview` to narrow the output. On Windows, use `.venv\Scripts\python.exe` and set `PYTHONPATH=src` in the active shell. Session and attempt IDs come from the query output. To compare the model score with the registration decision for the same capture, run this SQL against the trace database, binding `:session_id` to the observed session:

```sql
SELECT i.sequence, i.score, i.threshold, i.inference_ms, i.capture_age_ms,
       p.attempt_id, p.reason, p.pose_y, p.neutral_y, p.expected_y,
       p.accepted_count
FROM trace_events AS i
JOIN trace_events AS p
  ON p.session_id = i.session_id AND p.capture_id = i.capture_id
WHERE i.session_id = :session_id
  AND i.kind = 'inference'
  AND p.kind IN ('capture_liveness', 'capture_pose')
ORDER BY i.event_id, p.event_id;
```

A high raw score on successive fresh frames identifies continued model rejection; a fresh live median decision with an expired or mismatched capture points to presentation/context handling. A low individual score does not by itself establish a median live decision. Preview trace events retain decision-frame tokens, sample counts and median bounds; temporal-gate events retain live-streak count/duration and whether the median decision belongs to the current capture. `wrong_direction` with a live capture identifies pose validation rejection. Crop quality values support investigation but do not prove lighting or blur caused a model decision. Traces from earlier app versions cannot be reconstructed from attendance rows or aggregate performance logs.

### CPU and CUDA execution

CPU remains the default. Add `--liveness-device cuda` to a local workspace launch to move the released liveness model to CUDA; recognition and Emotion retain their CPU routes. Detection is selected independently with `--detector-device cpu` or `--detector-device cuda`. CUDA requests fail explicitly when unavailable. Both registration and attendance require predictions whose precision matches the selected release/runtime, preserving the same-frame checks and unchanged thresholds. FP16 is not enabled by this option.

For CUDA detection, install the [optional detector requirements](../requirements-detector-cuda.txt) into the existing CUDA-enabled Python 3.13 environment, then append both options to the normal launch command:

```sh
uv pip install --python .venv/bin/python -r requirements-detector-cuda.txt
# Append to the existing webcam launch command:
# --detector-device cuda --liveness-device cuda
```

The detector option reuses the pinned YuNet weights through ONNX Runtime CUDA; it does not require replacing the installed CPU OpenCV package. The registration pose detector follows the same device selection in its own worker. CPU remains available without the optional packages. CUDA initialization and execution do not silently fall back to CPU. This route was executed on Linux x86_64 with CUDA 12, cuDNN 9 and an RTX 3050; native Windows CUDA detection remains unverified, and macOS has no NVIDIA CUDA route. See the [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) before using another CUDA runtime.

The [YuNet device benchmark](../reports/sys05/2026-11-29/yunet-device-benchmark.json) records 75 frames from the 25 checksum-bound camera trials, five alternating CPU/CUDA repetitions per frame after warmup, including resize, transfers, inference, decoding and NMS. The tested detector median/p95 were 12.52/13.73 ms on CPU and 6.67/7.92 ms on CUDA. A separate replay of all 1,450 original uniform sample positions found identical integer boxes and face counts, a maximum landmark coordinate difference of 0.000183 pixels, and unchanged median-based decisions on all 25 trials at the frozen threshold. This establishes agreement on the recorded inputs, not physical webcam FPS or general spoof accuracy.

To repeat the detector timing on a CUDA-capable host, use a fresh output path:

```sh
.venv/bin/python scripts/evaluation/benchmark_yunet_devices.py --output /tmp/yunet-device-benchmark.json
```

The [camera inference replay](../scripts/evaluation/benchmark_camera_inference.py) accepts `--detector-device cuda` to regenerate dense scores and original uniform-64 decisions using this backend. Its output directory must be new; source fingerprints and model/video bindings distinguish each execution.

The [recorded benchmark](../reports/sys05/2026-11-29/liveness-preview-benchmark.json) measured four seeded generated RGB crops with the actual adapter, including preprocessing and transfers with [synchronized CUDA timing](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution), after eight warmups and over 50 timed calls per device. On the tested RTX 3050 system, CPU mean/p95 were 45.18/47.91 ms and CUDA mean/p95 were 4.18/4.81 ms. Decisions agreed on these inputs; the maximum score difference was 0.000316. Enqueueing 500 trace events had a p95 of 0.0152 ms with no drops or writer error. These measurements establish neither physical webcam FPS nor spoof accuracy, and score agreement near the decision threshold remains unverified.

To repeat the benchmark on a machine with CUDA, select a new output path:

```sh
.venv/bin/python scripts/benchmark_liveness_preview.py --devices cpu cuda --output /tmp/liveness-benchmark.json
```

Use `--devices cpu` for an explicit CPU-only measurement. This benchmark loads the existing checkpoint and does not train or download weights.

## Verification

| Evidence | Observed result |
| --- | --- |
| Physical webcam registration baseline, 25 November 2026 | A profile was enrolled with five reference captures and matched on webcam. The source baseline preserves 129 files from base `798f2e7` plus the then-current working changes. The stored replay check rejected spoof enrollment. |
| macOS physical Attendance test | The local auto-record test databases contain stored rows and pass SQLite integrity checks. This confirms local writes; the records alone do not validate every identity match or physical spoof case. |
| Offline replay with the actual Face and AENet-Full checkpoints | 17 distinct clips. All eight screen clips produced zero attendance records. Two clips of the enrolled participant wrote one row each in separate test sessions after about 3.0–3.3 seconds. One other live participant was falsely matched and generated one test record. |
| Earlier one-profile replay | On the same 17 clips, the earlier 0.15-margin rule kept the two correct SQLite writes and blocked the one wrong-person write. The misidentified clip dropped from 18 named frames to zero. All eight screen clips produced zero writes. |
| Earlier two-profile square-crop replay | On the same 17 clips and two-profile test gallery, the original rule wrote five wrong-person records. The 0.15-margin rule wrote four. The 0.69 minimum score and 0.10 margin wrote three. All three runs recorded the two known live clips correctly and wrote zero records across the eight screen clips. |
| Paired crop replay | On held-out clips from four participants with separate templates for each crop, square 1.2 recorded 7/15 known attempts and tight box recorded 6/15. Each wrote 1/15 stranger attempts and 0/48 screen attempts. A single held-out clip was tested against several profile pairs. |
| Regression suite on Apple Silicon macOS | 538 passed and one optional legacy-checkpoint test skipped. Coverage includes box preprocessing, crop compatibility of local profiles, the minimum identification score, ambiguous matches, malformed scores, duplicate enrollment and recording, stale results, SQLite failure, and the GUI. |
| Windows and independent reviewer checks | Physical Windows webcam verification and independent reviewer acceptance are pending. |

The default attendance service has no verification policy and cannot write; the explicit verification mode supplies that policy and enables local test recording. Historical two-profile replay produced wrong-person records; current webcam accuracy has not been remeasured in this source review. The next release check uses separate enrollment and test captures, including the previously misidentified person, additional enrolled people, several lighting conditions, and physical phone and print trials. Keep test data consented and local.

Tested macOS model versions: Face metric ResNet-18 `cb38ea47ceff`, Emotion ResNet-18 epoch 10, and AENet-Full epoch 18 `f16fbfaf36046f75`. Face recognition uses the selected FAC cosine threshold `0.4619967254593038`. The native webcam run used Python 3.13.17, PyTorch 2.13.0, torchvision 0.28.0, and OpenCV 4.13.0.92 in an existing local environment. The repository pins define the shared setup; the exact pinned OpenCV version was not used for this webcam run.

### Run the regression suite

From the repository root in the prepared macOS Python environment:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  FA_NATIVE_ATTENDANCE_TESTS=1 \
  FA_FACE_CHECKPOINT="$PWD/artifacts/models/recognition/face-recognition-resnet18.pt" \
  FA_LIVENESS_RELEASE="$PWD/artifacts/models/liveness/liveness-inference.pt" \
  FA_LIVENESS_YUNET="$PWD/artifacts/detectors/face_detection_yunet_2023mar.onnx" \
  python -m unittest discover -s tests -t . -v
```

The supplied ResNet-18 Emotion integration tests load the bundled [Emotion checkpoint](../artifacts/models/emotion/best.pt) directly. Set `FA_EMOTION_CHECKPOINT` to the separate legacy Emotion checkpoint for its compatibility tests. The optional historical liveness comparison uses `FA_TRIAL_FULL` and `FA_TRIAL_BASELINE` for its two legacy checkpoint paths. Report test skips alongside the total.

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
