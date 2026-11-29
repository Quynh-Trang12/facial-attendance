# System architecture

The current application combines three independently trained modules in a local Tk webcam interface: Face verification, Liveness and facial-expression recognition. [Run commands and the user workflow](attendance-demo.md) are separate from model training and evaluation. The selected inference checkpoints and YuNet locator are bundled; raw training datasets are not needed to launch the app.

## Runtime components

| Component | Responsibility and code |
| --- | --- |
| Application and workers | [webcam_app.py](../src/facial_attendance/ui/webcam_app.py) owns startup, modes, sessions, UI updates and capture context. Its camera factory supplies webcam frames; [live_preview.py](../src/facial_attendance/ui/live_preview.py) coordinates background detection/inference and rejects stale results. |
| Face location | The released [YuNet locator](../src/facial_attendance/liveness/models/face_detector.py) supplies face boxes and five landmarks. It is an auxiliary pretrained detector, not the trained identity, spoof or expression classifier. |
| Face verification | [FaceInference](../src/facial_attendance/recognition/inference.py) loads the selected metric-learning ResNet-18 and produces embeddings. [GalleryMatcher](../src/facial_attendance/recognition/gallery_matching.py) compares enrolled templates using cosine similarity and the [gallery decision rules](../configs/recognition.toml). |
| Liveness | [ReleasedLiveness](../src/facial_attendance/ui/liveness_preview.py) connects YuNet and the selected AENet-Full epoch-18 [adapter](../src/facial_attendance/liveness/inference/liveness_adapter.py) to the UI. Raw frame predictions, median preview batches and temporal attendance evidence are separate. |
| Expression recognition | [TrainedEmotionAdapter](../src/facial_attendance/ui/emotion_adapter.py) selects the checkpoint-bound [ResNetEmotionInference](../src/facial_attendance/emotion/resnet_inference.py). The final epoch-10 ResNet-18 predicts Sad=0, Happy=1, Neutral=2 at a three-second interval. |
| Enrollment and storage | [trial_profiles.py](../src/facial_attendance/ui/trial_profiles.py) manages reference capture; [registration_pose.py](../src/facial_attendance/ui/registration_pose.py) checks landmark-based poses; [LocalProfileStore](../src/facial_attendance/ui/local_profile_store.py) persists compatible templates. |
| Attendance authorization | [AttendanceVerification](../src/facial_attendance/attendance/verification.py) validates fresh, matching identity/liveness evidence and temporal admission. [AttendanceService](../src/facial_attendance/attendance/service.py) and [AttendanceStore](../src/facial_attendance/attendance/store.py) control duplicate-protected SQLite writes. |
| Diagnostics | [runtime_trace.py](../src/facial_attendance/ui/runtime_trace.py) writes local timing/context events independently of the UI. Diagnostic history and displayed predictions do not authorize attendance. |

## Capture, inference and attendance flow

1. Camera capture supplies the latest frame while preview continues. A detection worker finds the face box and landmarks. Missing/multiple faces or changed capture context invalidate prior verification.
2. A request binds the original frame and box to its attempt, action, capture and face identifiers. Each model applies its own preprocessing; there is no shared normalized tensor. Local recognition uses tight detector boxes with its 64×64 RGB transform; liveness uses its RGB 224×224 transform, and Emotion uses grayscale repeated into three normalized 224×224 channels.
3. Background inference returns context-bound results. The released liveness evaluator scores the crop and runs the Face/Emotion preview adapters. The UI accepts only relevant, timely completions. CPU is the default; CUDA is optional for released liveness and YuNet, while Face and Emotion retain CPU routes.
4. Liveness preview aggregates fixed, non-overlapping batches of 45 valid completions. Raw predictions also supply temporal evidence. A displayed previous result or batch history does not substitute for fresh same-capture authorization.
5. In explicit isolated attendance-test mode, a recognized identity must satisfy the temporal gate and a fresh median live decision on the same capture. The service checks session/context and prevents duplicate person/session records before the database transaction. Ordinary preview or attendance controls alone do not enable recording. Expression output is informational and never affects eligibility.

Face-size filtering can reject a crop as uncertain before liveness scoring; pose and image-quality diagnostics provide observations rather than physical distance or lighting measurements. [The app guide](attendance-demo.md#how-verification-works) describes the operational checks.

## Registration and modes

**Developer Mode** owns registration and technical review. Five guided references must each pass their own liveness and pose checks; their embeddings form an averaged identity template. Registration entry requires fresh live evidence and a confirmed Unknown identity. Active registration deliberately bypasses gallery recognition and duplicate-face similarity checks; selected-frame liveness, pose and continuity checks remain. Profile loading rejects incompatible model/crop metadata. **Standard Mode** serves recognition and attendance. Profile and attendance databases are separate; tight-box profiles cannot reuse earlier square-crop databases.

Older classes and helpers retain names such as `StubAdapters` and `TrainedPreviewAdapters` for compatibility with controlled demonstrations. Those names do not mean the released workspace uses simulated liveness: its evaluator is replaced by `ReleasedLiveness`, and dedicated attendance verification controls real test writes. Historical simulated and checkpoint-comparison modes remain distinct from the selected release.

## Training and evaluation architecture

Training and dataset preparation run outside the webcam event loop. Face scripts train classification and triplet-loss embedding approaches, compare cosine/Euclidean ROC/AUC, and select the deployed model using validation data. Liveness compares binary, semantic, geometric and full AENet configurations; auxiliary teacher targets are training inputs, while deployment uses the binary head. Emotion fine-tunes an ImageNet-initialized ResNet-18 on the fixed quality-filtered FER2013 Sad/Happy/Neutral dataset. Its [final guide](emotion-finalized.md) owns preprocessing, configuration and results.

The liveness package separates [models](../src/facial_attendance/liveness/models/), [datasets](../src/facial_attendance/liveness/datasets/), [training](../src/facial_attendance/liveness/training/), [experiments](../src/facial_attendance/liveness/experiments/), [audit](../src/facial_attendance/liveness/audit/), [evaluation](../src/facial_attendance/liveness/evaluation/) and [inference](../src/facial_attendance/liveness/inference/). Shared [file/checksum helpers](../src/facial_attendance/liveness/dataset_files.py) bind inputs and saved source snapshots. Recorded clips, individual images and webcam temporal gates have different evaluation semantics.

## Configuration, artifacts and notebooks

- [paths.toml](../configs/paths.toml): repository-relative data/cache/output locations, resolved by [load_paths](../src/facial_attendance/config.py). [Other configuration files](../configs/README.md) have separate component responsibilities.
- `artifacts/models/` and `artifacts/detectors/`: bundled selected inference files. `data/`: external datasets and caches. Generated profile, attendance and trace databases stay local under `artifacts/`.
- [evidence](../evidence/README.md): selected results and verification records, attributed to their producing inputs and revision. The [release inventory](../configs/liveness-release.json) records distributed input paths and checksums.
- [Final Emotion notebooks](emotion-finalized.md#reproduction-and-evidence) and the two Liveness notebooks support preparation, reproduction and saved inspection. [Legacy emotion notebooks](../notebooks/legacy/README.md) preserve retired aggregate-class experiments.

## Interview reading route

Start with the [app walkthrough](attendance-demo.md), then follow the component you need: [face models and comparison](face-models.md), [liveness training/inference](liveness-training-and-evaluation.md), [final Emotion model](emotion-finalized.md), and [attendance verification](../src/facial_attendance/attendance/verification.py). For a capture-level failure, follow its identifiers through detection, model completion, temporal verification and the [local trace](attendance-demo.md#runtime-trace-and-diagnosis).

Implemented features and measured results are summarized in [requirements](requirements.md). Historical test totals and webcam observations apply to their own revisions; comprehensive acceptance of the latest integrated workflow remains pending.
