"""Connect the selected AENet release to the read-only local workspace."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import monotonic

from ..liveness.dataset_files import file_sha256
from ..liveness.inference.median_evidence import (
    median_evidence,
)
from .emotion_presentation import geometry
from .live_preview import evaluate_adapters
from .registration_pose import measure_pose

CHECKPOINT_SHA256 = "6715d53461e6d123d34ca714c7b24b8b66a726949889bcf4f72955fceb1aa430"
MODEL_ID = "liveness-resnet18-aenet-full"
MODEL_VERSION = "f16fbfaf36046f75"
EPOCH = 18
THRESHOLD = 0.46483826637268066
# User-selected 2026-11-29 12:08:12 +07 scan, capture 94c5da753b874b7eb4de586440a400d9.
MIN_FACE_AREA_FRACTION = 128 * 210 / (640 * 480)


def valid_spoof_score(prediction, threshold):
    if not isinstance(prediction, dict) or prediction.get("status") not in (
        "live",
        "spoof",
    ):
        return None
    score = prediction.get("spoof_score")
    if (
        type(score) in (int, float)
        and isfinite(score)
        and 0 <= score <= 1
        and prediction.get("threshold") == threshold
    ):
        return score
    return None


@dataclass(frozen=True)
class LivenessSample:
    frame_status: str
    spoof_score: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class LastLivenessCheck:
    decision: str
    observed_median_spoof_score: float | None
    valid_frames: int
    local_time: str
    minimum_final_median: float | None = None
    maximum_final_median: float | None = None


class ReleasedLiveness:
    def __init__(
        self,
        checkpoint,
        detector_model,
        *,
        device="cpu",
        detector_device="cpu",
        minimum_face_area_fraction=0.0,
    ):
        from ..liveness.inference.liveness_adapter import LivenessAdapter
        from ..liveness.models.face_detector import YuNetFaceDetector

        if not 0 <= minimum_face_area_fraction <= 1:
            raise ValueError("Minimum face area fraction must be in [0, 1]")
        self.minimum_face_area_fraction = minimum_face_area_fraction
        checkpoint = Path(checkpoint)
        if file_sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError(
                "Select the AENet-Full epoch 18 checkpoint; the file checksum does not match."
            )
        if device not in {"cpu", "cuda"}:
            raise ValueError("Liveness device must be cpu or cuda")
        self.adapter = LivenessAdapter(checkpoint, device=device)
        self._pose_source = None
        meta = self.adapter.predictor.meta
        if (
            meta["model_id"],
            meta["model_version"],
            meta["epoch"],
            meta["threshold"],
        ) != (MODEL_ID, MODEL_VERSION, EPOCH, THRESHOLD):
            raise ValueError(
                "The AENet-Full checkpoint metadata does not match the selected release."
            )
        self.detector = YuNetFaceDetector(detector_model, device=detector_device)
        self.provenance = {
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "epoch": EPOCH,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "threshold": THRESHOLD,
            "precision": f"{device}_float32",
        }

    def detect(self, frame):
        # Trang's detector returns clipped source-pixel xywh. The GUI extracts
        # the exact same original-frame crop from xyxy.
        faces = self.detector.detect(frame, with_landmarks=True)
        self._pose_source = None
        boxes = []
        for (x, y, width, height), landmarks in faces:
            box = (x, y, x + width, y + height)
            boxes.append(box)
            if len(faces) == 1:
                self._pose_source = (frame, box, measure_pose(landmarks))
        return boxes

    def evaluate(self, job):
        import cv2
        from PIL import Image

        request, adapters, *_ = job
        start = monotonic()
        prediction = None
        try:
            image = Image.fromarray(cv2.cvtColor(request.face_crop, cv2.COLOR_BGR2RGB))
            frame_height, frame_width = request.frame.shape[:2]
            crop_height, crop_width = request.face_crop.shape[:2]
            area_fraction = crop_width * crop_height / (frame_width * frame_height)
            if area_fraction < getattr(self, "minimum_face_area_fraction", 0.0):
                prediction = {
                    **self.provenance,
                    "status": "uncertain",
                    "reason": "face_too_small",
                    "spoof_score": None,
                    "live_score": None,
                    "allow_attendance": False,
                }
            else:
                prediction = self.adapter.predict_face(image)
            # Detection and scoring have one in-flight slot in the webcam.
            # Match object and box before attaching observational pose evidence;
            # this cached pose never authorizes a capture or attendance write.
            source = self._pose_source
            pose = (
                source[2]
                if source is not None
                and source[0] is request.frame
                and source[1] == request.bbox
                else None
            )
            prediction["pose"] = (
                {"horizontal": pose.horizontal, "vertical": pose.vertical}
                if pose is not None
                else None
            )
            # Bound diagnostic work independently of camera/crop resolution.
            gray = cv2.cvtColor(
                cv2.resize(request.face_crop, (224, 224)), cv2.COLOR_BGR2GRAY
            )
            frame_height, frame_width = request.frame.shape[:2]
            crop_height, crop_width = request.face_crop.shape[:2]
            prediction["quality"] = {
                "source_width": int(frame_width),
                "source_height": int(frame_height),
                "face_width": int(crop_width),
                "face_height": int(crop_height),
                "face_area_fraction": float(
                    crop_width * crop_height / (frame_width * frame_height)
                ),
                "face_touches_edge": bool(
                    request.bbox[0] <= 0
                    or request.bbox[1] <= 0
                    or request.bbox[2] >= frame_width
                    or request.bbox[3] >= frame_height
                ),
                "dark_fraction": float((gray <= 16).mean()),
                "bright_fraction": float((gray >= 239).mean()),
                "brightness": float(gray.mean()),
                "contrast": float(gray.std()),
                "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            }
        except (RuntimeError, ValueError, cv2.error) as error:
            prediction = {
                "status": "error",
                "spoof_score": None,
                "error_code": type(error).__name__,
                **self.provenance,
            }
        finally:
            elapsed = monotonic() - start
            adapters.diagnostics.duration("liveness", elapsed)
            if prediction is not None:
                prediction["liveness_ms"] = elapsed * 1000
        return evaluate_adapters(job, unverified_preview=True), prediction


class LivenessPreview:
    """Fixed non-overlapping batches of 45 valid inference results."""

    RESULT_HOLD_SECONDS = 3.5
    MAX_FRAMES = 45
    MAX_AGE = 0.8

    def __init__(self, threshold):
        self.threshold = threshold
        self.clear()

    def clear(self):
        self._scores = []
        self._generation = self._person_id = None
        self._last_capture = None
        self.token = self.sample = self.last_check = None
        self.last_check_window = self.last_check_tokens = None
        self.box = None
        self.pending_evidence = None
        self._collecting = False
        self._published_at = None
        self.reset_registration_view()

    def reset_registration_view(self):
        self._registration_reading = None
        self._registration_reading_at = None
        self.registration_instruction = None

    def registration_view(self, now):
        """Readable raw liveness feedback only; selected-frame admission stays separate."""
        if (
            self._last_capture is None
            or not 0 <= now - self._last_capture <= self.MAX_AGE
        ):
            self.reset_registration_view()
            return None
        if (
            self._registration_reading_at is None
            or now - self._registration_reading_at >= self.RESULT_HOLD_SECONDS
        ):
            sample = self.sample
            if sample is None or sample.frame_status not in (
                "live",
                "spoof",
                "uncertain",
            ):
                self.reset_registration_view()
                return None
            self._registration_reading = LastLivenessCheck(
                sample.frame_status,
                sample.spoof_score,
                1,
                datetime.now().strftime("%H:%M:%S"),
            )
            self._registration_reading_at = now
            self.registration_instruction = (
                "Move face closer" if sample.reason == "face_too_small" else None
            )
        return self._registration_reading

    def begin_batch(self):
        """Start acquisition without extending the completed result display deadline."""
        self._collecting = True

    def advance(self, captured_at):
        # An outstanding inference must not extend the life of an old label.
        if (
            self._last_capture is not None
            and captured_at - self._last_capture > self.MAX_AGE
        ):
            self.last_check = self.last_check_window = self.last_check_tokens = None
            self._scores.clear()
            self.pending_evidence = None

    def accept(self, token, box, captured_at, state, prediction, *, completed_at=None):
        if self._last_capture is not None and captured_at <= self._last_capture:
            return
        recognition = state.recognition
        person_id = (
            recognition.person_id
            if state.ui_state == "preview"
            and recognition is not None
            and recognition.source == "model"
            and recognition.accepted is True
            else None
        )
        identity_changed = (
            self._person_id is not None
            and person_id is not None
            and person_id != self._person_id
        )
        separated = self.box is not None and geometry(self.box, box)[0] == 0
        if self._generation is not None and (
            token[0] != self._generation or identity_changed or separated
        ):
            self._scores.clear()
            self.pending_evidence = None
            self.last_check = self.last_check_window = self.last_check_tokens = None
            self._person_id = None
        if (
            self._last_capture is not None
            and captured_at - self._last_capture > self.MAX_AGE
        ):
            self._scores.clear()
            self.pending_evidence = None
            self.last_check = self.last_check_window = self.last_check_tokens = None
        self._generation = token[0]
        if person_id is not None:
            self._person_id = person_id
        self.box = box
        self._last_capture = captured_at
        self.token = token
        self.sample = LivenessSample("error")
        score = valid_spoof_score(prediction, self.threshold)
        if isinstance(prediction, dict):
            self.sample = LivenessSample(
                prediction.get("status", "error"),
                prediction.get("spoof_score"),
                prediction.get("reason"),
            )
        if (
            score is None
            and self.sample.frame_status == "uncertain"
            and self.sample.reason == "face_too_small"
        ):
            # A size-filter rejection contributes no score. Preserve the pending
            # batch while this same face remains continuously detected; identity,
            # camera and missing-face invalidation still discard it upstream.
            self.pending_evidence = None
            self.last_check = LastLivenessCheck(
                "uncertain", None, 0, datetime.now().strftime("%H:%M:%S")
            )
            self.last_check_tokens = None
            self.last_check_window = (captured_at, captured_at)
            self._published_at = None
            self._collecting = False
            return
        if score is None:
            self._scores.clear()
            self.pending_evidence = None
            self.last_check = self.last_check_window = self.last_check_tokens = None
            self._collecting = False
            if self.sample.frame_status == "uncertain":
                self.last_check = LastLivenessCheck(
                    "uncertain", None, 0, datetime.now().strftime("%H:%M:%S")
                )
                self.last_check_window = (captured_at, captured_at)
            return
        self._collecting = True
        self._scores.append((captured_at, score, token))
        if len(self._scores) < self.MAX_FRAMES:
            return
        evidence = median_evidence(
            [sample[1] for sample in self._scores],
            remaining_frames=0,
            threshold=self.threshold,
        )
        self.pending_evidence = evidence
        if evidence.status == "uncertain":
            return
        self.last_check = LastLivenessCheck(
            evidence.status,
            evidence.observed_median,
            evidence.scored_frames,
            datetime.now().strftime("%H:%M:%S"),
            evidence.minimum_final_median,
            evidence.maximum_final_median,
        )
        self._collecting = False
        self._published_at = captured_at if completed_at is None else completed_at
        self.last_check_window = (self._scores[0][0], captured_at)
        self.last_check_tokens = tuple(sample[2] for sample in self._scores)
        self._scores.clear()
        self.pending_evidence = None

    def live_decision_for(self, token, *, now):
        return (
            self.view(now) is not None
            and self.last_check.decision == "live"
            and bool(self.last_check_tokens)
            and self.last_check_tokens[-1] == token == self.token
        )

    @property
    def collected_frames(self):
        return len(self._scores)

    def current(self, live, now, max_age):
        if self.sample is None or live.token != self.token or len(live.boxes) != 1:
            return None
        if not 0 <= now - live.sample_time <= max_age:
            return None
        return self.sample

    def view(self, now):
        if (
            self._collecting
            or self._last_capture is None
            or not 0 <= now - self._last_capture <= self.MAX_AGE
        ):
            return None
        return self.last_check

    def instruction(self, now):
        # Informational quality feedback survives a new capture token while
        # its single-face evidence remains fresh; it never authorizes a capture.
        if (
            self.sample is not None
            and self.sample.reason == "face_too_small"
            and self._last_capture is not None
            and 0 <= now - self._last_capture <= self.MAX_AGE
        ):
            return "Move face closer"
        return None

    def display_view(self, now):
        """Hold a completed label briefly; never use this view for authorization."""
        if (
            self.last_check is not None
            and self._published_at is not None
            and 0 <= now - self._published_at < self.RESULT_HOLD_SECONDS
            and self._last_capture is not None
            and 0 <= now - self._last_capture <= self.MAX_AGE
        ):
            return self.last_check
        return self.view(now)

    def display_text(self, now=None):
        reading = self.display_view(monotonic() if now is None else now)
        if reading is None:
            return "Liveness · Collecting frames…"
        return f"Liveness · Last scan at {reading.local_time}\n{reading.decision}"
