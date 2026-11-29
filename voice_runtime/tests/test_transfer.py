"""Inference and file-audio parity checks for the portable bundle."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from outputs.phase11.microphone import policy_verifier
from outputs.phase11.portability_probe import check_pins
from src.audio import FEATURE_DIM, InvalidAudio, extract_file
from src.common import MODELS, ROOT, digest_file, read_json
from src.inference import score_query

FIXTURES = ROOT / "fixtures"
EXPECTED = FIXTURES / "expected.json"


class TransferInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_pins()
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.database = Path(directory.name) / "transfer-test.sqlite3"
        cls.verifier, cls.policy = policy_verifier(cls.database)
        cls.expected = read_json(EXPECTED)
        limits = threadpool_limits(limits=2)
        cls.addClassCleanup(limits.restore_original_limits)
        cls.vectors = {
            name: extract_file(FIXTURES / name, cls.verifier.audio)
            for name in cls.expected["feature_vectors"]
        }
        cls.references = np.stack([cls.vectors[name] for name in cls.expected["references"]])
        cls.verifier.store.enroll("fixture", "Synthetic fixture", cls.references, consent=True)

    def test_original_model_and_exact_threshold(self):
        self.assertEqual(self.verifier.threshold, 0.1328387753555281)
        self.assertEqual(self.policy["threshold"], self.expected["threshold"])
        self.assertEqual(self.expected["model_sha256"], digest_file(MODELS / "speaker_verifier.joblib"))
        self.assertEqual(self.expected["model_sha256"], self.policy["model_sha256"])
        self.assertEqual(self.verifier.model.named_steps["classifier"].kernel, "rbf")

    def test_reference_waveforms_reproduce_all_features(self):
        tolerance = self.expected["tolerances"]
        for name, vector in self.vectors.items():
            with self.subTest(audio=name):
                self.assertEqual(vector.shape, (FEATURE_DIM,))
                np.testing.assert_allclose(vector, self.expected["feature_vectors"][name],
                                           atol=tolerance["feature_atol"], rtol=tolerance["feature_rtol"])

    def test_scoring_reproduces_match_and_mismatch(self):
        cases = self.expected["queries"]
        self.assertEqual({case["matched"] for case in cases}, {False, True})
        for case in cases:
            audio = case["file"]
            with self.subTest(audio=audio):
                direct = score_query(self.verifier.model, self.references, self.vectors[audio])
                result = self.verifier.verify_speaker("fixture", FIXTURES / audio)
                self.assertIsNone(result.error)
                self.assertEqual(result.matched, case["matched"])
                self.assertEqual(result.threshold, self.expected["threshold"])
                np.testing.assert_allclose([result.score, direct], [case["score"], case["score"]],
                                           atol=self.expected["tolerances"]["score_atol"], rtol=0)

    def test_silence_is_rejected_without_score(self):
        audio = FIXTURES / self.expected["invalid_fixture"]
        with self.assertRaises(InvalidAudio):
            extract_file(audio, self.verifier.audio)
        result = self.verifier.verify_speaker("fixture", audio)
        self.assertEqual(result.error, "invalid_audio")
        self.assertIsNone(result.score)
        self.assertFalse(result.matched)

    def test_missing_profile_and_deletion(self):
        audio = FIXTURES / self.expected["queries"][0]["file"]
        self.assertEqual(self.verifier.verify_speaker("missing", audio).error, "missing_profile")
        self.verifier.store.enroll("removable", "Temporary fixture", self.references, consent=True)
        self.verifier.store.delete("removable")
        self.assertEqual(self.verifier.verify_speaker("removable", audio).error, "missing_profile")
