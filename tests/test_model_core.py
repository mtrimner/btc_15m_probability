import unittest

import numpy as np

from btc15m_prob.model_core import fit_bucketed_isotonic


class CalibrationFallbackTests(unittest.TestCase):
    def test_single_class_calibration_falls_back_to_identity(self) -> None:
        probabilities = np.asarray([0.2, 0.6, 0.8], dtype=float)
        targets = np.asarray([1.0, 1.0, 1.0], dtype=float)
        time_remaining_s = np.asarray([30, 120, 700], dtype=float)

        calibrator = fit_bucketed_isotonic(probabilities, targets, time_remaining_s)

        self.assertFalse(calibrator.has_any_mapping())
        self.assertIsNone(calibrator.global_mapping)
        self.assertEqual(len(calibrator.bucket_mappings), 0)
        np.testing.assert_allclose(
            calibrator.transform(probabilities, time_remaining_s),
            probabilities,
        )


if __name__ == "__main__":
    unittest.main()
