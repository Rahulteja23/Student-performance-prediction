"""Check the published example on the bundled nine-row fixture."""

import os
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error


class ExampleTests(unittest.TestCase):
    def test_regression_from_another_working_directory(self):
        script = Path(__file__).resolve().parent / "src" / "model.py"
        self.addCleanup(plt.close, "all")
        with TemporaryDirectory() as tmp, patch.object(plt, "show"):
            original = Path.cwd()
            try:
                os.chdir(tmp)
                result = runpy.run_path(str(script), run_name="__main__")
            finally:
                os.chdir(original)

        train, test = result["y_train"], result["y_test"]
        self.assertEqual((len(train), len(test)), (7, 2))
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertEqual(list(result["X_train"].columns), ["study_hours", "attendance"])
        baseline = mean_absolute_error(test, [train.median()] * len(test))
        self.assertAlmostEqual(baseline, 20.0)
        self.assertAlmostEqual(result["error"], 0.86, places=2)
        self.assertLess(result["error"], baseline)


if __name__ == "__main__":
    unittest.main()
