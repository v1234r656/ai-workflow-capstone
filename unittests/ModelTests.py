"""
model tests - they only use 'test-' models, the production models are never touched
"""

import os
import unittest
from model import model_train, model_load, model_predict, model_path


class ModelTest(unittest.TestCase):

    def test_01_train(self):
        model_train(test=True)
        self.assertTrue(os.path.exists(model_path("all", test=True)))

    def test_02_load(self):
        saved = model_load("all", test=True)
        self.assertIn("model", saved)

    def test_03_predict(self):
        result = model_predict("united_kingdom", 2019, 8, 15, test=True)
        self.assertGreaterEqual(result["y_pred"], 0)


if __name__ == "__main__":
    unittest.main()
