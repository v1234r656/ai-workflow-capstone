"""
logger tests - they only write to logs/train-test.log and logs/predict-test.log
"""

import csv
import unittest
from logger import log_file, update_train_log, update_predict_log


class LoggerTest(unittest.TestCase):

    def test_01_train_log(self):
        update_train_log("germany", (100, 6), 500.0, 0.5, "0.1", test=True)
        with open(log_file("train", test=True)) as f:
            last = list(csv.DictReader(f))[-1]
        self.assertEqual(last["country"], "germany")

    def test_02_predict_log(self):
        update_predict_log("france", "2019-08-01", 3000.0, 0.1, "0.1", test=True)
        with open(log_file("predict", test=True)) as f:
            last = list(csv.DictReader(f))[-1]
        self.assertEqual(last["country"], "france")


if __name__ == "__main__":
    unittest.main()
