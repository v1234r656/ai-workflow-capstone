"""
API tests - Flask's test client is used, so the server doesn't need to be running.
"test": true means only test models and test logs are used
"""

import unittest
from app import app

client = app.test_client()


class ApiTest(unittest.TestCase):

    def test_01_train(self):
        r = client.post("/train", json={"test": True})
        self.assertEqual(r.status_code, 200)

    def test_02_predict_all_countries(self):
        r = client.post("/predict", json={"country": "all", "year": 2019, "month": 8, "day": 1, "test": True})
        self.assertIn("y_pred", r.get_json())

    def test_03_predict_one_country(self):
        r = client.post("/predict", json={"country": "united_kingdom", "year": 2019, "month": 8, "day": 1, "test": True})
        self.assertIn("y_pred", r.get_json())

    def test_04_logs(self):
        r = client.get("/logs/train-test.log")
        self.assertEqual(r.status_code, 200)
        r.close()


if __name__ == "__main__":
    unittest.main()
