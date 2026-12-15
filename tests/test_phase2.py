"""Characterization and known-defect checks. No network, retraining or private data."""
import contextlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.phase2 import dashboard_rows, load_test
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.agents import nodes
from src.data.features import add_behavioral_aggregates


class PipelineTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.client = stack.enter_context(TestClient(app))
        stack.enter_context(contextlib.redirect_stdout(stack.enter_context(open(os.devnull, "w"))))

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")

    def test_missing_features_rejected(self):
        self.assertEqual(self.client.post("/predict", json={"transaction_id": "test"}).status_code, 422)

    def test_policy_boundaries_and_routes(self):
        t = float(nodes.THRESHOLD)
        cases = [
            (0, "low", "approve", False),
            (t / 2 - 1e-6, "low", "approve", False),
            (t / 2, "medium", "flag", True),
            (t - 1e-6, "medium", "flag", True),
            (t, "high", "deny", True),
            (1, "high", "deny", True),
        ]
        for score, level, decision, review in cases:
            with self.subTest(score=score), patch.object(
                nodes.MODEL, "predict_proba", return_value=np.array([[1 - score, score]])
            ):
                result = self.client.post("/predict", json={
                    "transaction_id": "route", "features": dashboard_rows(1)[0]
                }).json()
                self.assertEqual((result["risk_level"], result["decision"], result["requires_human"]),
                                 (level, decision, review))
                self.assertIn("QUEUED FOR HUMAN REVIEW" if review else "AUTO_APPROVED",
                              result["policy_reasoning"])

    def test_real_prediction_returns_text(self):
        result = self.client.post("/predict", json={
            "transaction_id": "test", "features": dashboard_rows(1)[0]
        }).json()
        self.assertEqual(result["errors"], [])
        self.assertIn("Key factors", result["explanation"])
        self.assertTrue(0 <= result["fraud_probability"] <= 1)

    @unittest.expectedFailure
    def test_metrics_route(self):
        self.assertEqual(self.client.get("/metrics").status_code, 200)

    @unittest.expectedFailure
    def test_structured_explanation(self):
        response = self.client.post("/predict", json={
            "transaction_id": "test", "features": dashboard_rows(1)[0]
        })
        self.assertEqual(len(response.json()["shap_top_features"]), 5)

    @unittest.expectedFailure
    def test_empty_input_rejected(self):
        response = self.client.post("/predict", json={"transaction_id": "empty", "features": {}})
        self.assertEqual(response.status_code, 422)


class DataTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_card_windows_differ_after_two_hours(self):
        frame = pd.DataFrame({"TransactionDT": [0, 7200], "card1": [1, 1], "TransactionAmt": [4, 6]})
        last = add_behavioral_aggregates(frame).iloc[-1]
        self.assertLess(last.card1_count_1h, last.card1_count_24h)

    def test_parquet_alignment_and_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = pd.DataFrame({"b": [2, 3], "a": [4, 5]})
            x.to_parquet(root / "X_test.parquet")
            pd.DataFrame({"isFraud": [1, 0]}).to_parquet(root / "Y_test.parquet")
            self.assertEqual(list(load_test(root, ["a", "b"])[0]), ["a", "b"])
            with self.assertRaisesRegex(ValueError, "Feature names"):
                load_test(root, ["a"])
            pd.DataFrame({"isFraud": [1]}).to_parquet(root / "Y_test.parquet")
            with self.assertRaisesRegex(ValueError, "aligned"):
                load_test(root, ["a", "b"])
