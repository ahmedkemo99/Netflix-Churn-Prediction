"""Run: python tests/test_churn.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from churn import FEATURES, ChurnPredictor, make_dataset

predictor = ChurnPredictor()


def test_dataset_shape_and_columns():
    df = make_dataset()
    assert df.shape == (1000, 10)
    assert set(FEATURES + ["CustomerID", "Churn"]) == set(df.columns)


def test_predict_one_returns_probability():
    result = predictor.predict_one(
        {
            "Age": 45, "Tenure": 12, "MonthlyCharges": 89.5, "TotalCharges": 1074.0,
            "Gender": "Female", "ContractType": "Month-to-month",
            "TechSupport": "No", "InternetService": "Fiber optic",
        }
    )
    assert 0.0 <= result["ChurnProbability"] <= 1.0
    assert result["Prediction"] in {"Will stay", "Will cancel"}


def test_predict_csv_scores_every_row():
    sample = os.path.join(os.path.dirname(__file__), "..", "data", "sample_customers.csv")
    result = predictor.predict_csv(sample)
    assert len(result) == 6
    assert {"ChurnProbability", "Prediction", "Risk"} <= set(result.columns)


def test_missing_columns_are_reported():
    try:
        predictor.predict_frame(pd.DataFrame([{"Age": 30}]))
    except ValueError as exc:
        assert "Missing required columns" in str(exc)
    else:
        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
