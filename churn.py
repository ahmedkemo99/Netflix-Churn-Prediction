"""Netflix-style customer churn prediction.

The original Colab notebook generated a fully synthetic dataset where the
Churn label was drawn at random, independently of every feature. That means
there is no real signal to learn: honest metrics sit near chance, and this
module documents that instead of hiding it. The pipeline itself (encoding,
scaling, class-balanced model, single + batch prediction) is the reusable
part and works unchanged on a real churn CSV with the same columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Gender", "ContractType", "TechSupport", "InternetService"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def make_dataset(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Reproduce the notebook's synthetic data exactly (same seed/order)."""
    rng = np.random.RandomState(seed)
    data = {
        "CustomerID": range(1, n_samples + 1),
        "Age": rng.randint(18, 70, size=n_samples),
        "Tenure": rng.randint(1, 72, size=n_samples),
        "MonthlyCharges": rng.uniform(20.0, 120.0, size=n_samples),
        "TotalCharges": rng.uniform(100.0, 8000.0, size=n_samples),
        "Gender": rng.choice(["Male", "Female"], size=n_samples),
        "ContractType": rng.choice(
            ["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.5, 0.3, 0.2]
        ),
        "TechSupport": rng.choice(["Yes", "No"], size=n_samples, p=[0.3, 0.7]),
        "InternetService": rng.choice(
            ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.4, 0.4, 0.2]
        ),
        "Churn": rng.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
    }
    df = pd.DataFrame(data)
    df.loc[df.sample(frac=0.02, random_state=seed).index, "TotalCharges"] = np.nan
    return df


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )


def candidate_models() -> dict[str, Pipeline]:
    """Original models plus class-balanced variants (the fix attempted)."""
    return {
        "KNN": Pipeline([("prep", _preprocessor()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
        "Random Forest": Pipeline(
            [("prep", _preprocessor()), ("clf", RandomForestClassifier(n_estimators=300, random_state=42))]
        ),
        "Random Forest (balanced)": Pipeline(
            [
                ("prep", _preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, random_state=42, class_weight="balanced_subsample"
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [("prep", _preprocessor()), ("clf", SVC(probability=True, random_state=42))]
        ),
        "SVM (balanced)": Pipeline(
            [
                ("prep", _preprocessor()),
                ("clf", SVC(probability=True, random_state=42, class_weight="balanced")),
            ]
        ),
        "Logistic Regression (balanced)": Pipeline(
            [
                ("prep", _preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Hist Gradient Boosting": Pipeline(
            [("prep", _preprocessor()), ("clf", HistGradientBoostingClassifier(random_state=42))]
        ),
    }


def evaluate(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, str, Pipeline]:
    """Train/test split (stratified, seed 42), score every candidate.

    Returns (metrics table, best model name by churn F1, fitted best pipeline
    retrained on all rows for serving).
    """
    df = make_dataset() if df is None else df
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    rows = []
    fitted = {}
    for name, model in candidate_models().items():
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, prob),
            }
        )
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    best_name = str(metrics.loc[0, "Model"])
    serving = candidate_models()[best_name].fit(df[FEATURES], df[TARGET])
    return metrics, best_name, serving


class ChurnPredictor:
    """Serving wrapper: one customer (text form) or many (CSV upload)."""

    def __init__(self) -> None:
        self.metrics, self.best_name, self.model = evaluate()

    def predict_one(self, customer: dict) -> dict:
        frame = pd.DataFrame([{col: customer.get(col) for col in FEATURES}])
        return self.predict_frame(frame).iloc[0].to_dict()

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")
        work = frame.copy()
        for col in NUMERIC:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        prob = self.model.predict_proba(work[FEATURES])[:, 1]
        out = work.copy()
        out["ChurnProbability"] = np.round(prob, 4)
        out["Prediction"] = np.where(prob >= 0.5, "Will cancel", "Will stay")
        out["Risk"] = pd.cut(
            prob, bins=[-0.01, 0.35, 0.5, 1.0], labels=["Low", "Medium", "High"]
        ).astype(str)
        return out

    def predict_csv(self, path: str) -> pd.DataFrame:
        return self.predict_frame(pd.read_csv(path))


if __name__ == "__main__":
    predictor = ChurnPredictor()
    print(predictor.metrics.round(4).to_string(index=False))
    print("\nBest by churn F1:", predictor.best_name)
    example = {
        "Age": 45, "Tenure": 12, "MonthlyCharges": 89.5, "TotalCharges": 1074.0,
        "Gender": "Female", "ContractType": "Month-to-month",
        "TechSupport": "No", "InternetService": "Fiber optic",
    }
    print("\nOne customer:", predictor.predict_one(example))
