"""
Demonstrate bagging and boosting on the derived travel claims dataset.

Usage:
    python scripts/ensemble_demo.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "travel_claims.csv"


def load_dataset(path: Path = DATA_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """Load features (X) and target (y) from the derived dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    X = df.drop(columns=["claim"])
    y = df["claim"]
    return X, y


def evaluate_model(model, X_train, X_test, y_train, y_test) -> dict:
    """Fit, predict, and return common classification metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_scores = model.predict_proba(X_test)[:, 1]
    else:
        y_scores = model.decision_function(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_scores),
    }


def run_experiments(X, y) -> Iterable[Tuple[str, dict]]:
    """Train and evaluate bagging and boosting models."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    base_tree = DecisionTreeClassifier(
        max_depth=None,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    )

    bagging = BaggingClassifier(
        estimator=base_tree,
        n_estimators=50,
        max_samples=0.8,
        bootstrap=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    boosting = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=1,  # decision stump
            random_state=RANDOM_STATE,
        ),
        n_estimators=150,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
    )

    for name, model in (("Bagging", bagging), ("Boosting", boosting)):
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test)
        yield name, metrics


def main() -> None:
    X, y = load_dataset()
    for model_name, metrics in run_experiments(X, y):
        acc = metrics["accuracy"]
        roc = metrics["roc_auc"]
        print(f"{model_name:8s} | accuracy: {acc:.3f} | ROC AUC: {roc:.3f}")


if __name__ == "__main__":
    main()
