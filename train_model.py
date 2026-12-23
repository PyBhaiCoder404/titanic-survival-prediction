"""Train, evaluate and save the final Titanic survival model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from titanic_model import FEATURE_COLUMNS, build_pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic.csv"
MODEL_PATH = BASE_DIR / "titanic_survival_model.joblib"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find the dataset: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    X = data[FEATURE_COLUMNS]
    y = data["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    candidates = {
        "logistic_regression": build_pipeline("logistic_regression"),
        "random_forest": build_pipeline("random_forest"),
    }

    results = []
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
            }
        )

    results_frame = pd.DataFrame(results).sort_values(
        ["f1_score", "recall"], ascending=False
    )
    print("Hold-out test results:")
    print(results_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best_name = results_frame.iloc[0]["model"]
    final_model = build_pipeline(str(best_name))
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_PATH)
    print(f"\nSelected model: {best_name}")
    print(f"Saved final model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
