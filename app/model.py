"""Model training, persistence and prediction.

Model choice: Multinomial Naive Bayes on binary symptom features.
- Fast, tiny, and works well on small tabular data.
- Only counts symptoms the user DID mention (typing 2 symptoms doesn't mean the other 25
  are absent), which suits partial input better than Bernoulli NB.
- predict_proba gives a probability per condition, shown as the "confidence score".
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from app import config, dataset
from app.symptoms import canonical

log = logging.getLogger("healthtrack.model")


class PredictionError(Exception):
    """Raised when the model cannot produce a prediction for the given input."""


@dataclass
class Prediction:
    condition: str
    confidence: float  # 0..1


@dataclass
class PredictionResult:
    predictions: list[Prediction]
    recognized: list[str]
    unrecognized: list[str]


class SymptomModel:
    def __init__(self, classifier: MultinomialNB, vocabulary: list[str]):
        self.classifier = classifier
        self.vocabulary = vocabulary
        self._index = {name: i for i, name in enumerate(vocabulary)}

    def predict(self, symptoms: list[str], top_k: int = config.TOP_K) -> PredictionResult:
        recognized, unrecognized = [], []
        for raw in symptoms:
            token = canonical(raw)
            if token in self._index:
                if token not in recognized:
                    recognized.append(token)
            else:
                unrecognized.append(raw)
        if not recognized:
            raise PredictionError("No recognised symptoms in input")

        x = np.zeros((1, len(self.vocabulary)))
        for token in recognized:
            x[0, self._index[token]] = 1
        try:
            probs = self.classifier.predict_proba(x)[0]
        except Exception as exc:  # defensive: corrupt model file etc.
            raise PredictionError(str(exc)) from exc

        order = np.argsort(probs)[::-1][:top_k]
        predictions = [Prediction(str(self.classifier.classes_[i]), float(probs[i])) for i in order]
        return PredictionResult(predictions, recognized, unrecognized)


def train(dataset_path: Path | None = None, save_to: Path | None = None) -> dict:
    """Train, evaluate on a held-out split, save model + metrics, return the metrics."""
    dataset_path = dataset_path or config.DATASET_PATH
    if not dataset_path.exists():
        log.info("Dataset missing, generating mock data at %s", dataset_path)
        dataset.generate(dataset_path)
    df = pd.read_csv(dataset_path)
    features = df.drop(columns=[config.LABEL_COLUMN])
    X = features.to_numpy()  # plain arrays: prediction builds numpy vectors without column names
    y = df[config.LABEL_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf = MultinomialNB(alpha=1.0).fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    top3 = float(np.mean([
        label in clf.classes_[np.argsort(p)[::-1][:3]]
        for label, p in zip(y_test, clf.predict_proba(X_test))
    ]))
    metrics = {
        "model": "MultinomialNB(alpha=1.0)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "top3_accuracy": round(top3, 4),
        "per_class": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    # Refit on all data for the shipped model; metrics above come from the held-out split.
    final = MultinomialNB(alpha=1.0).fit(X, y)
    target = save_to or config.model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": final, "vocabulary": list(features.columns)}, target)
    target.with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load(path: Path | None = None) -> SymptomModel:
    bundle = joblib.load(path or config.model_path())
    return SymptomModel(bundle["classifier"], bundle["vocabulary"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    m = train()
    print(f"accuracy={m['accuracy']}  top3_accuracy={m['top3_accuracy']}")
