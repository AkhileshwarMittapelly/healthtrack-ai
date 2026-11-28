import pytest

from app import model as model_module
from app.model import PredictionError


@pytest.fixture(scope="module")
def model(trained):
    return model_module.load(trained["model_path"])


def test_held_out_accuracy_is_reasonable(trained):
    assert trained["metrics"]["accuracy"] >= 0.75
    assert trained["metrics"]["top3_accuracy"] >= 0.9


def test_predictions_are_sorted_probabilities(model):
    result = model.predict(["fever", "cough"])
    scores = [p.confidence for p in result.predictions]
    assert len(scores) >= 3
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= s <= 1 for s in scores)
    assert sum(scores) <= 1.0 + 1e-9


def test_clinically_sensible_top_result(model):
    assert model.predict(["burning urination", "frequent urination"]).predictions[0].condition == "Urinary Tract Infection"
    assert model.predict(["wheezing", "shortness of breath"]).predictions[0].condition == "Asthma"


def test_synonyms_and_case_are_normalised(model):
    result = model.predict(["  Throwing Up ", "TUMMY ACHE"])
    assert set(result.recognized) == {"vomiting", "abdominal_pain"}


def test_unknown_symptoms_are_reported_not_fatal(model):
    result = model.predict(["fever", "flux capacitor"])
    assert result.recognized == ["fever"]
    assert result.unrecognized == ["flux capacitor"]


def test_only_unknown_symptoms_raises(model):
    with pytest.raises(PredictionError):
        model.predict(["flux capacitor"])
