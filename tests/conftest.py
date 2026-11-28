import pytest
from fastapi.testclient import TestClient

from app import dataset, model as model_module


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("artifacts")
    data_path = d / "symptoms.csv"
    dataset.generate(data_path)
    model_path = d / "model.joblib"
    metrics = model_module.train(data_path, model_path)
    return {"model_path": model_path, "metrics": metrics}


@pytest.fixture()
def client(trained, tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTHTRACK_MODEL_PATH", str(trained["model_path"]))
    monkeypatch.setenv("HEALTHTRACK_DB_PATH", str(tmp_path / "test.db"))
    from app.main import app
    with TestClient(app) as c:
        yield c
