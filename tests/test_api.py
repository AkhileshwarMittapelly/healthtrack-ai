def test_empty_symptoms_rejected(client):
    for body in ({"symptoms": []}, {"symptoms": ["", "   "]}, {"symptoms": ""}, {}):
        r = client.post("/api/predict", json=body)
        assert r.status_code == 400
        assert r.json()["detail"] == "Please enter at least one symptom"


def test_predict_returns_at_least_three_conditions(client):
    r = client.post("/api/predict", json={"symptoms": ["fever", "cough", "fatigue"]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) >= 3
    for p in body["predictions"]:
        assert 0 <= p["confidence"] <= 1
    assert body["disclaimer"]


def test_comma_separated_string_is_accepted(client):
    r = client.post("/api/predict", json={"symptoms": "fever, cough"})
    assert r.status_code == 200
    assert r.json()["recognized"] == ["fever", "cough"]


def test_no_recognised_symptoms_gives_graceful_error(client):
    r = client.post("/api/predict", json={"symptoms": ["flux capacitor"]})
    assert r.status_code == 422
    assert r.json()["detail"] == "Unable to predict conditions at this time"


def test_model_unavailable_gives_graceful_error(client):
    client.app.state.model = None
    r = client.post("/api/predict", json={"symptoms": ["fever"]})
    assert r.status_code == 503
    assert r.json()["detail"] == "Unable to predict conditions at this time"


def test_input_limits(client):
    assert client.post("/api/predict", json={"symptoms": ["fever"] * 21}).status_code == 400
    assert client.post("/api/predict", json={"symptoms": ["x" * 51]}).status_code == 400


def test_save_and_list_results(client):
    assert client.get("/api/results").json() == {"results": []}
    r = client.post("/api/results", json={"symptoms": ["fever", "cough"]})
    assert r.status_code == 201
    saved = client.get("/api/results").json()["results"]
    assert len(saved) == 1
    assert saved[0]["id"] == r.json()["id"]
    assert len(saved[0]["predictions"]) >= 3


def test_save_with_bad_input_is_rejected(client):
    assert client.post("/api/results", json={"symptoms": []}).status_code == 400


def test_sql_injection_string_is_harmless(client):
    r = client.post("/api/results", json={"symptoms": ["fever", "'); DROP TABLE results;--"]})
    assert r.status_code == 201
    assert len(client.get("/api/results").json()["results"]) == 1


def test_pages_served(client):
    assert client.get("/").status_code == 200
    assert client.get("/results").status_code == 200
    assert "symptoms" in client.get("/api/symptoms").json()
