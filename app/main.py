import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config, model as model_module, storage
from app.model import PredictionError
from app.schemas import PredictOut, SymptomsIn

log = logging.getLogger("healthtrack")

DISCLAIMER = (
    "HealthTrack AI is a demo built on mock data. It is not medical advice. "
    "See a healthcare provider for diagnosis and treatment."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        if not config.model_path().exists():
            log.info("No trained model found, training one now")
            model_module.train()
        app.state.model = model_module.load()
    except Exception:  # app still starts; /api/predict reports the failure gracefully
        log.exception("Could not load model")
    yield


app = FastAPI(title="HealthTrack AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


def _clean_symptoms(payload: SymptomsIn) -> list[str]:
    symptoms = [s.strip() for s in payload.symptoms if s and s.strip()]
    if not symptoms:
        raise HTTPException(400, config.MSG_NO_SYMPTOMS)
    if len(symptoms) > config.MAX_SYMPTOMS:
        raise HTTPException(400, f"Please enter at most {config.MAX_SYMPTOMS} symptoms")
    if any(len(s) > config.MAX_SYMPTOM_LENGTH for s in symptoms):
        raise HTTPException(400, f"Each symptom must be under {config.MAX_SYMPTOM_LENGTH} characters")
    return symptoms


def _predict(symptoms: list[str]) -> PredictOut:
    model = app.state.model
    if model is None:
        raise HTTPException(503, config.MSG_CANNOT_PREDICT)
    try:
        result = model.predict(symptoms)
    except PredictionError as exc:
        log.warning("Prediction failed: %s", exc)
        raise HTTPException(422, config.MSG_CANNOT_PREDICT)
    return PredictOut(
        predictions=[{"condition": p.condition, "confidence": round(p.confidence, 4)}
                     for p in result.predictions],
        recognized=result.recognized,
        unrecognized=result.unrecognized,
        disclaimer=DISCLAIMER,
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/results", include_in_schema=False)
def results_page():
    return FileResponse(config.STATIC_DIR / "results.html")


@app.get("/api/symptoms")
def list_symptoms():
    if app.state.model is None:
        raise HTTPException(503, config.MSG_CANNOT_PREDICT)
    return {"symptoms": app.state.model.vocabulary}


@app.post("/api/predict", response_model=PredictOut)
def predict(payload: SymptomsIn):
    return _predict(_clean_symptoms(payload))


@app.post("/api/results", status_code=201)
def save_result(payload: SymptomsIn):
    """Re-runs the prediction server-side so clients cannot store forged results."""
    out = _predict(_clean_symptoms(payload))
    new_id = storage.save_result(out.recognized, [p.model_dump() for p in out.predictions])
    return {"id": new_id}


@app.get("/api/results")
def saved_results():
    return {"results": storage.list_results()}
