from pydantic import BaseModel, field_validator

from app.symptoms import split_input


class SymptomsIn(BaseModel):
    """Accepts either a list of symptoms or one comma-separated string."""
    symptoms: list[str] = []

    @field_validator("symptoms", mode="before")
    @classmethod
    def _coerce(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return split_input(value)
        return value


class PredictionOut(BaseModel):
    condition: str
    confidence: float


class PredictOut(BaseModel):
    predictions: list[PredictionOut]
    recognized: list[str]
    unrecognized: list[str]
    disclaimer: str
