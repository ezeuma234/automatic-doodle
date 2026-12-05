from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "intent_classifier.joblib"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Customer Support Intent Classifier API",
    description="An NLP API that predicts the intent of customer support messages.",
    version="1.0.0"
)


class MessageRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {
        "message": "Customer Support Intent Classifier API is running!"
    }


@app.post("/predict")
def predict(request: MessageRequest):
    prediction = model.predict([request.message])

    return {
        "message": request.message,
        "predicted_intent": prediction[0]
    }