from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "intent_classifier.joblib"


def predict_intent(message):
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([message])
    return prediction[0]


if __name__ == "__main__":
    message = input("Enter a customer message: ")
    result = predict_intent(message)

    print(f"\nPredicted intent: {result}")