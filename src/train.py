from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score


# Locate the project files
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "intents.csv"
MODEL_PATH = ROOT / "intent_classifier.joblib"


def train_model():

    # Load the dataset
    data = pd.read_csv(DATA_PATH)

    X = data["text"]
    y = data["intent"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build the machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Evaluate the model
    predictions = model.predict(X_test)

    print("Model Accuracy:", accuracy_score(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Save the trained model
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")


if __name__ == "__main__":
    train_model()