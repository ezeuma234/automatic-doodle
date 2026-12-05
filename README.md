# Customer Support Intent Classifier

## Live Demo

**Live API:** https://automatic-doodle-pfb9.onrender.com

**Interactive API Documentation:** https://automatic-doodle-pfb9.onrender.com/docs

Try submitting a customer support message through the `/predict` endpoint and see the model classify its intent.

A machine learning project that classifies customer support messages into predefined categories using Natural Language Processing (NLP).

## Project Overview

This project uses supervised machine learning to identify the intent behind customer messages.

It can classify messages into five categories:

- Delivery
- Billing
- Returns
- Account
- Technical Support

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- Pytest

## Project Structure

```text
automatic-doodle/
├── data/
│   └── intents.csv
├── src/
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ezeuma234/automatic-doodle.git
cd automatic-doodle
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python src/train.py
```

The model will be evaluated and saved as `intent_classifier.joblib`.

## Make Predictions

Run:

```bash
python src/predict.py
```

Enter a customer support message when prompted.

## Run Tests

```bash
python -m pytest -v
```

## Machine Learning Approach

1. Load the customer support dataset.
2. Convert text into numerical features using TF-IDF.
3. Train a Logistic Regression classifier.
4. Evaluate predictions using accuracy and a classification report.
5. Save the trained model using Joblib.

## Limitations

This project currently uses a small educational dataset. Its evaluation results are preliminary and should not be interpreted as production-level model performance.

## Future Improvements

- Expand the training dataset.
- Improve model evaluation using cross-validation.
- Build a REST API using FastAPI.
- Deploy the model for online predictions.

## Author

**Eze Uma Eileen**

Aspiring AI Engineer | Python Developer

## API Usage

This project includes a REST API built with FastAPI.

### Run the API locally

First, train the model:

```bash
python src/train.py
```

Start the API server:

```bash
uvicorn src.api:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Check API status |
| POST | /predict | Predict customer message intent |

### Example Request

```json
{
  "message": "I was charged twice for my order"
}
```

### Example Response

```json
{
  "message": "I was charged twice for my order",
  "predicted_intent": "billing"
}
```

## Deployment

The application can be deployed on Render.

**Build command:**

```bash
pip install -r requirements.txt && python src/train.py
```

**Start command:**

```bash
uvicorn src.api:app --host 0.0.0.0 --port $PORT
```