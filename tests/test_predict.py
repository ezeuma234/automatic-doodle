from src.predict import predict_intent


def test_delivery_message():
    result = predict_intent("Where is my package?")
    assert result == "delivery"


def test_billing_message():
    result = predict_intent("I was charged twice")
    assert result == "billing"


def test_returns_message():
    result = predict_intent("I want to return this item")
    assert result == "returns"