import pytest
from pydantic import ValidationError
from src.models.message_model import SentimentRequest, SentimentResponse

def test_sentiment_request_valid_input():
    """Valida que SentimentRequest acepte texto válido."""
    request = SentimentRequest(text="This is a test movie review.")
    assert request.text == "This is a test movie review."

def test_sentiment_request_empty_text():
    """Valida que SentimentRequest no acepte texto vacío debido a la validación min_length=1."""
    # Con min_length=1, Pydantic rechazará strings vacíos
    with pytest.raises(ValidationError):
        SentimentRequest(text="")

def test_sentiment_request_missing_text():
    """Valida que SentimentRequest lance ValidationError si falta el campo 'text'."""
    with pytest.raises(ValidationError):
        SentimentRequest() # Falta el argumento 'text'

def test_sentiment_response_valid_input():
    """Valida que SentimentResponse acepte entradas válidas."""
    response = SentimentResponse(sentiment="positive", confidence=0.99)
    assert response.sentiment == "positive"
    assert response.confidence == 0.99

def test_sentiment_response_invalid_confidence_high():
    """Valida que SentimentResponse rechace confianza > 1.0."""
    with pytest.raises(ValidationError):
        SentimentResponse(sentiment="positive", confidence=1.01)

def test_sentiment_response_invalid_confidence_low():
    """Valida que SentimentResponse rechace confianza < 0.0."""
    with pytest.raises(ValidationError):
        SentimentResponse(sentiment="negative", confidence=-0.01)

def test_sentiment_response_missing_fields():
    """Valida que SentimentResponse lance ValidationError si faltan campos requeridos."""
    with pytest.raises(ValidationError):
        SentimentResponse(sentiment="positive") # Falta confidence
    with pytest.raises(ValidationError):
        SentimentResponse(confidence=0.5) # Falta sentiment