from pydantic import BaseModel, Field

class SentimentRequest(BaseModel):
    """
    Modelo Pydantic para la solicitud de predicción.
    
    Attributes:
        text (str): Texto a analizar (ej: "The film was boring.").
    """
    text: str = Field(..., min_length=1, example="This movie is fantastic!")

class SentimentResponse(BaseModel):
    """
    Modelo Pydantic para la respuesta de la API.
    
    Attributes:
        sentiment (str): Sentimiento predicho ("positive" o "negative").
        confidence (float): Confianza del modelo (0.0 a 1.0).
    """
    sentiment: str = Field(..., example="positive")
    confidence: float = Field(..., example=0.95, ge=0.0, le=1.0)