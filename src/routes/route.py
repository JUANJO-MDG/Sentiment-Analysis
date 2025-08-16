import joblib as jb
import os
from fastapi import APIRouter, HTTPException
from src.models.message_model import SentimentRequest, SentimentResponse

router = APIRouter(prefix="/model", tags=["Model"])

# Carga segura del modelo y vectorizador
def load_artifacts():
    """Carga el modelo y vectorizador desde archivos .pkl."""
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(project_root, 'model', 'sentiment_model.pkl')
        vectorizer_path = os.path.join(project_root, 'model', 'vectorizer.pkl')
        
        model = jb.load(model_path)
        vectorizer = jb.load(vectorizer_path)
        return model, vectorizer
    except Exception as e:
        raise RuntimeError(f"Error loading artifacts: {str(e)}")

model, vectorizer = load_artifacts()

@router.post("/predict", response_model=SentimentResponse)
async def predict(request: SentimentRequest):
    """
    Predice el sentimiento de un texto usando un modelo de ML.

    Args:
        request (SentimentRequest): Objeto con el texto a analizar.

    Returns:
        SentimentResponse: Objeto con el sentimiento y confianza.

    Raises:
        HTTPException: Si hay un error en la predicción.
    """
    try:
        text = [request.text]
        text_vectorized = vectorizer.transform(text)
        sentiment = model.predict(text_vectorized)
        confidence = model.predict_proba(text_vectorized).max()
        
        sentiment_label = "positive" if sentiment[0] == 1 else "negative"
        return SentimentResponse(sentiment=sentiment_label, confidence=round(float(confidence), 2))
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")