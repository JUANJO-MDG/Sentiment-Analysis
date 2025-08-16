import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/api/v1/model/predict"

def predict(text: str) -> str:
    """
    Envía una solicitud a la API de FastAPI para predecir el sentimiento de un texto.

    Args:
        text (str): Texto a analizar (ej: "This movie was great!").

    Returns:
        str: Resultado de la predicción o mensaje de error.
    """
    try:
        response = requests.post(API_URL, json={"text": text})
        
        if response.status_code == requests.status_codes.codes.OK:
            prediction = response.json().get("sentiment", "Error")
            confidence = response.json().get("confidence", 0)
            return f"Sentiment: {prediction} (Confidence: {confidence:.2f})"
        else:
            return f"API Error: {response.text}"
    except requests.exceptions.RequestException as e:
        return f"Connection Error: {str(e)}"

# Configuración de la interfaz
interface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Write your review here...", placeholder="Enter your movie review..."),
    outputs=gr.Textbox(label="Result", show_label=False),
    title="🎬 Sentiment Classifier (FastAPI + Gradio)",
    description="Predict if a movie review is positive or negative using ML.",
    examples=[["This movie was amazing!"], ["I hated every minute of it."]],
    theme="default"  # Puedes cambiar a "dark" u otros temas
)

if __name__ == "__main__":
    interface.launch(server_port=7860, share=False)  # Personaliza puerto y sharing