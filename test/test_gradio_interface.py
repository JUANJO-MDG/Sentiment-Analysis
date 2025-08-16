# tests/test_gradio_interface.py
import pytest
import requests
import time
from unittest.mock import patch, MagicMock
import os
import sys

# Ajustar el sys.path para que pueda encontrar src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

API_BASE_URL = "http://127.0.0.1:8000"
PREDICT_ENDPOINT = f"{API_BASE_URL}/api/v1/model/predict" # Tu endpoint real de la API

@pytest.fixture(scope="module", autouse=True)
def api_running_fixture():
    """
    Fixture para asegurar que la API está corriendo antes de ejecutar los tests.
    """
    print(f"\nEsperando que la API se inicie en {API_BASE_URL}...")
    # Intentar conectar varias veces, con un retardo
    for _ in range(10): # Intentar 10 veces
        try:
            response = requests.get(API_BASE_URL)
            response.raise_for_status() # Lanza HTTPError para 4xx/5xx
            print("API está corriendo y accesible.")
            yield # La API está lista, ejecutar los tests
            return
        except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError) as e:
            print(f"API no lista todavía, reintentando... ({e})")
            time.sleep(1) # Esperar 1 segundo antes de reintentar
    pytest.fail(f"La API no pudo iniciarse o no está accesible en {API_BASE_URL} después de varios intentos. "
                 "Por favor, asegúrate de que esté ejecutándose en otra terminal con: "
                 "'uvicorn src.main:app --host 0.0.0.0 --port 8000'")


# --- Lógica de la interfaz Gradio ---

# Ejemplo de una función que podría estar en gr_interface.py
def get_sentiment_from_api_for_gradio(text_input: str) -> str:
    """
    Simula la función que tu interfaz Gradio usaría para llamar a la API
    y formatear la respuesta.
    """
    # Handle non-string inputs gracefully
    if not isinstance(text_input, str):
        return f"Error de entrada: Se esperaba texto, pero se recibió {type(text_input).__name__}. Por favor, ingresa texto válido."
    
    if not text_input.strip():
        return "Por favor, ingresa un texto para analizar." # Mensaje de error de UI

    try:
        response = requests.post(PREDICT_ENDPOINT, json={"text": text_input})
        response.raise_for_status() # Levanta HTTPError para 4xx/5xx

        data = response.json()
        sentiment = data.get("sentiment", "N/A")
        confidence = data.get("confidence", 0.0)

        return f"Sentimiento: {sentiment.capitalize()} (Confianza: {confidence:.2f})"
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code
        if status_code == 422:
            detail = e.response.json().get("detail", "Error de validación")
            return f"Error de entrada: {detail}. Por favor, verifica el texto."
        else:
            return f"Error de la API ({status_code}): {e.response.json().get('detail', 'Error desconocido')}"
    except requests.exceptions.ConnectionError as e:
        return f"Error de conexión con la API: {e}. Asegúrate de que la API esté corriendo."
    except Exception as e:
        return f"Ocurrió un error inesperado: {e}"


# --- Pruebas para la Lógica de la Interfaz Gradio ---
def test_gradio_interface_positive_input():
    """
    Verifica que la interfaz procesa una entrada positiva y muestra el resultado esperado.
    """
    result_string = get_sentiment_from_api_for_gradio("This is an absolutely fantastic movie, I love it!")
    assert "Sentimiento: Positive" in result_string
    assert "Confianza: " in result_string # Verificar que la confianza también se muestra

def test_gradio_interface_negative_input():
    """
    Verifica que la interfaz procesa una entrada negativa y muestra el resultado esperado.
    """
    result_string = get_sentiment_from_api_for_gradio("This was a terrible film, I hated every minute.")
    assert "Sentimiento: Negative" in result_string
    assert "Confianza: " in result_string

def test_gradio_interface_empty_input():
    """
    Verifica que la interfaz maneja la entrada vacía y muestra el mensaje de error de UI.
    """
    result_string = get_sentiment_from_api_for_gradio("")
    assert "Por favor, ingresa un texto para analizar." in result_string

def test_gradio_interface_api_error_handling_invalid_data():
    """
    Verifica que la interfaz maneja datos inválidos (tipo incorrecto) apropiadamente.
    """
    response_string = get_sentiment_from_api_for_gradio(123) # Envía un int en lugar de str
    assert "Error de entrada" in response_string
    assert "Se esperaba texto" in response_string
    assert "int" in response_string  # Should mention the received type
