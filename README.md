# Sentiment Classifier 🎭

> **Proyecto:** Clasificador de sentimientos** (análisis de texto)  
> **Tecnologías principales:** FastAPI, scikit-learn, joblib, Gradio, pytest

---

## 🔎 Resumen
Este repositorio contiene un **servicio de predicción de sentimiento** que expone una API REST (FastAPI) y una **interfaz gráfica simple con Gradio**.  
El núcleo es un pipeline de procesamiento de texto + clasificador (serializado con `joblib`/`.pkl`) que recibe una cadena de texto y devuelve:

- `sentiment`: etiqueta del sentimiento (`positive` / `negative`, según tu modelo).
- `confidence`: probabilidad/confianza (float entre 0.0 y 1.0).

Encontrarás además:
- Un notebook (`classifier/sentiment.ipynb`) con el experimento de entrenamiento.
- Código para levantar la API (`src/main.py`, `src/routes/route.py`).
- Un archivo de modelo y vectorizador (esperados en `model/`).
- Tests con `pytest` en la carpeta `test/`.
- Interfaz rápida en `Interface/gr_interface.py`.

---

## 📁 Estructura (resumida)
```
Sentiment Classifier/
├─ classifier/                 # Notebook de experimentación (entrenamiento, EDA)
│  └─ sentiment.ipynb
├─ Interface/
│  └─ gr_interface.py          # Interfaz Gradio para probar el modelo localmente
├─ model/                      # Modelos serializados (no subir datos sensibles)
│  ├─ sentiment_model.pkl
│  └─ vectorizer.pkl
├─ src/
│  ├─ main.py                  # App FastAPI (entrada)
│  ├─ routes/
│  │  └─ route.py              # Endpoints de predicción (carga modelo/vectorizer)
│  └─ models/
│     └─ message_model.py      # Pydantic request/response models
├─ test/                       # Tests unitarios (pytest)
├─ LICENCE
├─ README.md

```

---

## ⚙️ Requisitos / Instalación

**Recomendado:** crear un entorno virtual.

```bash
# clonar
git clone https://github.com/JUANJO-MDG/Sentiment-Analysis.git
cd "Sentiment Classifier"

# crear y activar entorno (opcional pero recomendado)
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

# instalar dependencias
pip install -r requirements.txt
# - Si no tienes requirements.txt puedes instalar:
# pip install fastapi uvicorn scikit-learn joblib gradio pytest
```

> Si no existe `requirements.txt`, genera uno después de instalar:
> ```bash
> pip freeze > requirements.txt
> ```

---

## 🏁 Ejecutar la API (desarrollo)

```bash
# desde la raíz del proyecto
uvicorn src.main:app --reload
```

- Por defecto la app corre en: `http://127.0.0.1:8000`
- Documentación automática Swagger: `http://127.0.0.1:8000/docs`

### Endpoint principal (predicción)
**POST** `/api/v1/model/predict`

**Request JSON**
```json
{
  "text": "Tu texto aquí para clasificar"
}
```

**Response JSON (ejemplo)**
```json
{
  "sentiment": "positive",
  "confidence": 0.95
}
```

> *Nota:* El Pydantic model (`src/models/message_model.py`) valida que `confidence` sea un float entre 0.0 y 1.0.

---

## 🖥 Ejecutar la interfaz local (Gradio)

```bash
python Interface/gr_interface.py
```

- Esto abre una interfaz web local donde puedes pegar texto y ver la predicción en tiempo real.
- Ideal para demos rápidas sin usar curl o Postman.

---

## 🧠 Entrenar / Regenerar el modelo

El notebook `classifier/sentiment.ipynb` contiene el pipeline de:
1. Carga y limpieza de datos (EDA).
2. Vectorizado (ej. `TfidfVectorizer` o `CountVectorizer`).
3. Entrenamiento (p. ej. `LogisticRegression` / `SVC` / `RandomForest`).
4. Evaluación (accuracy, confusion matrix, classification report).
5. Serialización:
   ```python
   import joblib
   joblib.dump(clf, "model/sentiment_model.pkl")
   joblib.dump(vectorizer, "model/vectorizer.pkl")
   ```

**Sugerencia de datasets**: IMDB, SST, o tus propios datos etiquetados. Asegúrate de balancear clases y normalizar/limpiar texto antes de entrenar.

---

## ✅ Tests

Ejecuta la batería de tests con `pytest`:

```bash
pytest -v
```

Los tests del proyecto cubren:
- `test_main.py` — comprobar arranque básico.
- `test_routes.py` — endpoints y respuestas.
- `test_message_model.py` — validaciones Pydantic.

---

## 🧩 Buenas prácticas y configuración esperada

- Ubica los archivos serializados del modelo en `model/sentiment_model.pkl` y `model/vectorizer.pkl`. `src/routes/route.py` carga estos archivos desde `model/`.
- Evita subir grandes ficheros binarios al repo (usa Git LFS o artefactos externos).
- Si quieres añadir variables configurables, usa `.env` y `python-dotenv` (p. ej. `MODEL_PATH`, `VECT_PATH`, `HOST`, `PORT`).

---

## 🛠️ Docker (opcional - guía rápida)
Crea un `Dockerfile` que instale dependencias y copie `model/` y `src/`. Ejemplo mínimo:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Construir y correr:
```bash
docker build -t sentiment-classifier .
docker run -p 8000:8000 sentiment-classifier
```

---

## 🔍 Depuración y problemas comunes

- **Error al cargar `vectorizer.pkl` o `sentiment_model.pkl`**  
  Asegúrate de que las rutas en `src/routes/route.py` apunten a `model/` y que los ficheros existan. El error típico es `FileNotFoundError`.

- **Respuesta de la API sin `confidence` o con valores inesperados**  
  Revisa que el pipeline devuelva probabilidades (ej. `predict_proba`) y que la conversión al float esté manejada antes de serializar la respuesta.

- **Incompatibilidades de versión**  
  Si usas un entorno distinto al del autor, genera `requirements.txt` y usa ese mismo conjunto de versiones.

---

## 🧭 Arquitectura y flujo (alto nivel)
1. Cliente (curl / Gradio / frontend) envía texto a `/api/v1/model/predict`.
2. FastAPI recibe la request (Pydantic valida la entrada).
3. `src/routes/route.py`:
   - carga `vectorizer.pkl` y `sentiment_model.pkl` (si no están cargados en memoria).
   - transforma el texto con el vectorizer.
   - obtiene la predicción y la probabilidad/confianza.
4. Respuesta JSON con `sentiment` y `confidence`.

---

## ✍️ Contribuciones
Si quieres colaborar:
1. Haz `fork`.
2. Crea una rama de feature: `git checkout -b feat/mi-mejora`.
3. Haz commits claros y descriptivos.
4. Abre un Pull Request explicando los cambios.
5. Añade tests para la nueva funcionalidad.

---

## 📚 Referencias / recursos útiles
- FastAPI docs — para ampliar endpoints y autenticación.
- scikit-learn — pipelines, vectorizers y modelos clásicos.
- Gradio — para crear UIs interactivas de ML en minutos.

---

## 📜 Licencia
Este proyecto incluye un archivo `LICENCE`. Revisa el fichero para confirmar los términos exactos.

---

## ❓ FAQ rápido
**¿Qué etiquetas devuelve el modelo?**  
Depende del entrenamiento: el proyecto parece orientado a `positive` / `negative`. Puedes extenderlo a `neutral` si re-entrenas con 3 clases.

**¿Puedo usarlo con mi frontend?**  
Sí: consume el endpoint POST `/api/v1/model/predict` y procesa la respuesta JSON.

**¿Dónde añado más datos para reentrenar?**  
Usa el notebook en `classifier/sentiment.ipynb` como guía para limpiar datos, vectorizar y reentrenar.

---

## 📬 Créditos
- Autor del repo Juan José.
- Librerías y frameworks de la comunidad (FastAPI, scikit-learn, Gradio, joblib, pytest).
