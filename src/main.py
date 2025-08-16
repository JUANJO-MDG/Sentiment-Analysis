import uvicorn
from fastapi import FastAPI
from src.routes.route import router

app = FastAPI(
    title="Sentiment Analysis API",
    description="API para clasificar sentimientos de reseñas de películas.",
    version="1.0.0"
)

app.include_router(router=router, prefix="/api/v1", tags=["Model"])

@app.get("/", tags=["Root"])
async def root():
    """Endpoint de bienvenida."""
    return {"message": "Welcome to the Sentiment Analysis API!"}

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True  # Opcional: Recarga automática en desarrollo
    )
