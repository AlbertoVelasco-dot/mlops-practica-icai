import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from pydantic import BaseModel

# Contador de predicciones por especie, expuesto en /metrics para Prometheus
PREDICTION_COUNTER = Counter(
    "iris_prediction_count",
    "Contador de predicciones del modelo Iris por especie",
    ["species"],
)
SPECIES_MAP = {0: "setosa", 1: "versicolor", 2: "virginica"}

# Cargar el modelo entrenado
try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    print(
        "Error: 'model.pkl' no encontrado. Por favor, asegúrate de haber ejecutado el script de entrenamiento."
    )
    model = None

# Inicializar la aplicación FastAPI
app = FastAPI(title="API de Predicción del Modelo Iris")


# Esquema de los datos de entrada
class PredictionRequest(BaseModel):
    features: list[float]


# Esquema de la respuesta
class PredictionResponse(BaseModel):
    prediction: int


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Modelo no cargado. Por favor, entrene el modelo primero.",
        )

    try:
        # Los datos de la petición ya llegan validados por Pydantic
        features = np.array(request.features).reshape(1, -1)

        # Realizar la predicción
        prediction = model.predict(features)
        prediction_int = int(prediction[0])

        # Incrementar el contador de la especie predicha
        species = SPECIES_MAP.get(prediction_int, "unknown")
        PREDICTION_COUNTER.labels(species=species).inc()

        # Devolver la predicción en formato JSON
        return {"prediction": prediction_int}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
