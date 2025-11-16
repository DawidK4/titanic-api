from fastapi import FastAPI, HTTPException
from pathlib import Path
from models.passenger import Passenger
from lib.model import train, predict
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'ml_models'
DATA_DIR = BASE_DIR / 'data'

app = FastAPI(title="Titanic ML API")

@app.get("/", tags=["intro"])
async def index():
    return {"message": "Titanic ML API: train or predict survival"}

@app.post("/train", tags=["model"])
async def train_model_endpoint(data_name: str = "train", model_name: str = "titanic_model"):
    data_file = DATA_DIR / f"{data_name}.csv"
    model_file = MODEL_DIR / f"{model_name}.pkl"

    if not data_file.exists():
        raise HTTPException(status_code=404, detail=f"Data file {data_file} not found")

    train(str(data_file), str(model_file))
    return {"model_saved": str(model_file)}

@app.post("/predict", tags=["model"])
async def predict_endpoint(passenger: Passenger, model_name: str = "titanic_model"):
    model_file = MODEL_DIR / f"{model_name}.pkl"

    if not model_file.exists():
        raise HTTPException(status_code=404, detail="Model not found")

    survived = predict(passenger.dict(), str(model_file))
    return {"survived": survived}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8008)
