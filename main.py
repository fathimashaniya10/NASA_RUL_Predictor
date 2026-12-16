from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from predict import predict_rul

app = FastAPI()

class EngineData(BaseModel):
    data: list[dict]

@app.get("/")
def home():
    return {"message": "NASA RUL Prediction API is running!"}

@app.post("/predict")
def predict(data: EngineData):

    try:
        engine_df = pd.DataFrame(data.data)

        prediction = predict_rul(engine_df)

        return {
            "predicted_rul": round(prediction, 2),
            "unit": "cycles"
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))