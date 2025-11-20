from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

# Load the saved TabNet model
model = joblib.load("tabnet_model.pkl")

# Define the expected input structure
class InputData(BaseModel):
    features: list

# Create the FastAPI app
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Welcome! TabNet Titanic Model API is running."}

@app.post("/predict")
def predict(data: InputData):
    input_array = np.array(data.features).reshape(1, -1)
    prediction = model.predict(input_array)
    return {"prediction": int(prediction[0])}
