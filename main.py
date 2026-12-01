"""FastAPI application serving the census salary classifier."""
from typing import Dict

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.config import (
    CAT_FEATURES,
    ENCODER_PATH,
    LB_PATH,
    MODEL_PATH,
)
from starter.ml.data import process_data
from starter.ml.model import inference, load_artifact


class CensusRecord(BaseModel):
    """Census attributes of one person. Hyphenated CSV column names are
    accepted through field aliases."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "age": 37,
                    "workclass": "Private",
                    "fnlgt": 178356,
                    "education": "HS-grad",
                    "education-num": 10,
                    "marital-status": "Married-civ-spouse",
                    "occupation": "Prof-specialty",
                    "relationship": "Husband",
                    "race": "White",
                    "sex": "Male",
                    "capital-gain": 0,
                    "capital-loss": 0,
                    "hours-per-week": 40,
                    "native-country": "United-States",
                }
            ]
        },
    )

    age: int = Field(..., examples=[37])
    workclass: str = Field(..., examples=["Private"])
    fnlgt: int = Field(..., examples=[178356])
    education: str = Field(..., examples=["HS-grad"])
    education_num: int = Field(..., alias="education-num", examples=[10])
    marital_status: str = Field(
        ..., alias="marital-status", examples=["Married-civ-spouse"]
    )
    occupation: str = Field(..., examples=["Prof-specialty"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(..., alias="capital-gain", examples=[0])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[40])
    native_country: str = Field(
        ..., alias="native-country", examples=["United-States"]
    )


class Prediction(BaseModel):
    """Model output."""

    prediction: str = Field(..., examples=[">50K"])


app = FastAPI(
    title="Census Income Classifier",
    description="Predicts whether a person earns more than $50K per year.",
    version="1.0.0",
)

model = load_artifact(MODEL_PATH)
encoder = load_artifact(ENCODER_PATH)
lb = load_artifact(LB_PATH)


@app.get("/")
async def welcome() -> Dict[str, str]:
    """Return a greeting."""
    return {"message": "Welcome to the Census Income Classifier API!"}


@app.post("/model")
async def predict(record: CensusRecord) -> Prediction:
    """Run model inference on a single census record."""
    df = pd.DataFrame([record.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        df,
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    pred = inference(model, X)
    label = lb.inverse_transform(pred)[0]
    return Prediction(prediction=str(label))
