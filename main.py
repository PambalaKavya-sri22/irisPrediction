import joblib
import pickle
import numpy as np

from pathlib import Path
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

main = FastAPI(title="Iris Flower Prediction")

BASE_DIR = Path(__file__).resolve().parent

# Load trained ML model
pipeline=joblib.load(BASE_DIR / "iris.pipeline.pkl")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

main.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)

flower_names = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}


@main.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": None, "error": None}
    )


@main.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    try:
        body = (await request.body()).decode("utf-8")
        data = parse_qs(body)

        features = [
            float(data["sepal_length"][0]),
            float(data["sepal_width"][0]),
            float(data["petal_length"][0]),
            float(data["petal_width"][0])
        ]

        input_data = np.array([features])

        result = model.predict(input_data)[0]

        # Convert prediction into flower name
        prediction = flower_names.get(
            int(result), str(result)
        )

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": prediction,
                "error": None
            }
        )

    except (ValueError, KeyError, IndexError):
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": None,
                "error": "Please enter valid numerical values."
            }
        )

    except Exception:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": None,
                "error": "Prediction failed. Please check your model."
            }
        )