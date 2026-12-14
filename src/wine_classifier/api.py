"""HTTP API and local HTML application."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .data import schema
from .model import Predictor

Value = Annotated[FiniteFloat, Field(ge=0, le=10000)]
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: list[Value] = Field(min_length=13, max_length=13)


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    directory = artifact_dir or Path(os.environ.get("WINE_ARTIFACT_DIR", "artifacts"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor(directory)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Model unavailable. Run: poetry run wine-classifier train")
        yield

    app = FastAPI(title="Wine Classifier", version="0.1.0", lifespan=lifespan)
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    def predictor() -> Predictor:
        model = app.state.predictor
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Модель не готова. Выполните poetry run wine-classifier train "
                "и перезапустите сервис.",
            )
        return model

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_id": predictor().report["model_id"]}

    @app.get("/metadata")
    def metadata():
        return {**schema(), "metrics": predictor().report}

    @app.post("/predict")
    def predict(request: PredictionRequest):
        return predictor().predict(request.values)

    return app


app = create_app()
