import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.inference.anomaly_detector import AnomalyDetector
from src.utils.visualization import build_heatmap, encode_image_base64
from api.schemas import DetectionResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

detector: Optional[AnomalyDetector] = None


def _load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    cfg = _load_config()
    model_path = cfg["api"]["model_path"]
    if Path(model_path).exists():
        detector = AnomalyDetector(
            model_path=model_path,
            image_size=cfg["model"]["image_size"],
            threshold=cfg["inference"].get("threshold"),
        )
    else:
        logger.warning(f"No checkpoint at {model_path} — run scripts/train.py first")
    yield


app = FastAPI(
    title="Visual Anomaly Detection API",
    description="Upload an image to detect surface defects via autoencoder reconstruction error.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=detector is not None,
        device=str(detector.device) if detector else "none",
        threshold_set=detector is not None and detector.threshold is not None,
    )


@app.post("/detect", response_model=DetectionResponse)
async def detect(file: UploadFile = File(...)):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not ready — run train.py first.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    data = await file.read()
    image = Image.open(io.BytesIO(data))
    result = detector.predict(image)

    heatmap = build_heatmap(result["error_map"], result["original"])
    is_anomaly = result.get("is_anomaly")

    if is_anomaly is True:
        msg = "anomaly detected"
    elif is_anomaly is False:
        msg = "normal"
    else:
        msg = "score computed (set threshold to enable classification)"

    return DetectionResponse(
        anomaly_score=result["anomaly_score"],
        is_anomaly=is_anomaly,
        threshold=detector.threshold,
        heatmap_base64=encode_image_base64(heatmap),
        message=msg,
    )
