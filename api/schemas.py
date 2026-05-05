from typing import Optional
from pydantic import BaseModel


class DetectionResponse(BaseModel):
    anomaly_score: float
    is_anomaly: Optional[bool] = None
    threshold: Optional[float] = None
    heatmap_base64: str
    message: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    threshold_set: bool
