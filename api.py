"""Local batch inference service. Each image uses 64 row-major intensities."""
from typing import Annotated, Literal
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np
from engine import Recognizer

app = FastAPI(title="ReviewLab", version="1.0")
model = Recognizer()
Pixel = Annotated[int, Field(ge=0, le=255, strict=True)]
Scan = Annotated[list[Pixel], Field(min_length=64, max_length=64)]


class Batch(BaseModel):
    images: list[Scan] = Field(min_length=1, max_length=512)
    review_fraction: float = Field(ge=0, le=1)
    policy: Literal["support", "conf", "hybrid"] = "support"


@app.get("/")
def home():
    return FileResponse("ReviewLab.html")


@app.post("/triage")
def triage(batch: Batch):
    pred, conf, vote, hybrid, support = model.predict(np.array(batch.images) / 255.)
    scores = dict(support=1-support, conf=1-conf, hybrid=hybrid)[batch.policy]
    k = int(len(pred) * batch.review_fraction)
    order = np.argsort(-scores, kind="stable")
    return {"policy": batch.policy, "review_count": k, "ranked": [
        dict(index=int(i), digit=int(pred[i]), confidence=float(conf[i]),
             neighbor=int(vote[i]), priority=float(scores[i]), review=rank < k)
        for rank, i in enumerate(order)]}
