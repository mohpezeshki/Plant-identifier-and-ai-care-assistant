import io
import json
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision.transforms import v2

from src.llm.client import generate_care_plan, load_llm_model
from src.llm.prompts import build_care_prompt
from src.models.cnn import load_pretrained_model
from src.models.prediction import Predictor
from src.utils import get_current_season, is_likely_plant

CNN_MODEL_NAME = "mobile_net_v2"
CNN_MODEL_PATH = "./results/models/mobilenet_v2/mobile_net_v2_best_model.pt"
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct")
DEFAULT_LOCATION = "Ljubljana, Slovenia"
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "static")

PRED_TRANSFORM = v2.Compose([
    v2.Resize(256, antialias=True),
    v2.CenterCrop(224),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading CNN model '{CNN_MODEL_NAME}' from {CNN_MODEL_PATH} ...")
    cnn_model, class_idx = load_pretrained_model(CNN_MODEL_NAME, CNN_MODEL_PATH)
    state["predictor"] = Predictor(model=cnn_model, class_idx=class_idx, transform=PRED_TRANSFORM)
    print("CNN model loaded.")

    print(f"Loading LLM model '{LLM_MODEL_NAME}' ...")
    llm_model, tokenizer = load_llm_model(LLM_MODEL_NAME)
    state["llm_model"] = llm_model
    state["tokenizer"] = tokenizer
    print("LLM model loaded. API ready to serve requests.")

    yield
    state.clear()


app = FastAPI(title="Plant Identifier & AI Care Assistant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ready" if "predictor" in state else "loading"}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/identify")
async def identify_plant(
    image: UploadFile = File(...),
    location: str = Form(DEFAULT_LOCATION),
):
    if "predictor" not in state:
        raise HTTPException(status_code=503, detail="Models are still loading, please retry shortly.")

    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {image.content_type}")

    raw_bytes = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes))
        pil_image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")

    async def event_stream():
        predictor: Predictor = state["predictor"]
        try:
            top_3_predictions = await run_in_threadpool(predictor.predict, pil_image, 3)
        except Exception as e:
            yield _sse("error", {"detail": f"Failed to classify image: {e}"})
            return

        predictions_payload = [
            {"label": label, "probability": float(prob)} for label, prob in top_3_predictions
        ]
        yield _sse("predictions", {"predictions": predictions_payload})

        if not is_likely_plant(top_3_predictions):
            yield _sse("not_plant", {
                "predictions": predictions_payload,
                "message": (
                    "This doesn't look like one of the plants we recognize. "
                    "Try a clearer, closer photo of the plant."
                ),
            })
            return

        prediction_data = {
            "top3_predictions": top_3_predictions,
            "user_location": location or DEFAULT_LOCATION,
            "current_season": get_current_season(),
        }
        messages = build_care_prompt(prediction_data)

        try:
            parsed, _ = await run_in_threadpool(
                generate_care_plan, state["llm_model"], state["tokenizer"], messages
            )
        except (ValueError, RuntimeError) as e:
            yield _sse("error", {"detail": f"LLM failed to produce a valid care plan: {e}"})
            return

        yield _sse("done", {"predictions": predictions_payload, "care_plan": parsed})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
