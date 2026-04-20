"""
ANLI R2 NLI Inference API
Model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
"""
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import os
import time

app = FastAPI(
    title="ANLI R2 NLI Classifier",
    description="3-way NLI classification (entailment, neutral, contradiction) using DeBERTa-v3-base",
    version="1.0.0",
)

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
LABEL_NAMES = ["entailment", "neutral", "contradiction"]

# Global model and tokenizer (loaded once at startup)
model = None
tokenizer = None


@app.on_event("startup")
def load_model():
    global model, tokenizer
    print(f"Loading model: {MODEL_NAME}")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    print(f"Model loaded in {time.time() - start:.1f}s")


class NLIRequest(BaseModel):
    premise: str
    hypothesis: str

    class Config:
        json_schema_extra = {
            "example": {
                "premise": "The park was planned to open in January 2013.",
                "hypothesis": "The park never opened."
            }
        }


class NLIResponse(BaseModel):
    label: str
    confidence: float
    scores: dict


class HealthResponse(BaseModel):
    status: str
    model: str


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if model is not None else "loading",
        model=MODEL_NAME,
    )


@app.post("/predict", response_model=NLIResponse)
def predict(request: NLIRequest):
    inputs = tokenizer(
        request.premise,
        request.hypothesis,
        max_length=256,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]

    pred_idx = probs.argmax().item()
    scores = {name: round(float(probs[i]), 4) for i, name in enumerate(LABEL_NAMES)}

    return NLIResponse(
        label=LABEL_NAMES[pred_idx],
        confidence=round(float(probs[pred_idx]), 4),
        scores=scores,
    )


@app.post("/predict_batch")
def predict_batch(requests: list[NLIRequest]):
    premises = [r.premise for r in requests]
    hypotheses = [r.hypothesis for r in requests]

    inputs = tokenizer(
        premises,
        hypotheses,
        max_length=256,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)

    results = []
    for i in range(len(requests)):
        pred_idx = probs[i].argmax().item()
        scores = {name: round(float(probs[i][j]), 4) for j, name in enumerate(LABEL_NAMES)}
        results.append(NLIResponse(
            label=LABEL_NAMES[pred_idx],
            confidence=round(float(probs[i][pred_idx]), 4),
            scores=scores,
        ))

    return results
