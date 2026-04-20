# Docker Deployment

NLI classification API using MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.

## Build

```bash
docker build -t anli-nli-api .
```

Note: The build downloads the model (~700MB) and bakes it into the image so startup is fast.

## Run

```bash
docker run -p 8000:8000 anli-nli-api
```

The API will be available at http://localhost:8000.

## Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{"status": "ok", "model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"}
```

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"premise": "The park was planned to open in January 2013.", "hypothesis": "The park never opened."}'
```

Response:
```json
{
  "label": "neutral",
  "confidence": 0.6234,
  "scores": {
    "entailment": 0.1523,
    "neutral": 0.6234,
    "contradiction": 0.2243
  }
}
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '[
    {"premise": "The cat sat on the mat.", "hypothesis": "An animal is on the mat."},
    {"premise": "It is raining outside.", "hypothesis": "The weather is sunny."}
  ]'
```

### Interactive Docs

Open http://localhost:8000/docs for the Swagger UI where you can test the API interactively.

## Model Info

- **Model:** MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (184M params)
- **Task:** 3-way NLI (entailment, neutral, contradiction)
- **Test F1 on ANLI R2:** 54.5% (zero-shot)
