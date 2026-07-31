# Ask API (FastAPI + OpenAI)

Small FastAPI service that exposes `POST /ask` and answers questions with OpenAI.

## Model note

There is no official `gpt-4.5-mini` model. This API defaults to **`gpt-4.1-mini`**, the closest current mini model. Override with `OPENAI_MODEL` if needed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs: http://localhost:8000/docs

## Endpoints

### `GET /health`

```json
{"status": "ok", "model": "gpt-4.1-mini"}
```

### `POST /ask`

Request:

```json
{
  "question": "What is FastAPI?",
  "system_prompt": "You are a concise technical assistant.",
  "temperature": 0.2,
  "max_tokens": 512
}
```

Only `question` is required. Values are validated (non-empty, length/temperature bounds).

Success response:

```json
{
  "answer": "...",
  "model": "gpt-4.1-mini",
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 24,
    "completion_tokens": 18,
    "total_tokens": 42
  }
}
```

Error response shape:

```json
{
  "error": "validation_error",
  "message": "Request validation failed.",
  "detail": []
}
```

Handled cases include request validation (`422`), missing API key (`503`), auth/rate-limit/timeout/connection failures, and invalid OpenAI payloads (`502`).

## Tests

```bash
pytest -q
```
