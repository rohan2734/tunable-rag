# backend/app.py
import logging_setup
import logging
import os, uuid, hashlib, json
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import redis

from config import UPLOAD_DIR, REDIS_URL  # remove OPENAI_API_KEY if unused

os.makedirs(UPLOAD_DIR, exist_ok=True)

redisClient = redis.Redis.from_url(REDIS_URL, decode_responses=True)

app = FastAPI(title="Tunable RAG")

logger = logging.getLogger(__name__)

MODEL_REGISTRY = [
    {
        "name": "embedding-gemma300M",
        "provider": "open_source",
        "max_input_tokens": 2048,
        "chunk_size_min": 128,
        "chunk_size_max": 2048,
        "price_per_1k_tokens": 0.0,
        "notes": "local HF model (if installed)"
    },
]


@app.get("/models")
def get_models():
    return MODEL_REGISTRY


class UploadResponse(BaseModel):
    dataset_id: str
    files: List[Dict[str, Any]]


@app.post("/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)):
    dataset_id = str(uuid.uuid4())
    ddir = os.path.join(UPLOAD_DIR, dataset_id)
    os.makedirs(ddir, exist_ok=True)

    file_infos = []
    for uploadFile in files:
        contents = await uploadFile.read()  # bytes
        sha = hashlib.sha1(contents).hexdigest()
        file_id = sha
        filename = uploadFile.filename
        path = os.path.join(ddir, filename)
        with open(path, "wb") as f:
            f.write(contents)
        info = {
            "file_id": file_id,
            "filename": filename,
            "mime_type": uploadFile.content_type,
            "size": len(contents),
            "path": path
        }
        file_infos.append(info)

    redisClient.hset(f"dataset:{dataset_id}", mapping={"files": json.dumps(file_infos), "status": "uploaded"})
    logger.info(f"upload dataset_id: {dataset_id},files:{file_infos}")
    return {"dataset_id": dataset_id, "files": file_infos}


class IngestRequest(BaseModel):
    dataset_id: str
    file_ids: List[str]
    chunk_size: int
    chunk_overlap: int
    embedding_model: str


@app.post("/ingest")
def ingest(req: IngestRequest):
    model = next((m for m in MODEL_REGISTRY if m["name"] == req.embedding_model), None)
    if not model:
        raise HTTPException(status_code=400, detail="unknown model")
    if not (model["chunk_size_min"] <= req.chunk_size <= model["chunk_size_max"]):
        raise HTTPException(status_code=400, detail="chunk_size out of range for model")
    if not (0 <= req.chunk_overlap < req.chunk_size):
        raise HTTPException(status_code=400, detail="invalid chunk_overlap")

    from workers.tasks import extract_and_chunk
    logger.info(f"ingest extract_and_chunk ingestRequest {req}")
    task = extract_and_chunk.delay(req.dataset_id, req.file_ids, req.chunk_size, req.chunk_overlap, req.embedding_model)

    redisClient.hset(f"ingest:{req.dataset_id}", mapping={"task_id": task.id, "state": "queued"})
    return {"task_id": task.id}


@app.get("/task/{task_id}")
def task_status(task_id: str):
    from celery.result import AsyncResult
    from workers.celery_app import celery_app
    res = AsyncResult(task_id, app=celery_app)
    info = {"task_id": task_id, "state": res.state}
    try:
        if res.info and isinstance(res.info, dict):
            info.update(res.info)
    except Exception:
        pass
    return info
