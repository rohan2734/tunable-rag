# backend/app.py
import os
import uuid
import hashlib
import json
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import logging

import logging_setup  # your logging config file
logger = logging.getLogger(__name__)

from config import (
    UPLOAD_DIR,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    HF_HOME,
    HF_EMBEDDING_MODEL_MINI_LM,
    HF_EMBEDDING_MODEL_MINI_LM_CACHE,
    HF_EMBEDDING_MODEL_GEMMA300M,
    HF_EMBEDDING_MODEL_GEMMA300M_CACHE,
)

from core.model_spec import ModelSpec, ModelRegistry
from core.ingest_manager import IngestManager

# Routers (retriever and generator)
try:
    # relative import works when running uvicorn from project root as: uvicorn backend.app:app
    from .retriever_api import router as retriever_router
    from .generate_api import router as generate_router
except Exception:
    # fallback absolute import if invoked differently
    from backend.retriever_api import router as retriever_router
    from backend.generate_api import router as generate_router

# ensure upload dir exists
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Tunable RAG (simple)")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Minimal model registry (reads env vars)
registry = ModelRegistry([
    ModelSpec(
        name="mini-lm",
        provider="open_source",
        model_id=HF_EMBEDDING_MODEL_MINI_LM,
        model_cache=os.path.join(HF_HOME, HF_EMBEDDING_MODEL_MINI_LM_CACHE),
        max_input_tokens=512,
        chunk_size_min=64,
        chunk_size_max=512,
        notes="MiniLM local cache recommended"
    ),
    ModelSpec(
        name="gemma-300m",
        provider="open_source",
        model_id=HF_EMBEDDING_MODEL_GEMMA300M,
        model_cache=os.path.join(HF_HOME, HF_EMBEDDING_MODEL_GEMMA300M_CACHE),
        max_input_tokens=2048,
        chunk_size_min=128,
        chunk_size_max=2048,
        notes="Gemma 300M local cache required"
    ),
])

@app.get("/models")
def get_models():
    return registry.list(base_dir=str(PROJECT_ROOT))

class UploadResponse(BaseModel):
    dataset_id: str
    files: List[Dict[str, Any]]

@app.post("/upload", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)):
    dataset_id = str(uuid.uuid4())
    ddir = os.path.join(UPLOAD_DIR, dataset_id)
    os.makedirs(ddir, exist_ok=True)

    file_infos = []
    for up in files:
        contents = await up.read()
        sha = hashlib.sha1(contents).hexdigest()
        file_id = sha
        fname = up.filename
        path = os.path.join(ddir, fname)
        with open(path, "wb") as f:
            f.write(contents)
        info = {"file_id": file_id, "filename": fname, "mime_type": up.content_type, "size": len(contents), "path": path}
        file_infos.append(info)

    # persist file list
    with open(os.path.join(ddir, "files.json"), "w", encoding="utf8") as fh:
        json.dump(file_infos, fh)

    logger.info("Uploaded dataset %s with %d files", dataset_id, len(file_infos))
    return {"dataset_id": dataset_id, "files": file_infos}

class IngestRequest(BaseModel):
    dataset_id: str
    file_ids: List[str]
    chunk_size: int
    chunk_overlap: int
    embedding_model: str

@app.post("/ingest")
def ingest(req: IngestRequest):
    # validate model selection
    spec = registry.get(req.embedding_model)
    if not spec:
        raise HTTPException(status_code=400, detail="unknown model")

    # validate chunk bounds
    if not (spec.chunk_size_min <= req.chunk_size <= spec.chunk_size_max):
        raise HTTPException(status_code=400, detail="chunk_size out of range")
    if not (0 <= req.chunk_overlap < req.chunk_size):
        raise HTTPException(status_code=400, detail="invalid chunk_overlap")

    # load dataset files
    ddir = os.path.join(UPLOAD_DIR, req.dataset_id)
    files_path = os.path.join(ddir, "files.json")
    if not os.path.exists(files_path):
        raise HTTPException(status_code=404, detail="dataset not found")

    file_infos = json.load(open(files_path, "r", encoding="utf8"))
    selected = [f for f in file_infos if f["file_id"] in set(req.file_ids)]
    if not selected:
        raise HTTPException(status_code=400, detail="no matching file_ids found")

    # enforce open-source model cache presence
    if spec.provider == "open_source":
        if not spec.model_cache:
            raise HTTPException(status_code=400, detail=f"Model '{spec.name}' requires a local cache path (model_cache).")
        cache_path = spec.model_cache if os.path.isabs(spec.model_cache) else os.path.join(str(PROJECT_ROOT), spec.model_cache)
        if not os.path.exists(cache_path):
            raise HTTPException(status_code=400, detail=f"Local cache for model '{spec.name}' not found at: {cache_path}")
    else:
        cache_path = None

    manager = IngestManager(
        model_id=spec.model_id,
        provider=spec.provider,
        max_input_tokens=spec.max_input_tokens,
        local_cache_path=cache_path,
    )

    summary = manager.ingest(req.dataset_id, selected, req.chunk_size, req.chunk_overlap, collection_name=CHROMA_COLLECTION)
    logger.info("Ingest summary: %s", summary)

    # ensure collection_name present (canonical)
    if "collection_name" not in summary and "collection_used" in summary:
        summary["collection_name"] = summary["collection_used"]

    return summary

@app.get("/dataset/{dataset_id}/status")
def dataset_status(dataset_id: str):
    p = os.path.join(UPLOAD_DIR, dataset_id, "ingest_meta.json")
    if os.path.exists(p):
        meta = json.load(open(p, "r", encoding="utf8"))
        # Always expose collection_name (canonical)
        if "collection_name" not in meta and "collection_used" in meta:
            meta["collection_name"] = meta["collection_used"]
        return meta
    return {"dataset_id": dataset_id, "status": "not_ingested"}

@app.get("/dataset/{dataset_id}/vectors")
def dataset_vectors(dataset_id: str):
    # simple wrapper: count vectors in Chroma for this dataset (uses metadata 'dataset_id')
    from core.chroma_wrapper import ChromaClientWrapper
    cw = ChromaClientWrapper(persist_path=CHROMA_PERSIST_DIR, collection_name=CHROMA_COLLECTION)
    return {"dataset_id": dataset_id, "count": cw.count_by_dataset(dataset_id)}

# include routers (retriever/generator)
app.include_router(retriever_router)
app.include_router(generate_router)
