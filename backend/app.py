# backend/app.py
import os
import logging
import shutil
import uuid
import json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException

from pydantic import BaseModel

from config import (
    UPLOAD_DIR,
    CHROMA_COLLECTION,
    HF_HOME,
    HF_EMBEDDING_MODEL_MINI_LM,
    HF_EMBEDDING_MODEL_MINI_LM_CACHE,
    HF_EMBEDDING_MODEL_GEMMA300M,
    HF_EMBEDDING_MODEL_GEMMA300M_CACHE,
)

from core.ingest_manager import IngestManager
from core.model_spec import ModelSpec, ModelRegistry
from backend.retriever_api import router as retriever_router
from backend.generate_api import router as generate_router

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Tunable RAG (simple)")

# include routers
app.include_router(retriever_router, prefix="/api")
app.include_router(generate_router, prefix="/api")

GLOBAL_DATASET_ID = "default_dataset"


def canonical_collection_name(base_collection: str, dataset_id: str, model_id: str) -> str:
    safe_model = model_id.replace("/", "_")
    return f"{base_collection}_{dataset_id}_{safe_model}"


# explicit, static registry using config values
registry = ModelRegistry(
    [
        ModelSpec(
            name="mini-lm",
            provider="open_source",
            model_id=HF_EMBEDDING_MODEL_MINI_LM,
            model_cache=os.path.join(HF_HOME, HF_EMBEDDING_MODEL_MINI_LM_CACHE),
            max_input_tokens=512,
            chunk_size_min=64,
            chunk_size_max=512,
            notes="MiniLM local cache recommended",
        ),
        ModelSpec(
            name="gemma-300m",
            provider="open_source",
            model_id=HF_EMBEDDING_MODEL_GEMMA300M,
            model_cache=os.path.join(HF_HOME, HF_EMBEDDING_MODEL_GEMMA300M_CACHE),
            max_input_tokens=2048,
            chunk_size_min=128,
            chunk_size_max=2048,
            notes="Gemma 300M local cache required",
        ),
        ModelSpec(
            name="openai-3-small",
            provider="paid",
            model_id="text-embedding-3-small",
            model_cache=None,
            max_input_tokens=8191,
            chunk_size_min=128,
            chunk_size_max=2048,
            price_per_1k_tokens=0.00002,
            notes="OpenAI text-embedding-3-small (paid)",
        ),
    ]
)

# ensure upload dir exists
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Save uploaded file into GLOBAL_DATASET_ID (single-user/demo).
    Persist files.json under dataset dir.
    """
    dataset_id = GLOBAL_DATASET_ID
    dataset_dir = os.path.join(UPLOAD_DIR, dataset_id)
    os.makedirs(dataset_dir, exist_ok=True)

    file_id = uuid.uuid4().hex
    filename = file.filename
    path = os.path.join(dataset_dir, filename)

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    files_json_path = os.path.join(dataset_dir, "files.json")
    files = []
    if os.path.exists(files_json_path):
        try:
            with open(files_json_path, "r", encoding="utf8") as fh:
                files = json.load(fh)
        except Exception:
            files = []

    files.append(
        {
            "file_id": file_id,
            "filename": filename,
            "mime_type": file.content_type,
            "size": os.path.getsize(path),
            "path": path,
        }
    )
    with open(files_json_path, "w", encoding="utf8") as fh:
        json.dump(files, fh, ensure_ascii=False, indent=2)

    logger.info("Uploaded file %s into dataset %s", filename, dataset_id)
    return {"dataset_id": dataset_id, "file_id": file_id, "filename": filename, "path": path}


@app.post("/ingest")
async def ingest(
    dataset_id: str = Form(GLOBAL_DATASET_ID),
    model_id: str = Form(...),
    chunk_size: int = Form(256),
    chunk_overlap: int = Form(0),
):
    """
    Synchronous ingest (single-user demo):
      - validates model + chunk sizes using ModelSpec
      - reads files.json under dataset directory
      - runs IngestManager.ingest(...) and returns summary including canonical collection_name
    """
    spec = registry.get(model_id)
    if not spec:
        raise HTTPException(status_code=400, detail=f"Unknown model_id {model_id}")

    if not (spec.chunk_size_min <= chunk_size <= spec.chunk_size_max):
        raise HTTPException(
            status_code=400,
            detail=f"chunk_size {chunk_size} out of allowed range [{spec.chunk_size_min}, {spec.chunk_size_max}] for model {model_id}",
        )

    if not (0 <= chunk_overlap < chunk_size):
        raise HTTPException(status_code=400, detail="invalid chunk_overlap")

    dataset_dir = os.path.join(UPLOAD_DIR, dataset_id)
    files_path = os.path.join(dataset_dir, "files.json")
    if not os.path.exists(files_path):
        raise HTTPException(status_code=404, detail="dataset not found or no uploaded files")

    with open(files_path, "r", encoding="utf8") as fh:
        file_infos = json.load(fh)

    selected = file_infos  # single-user demo: ingest all files in dataset

    collection_name = canonical_collection_name(CHROMA_COLLECTION, dataset_id, spec.model_id)

    manager = IngestManager(
        model_id=spec.model_id,
        provider=spec.provider,
        max_input_tokens=spec.max_input_tokens,
    )

    summary = manager.ingest(
        dataset_id,
        selected,
        chunk_size,
        chunk_overlap,
        collection_name=collection_name,
    )

    # ensure response contains canonical collection_name
    summary["collection_name"] = collection_name
    logger.info("Ingest summary: %s", summary)
    return summary


@app.get("/dataset/{dataset_id}/status")
async def dataset_status(dataset_id: str):
    """
    Return ingest_meta.json for dataset if present (status + collection_name etc.)
    """
    dataset_dir = os.path.join(UPLOAD_DIR, dataset_id)
    meta_file = os.path.join(dataset_dir, "ingest_meta.json")
    if not os.path.exists(meta_file):
        raise HTTPException(status_code=404, detail="Dataset not found")
    with open(meta_file, "r", encoding="utf8") as fh:
        meta = json.load(fh)
    # normalize key to collection_name if older code used collection_used
    if "collection_used" in meta and "collection_name" not in meta:
        meta["collection_name"] = meta["collection_used"]
    return meta
