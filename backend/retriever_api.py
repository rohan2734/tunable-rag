# backend/retriever_api.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import logging
import time

from core.retriever import Retriever, RetrievalResult
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    dataset_id: str = "default_dataset"
    model_id: str
    collection_name: str
    k: int = 5
    fetch_k: int = 50
    use_mmr: bool = True
    lambda_mult: float = 0.3
    return_raw_candidates: bool = False


@router.post("/query")
def query_endpoint(req: QueryRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")
    if not req.model_id or not req.model_id.strip():
        raise HTTPException(status_code=400, detail="model_id is required")
    if not req.collection_name or not req.collection_name.strip():
        raise HTTPException(status_code=400, detail="collection_name is required")

    start_total = time.time()

    try:
        retriever = Retriever(
            chroma_persist=CHROMA_PERSIST_DIR,
            chroma_collection=req.collection_name,
            embedding_model=req.model_id,
        )
    except Exception as e:
        logger.exception("Failed to initialize retriever: %s", e)
        raise HTTPException(status_code=500, detail=f"failed init retriever: {e}")

    try:
        t0 = time.time()
        res: RetrievalResult = retriever.retrieve(
            query=req.query,
            dataset_id=req.dataset_id,
            model_id=req.model_id,
            k=req.k,
            fetch_k=req.fetch_k,
            use_mmr=req.use_mmr,
            lambda_mult=req.lambda_mult,
            return_raw_candidates=req.return_raw_candidates,
        )
        t1 = time.time()
    except Exception as e:
        logger.exception("Retrieval failed: %s", e)
        raise HTTPException(status_code=500, detail=f"retrieval failed: {e}")

    total_ms = (time.time() - start_total) * 1000.0
    resp = {
        "query": req.query,
        "dataset_id": req.dataset_id,
        "model_id": req.model_id,
        "collection_name": req.collection_name,
        "k": req.k,
        "fetch_k": req.fetch_k,
        "use_mmr": req.use_mmr,
        "lambda_mult": req.lambda_mult,
        "timings_ms": {
            "embed_ms": getattr(res, "embed_ms", None),
            "db_fetch_ms": getattr(res, "db_fetch_ms", None),
            "postprocess_ms": getattr(res, "postprocess_ms", None),
            "total_ms": total_ms,
        },
        "results": [
            {
                "id": c.get("id"),
                "score": c.get("score"),
                "metadata": c.get("metadata"),
                "document": c.get("document"),
                "source": c.get("source"),
            }
            for c in res.final_candidates
        ],
        "raw_candidates_count": len(res.raw_candidates) if getattr(res, "raw_candidates", None) else 0,
    }
    if req.return_raw_candidates:
        resp["raw_candidates"] = [
            {
                "id": c.get("id"),
                "score": c.get("score"),
                "metadata": c.get("metadata"),
                "document": c.get("document"),
            }
            for c in (res.raw_candidates or [])
        ]

    return resp
