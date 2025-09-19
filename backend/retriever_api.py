# backend/retriever_api.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import time
import os
import logging
import numpy as np

from config import CHROMA_PERSIST_DIR, HF_HOME

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)
router = APIRouter()

class QueryRequest(BaseModel):
    query: str
    dataset_id: str = "default_dataset"
    model_id: str            # mandatory: HF model id or local path
    collection_name: str     # mandatory: collection to query
    k: int = 5
    fetch_k: int = 50
    use_mmr: bool = True
    lambda_mult: float = 0.3
    return_raw_candidates: bool = False

def _find_local_cache(model_id: str) -> str:
    """
    Return a local cache path if present under HF_HOME heuristics, else empty string.
    """
    if os.path.exists(model_id):
        return model_id  # direct path
    if HF_HOME:
        candidate = os.path.join(HF_HOME, f"models--{model_id.replace('/','--')}")
        if os.path.exists(candidate):
            return candidate
        alt = os.path.join(HF_HOME, model_id.replace("/","-"))
        if os.path.exists(alt):
            return alt
    return ""

def _cos_sim(a: np.ndarray, b: np.ndarray):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def _mmr_select(query_emb: np.ndarray, candidate_embs: List[np.ndarray], candidate_ids: List[str], candidate_scores: List[float], k: int, lambda_mult: float):
    """
    Return list of indices of selected candidates using MMR
    """
    if len(candidate_embs) == 0:
        return []
    emb_matrix = np.vstack(candidate_embs)  # (n, dim)
    query = query_emb
    n = emb_matrix.shape[0]
    # precompute similarities to query
    sims_to_query = np.array([_cos_sim(query, emb_matrix[i]) for i in range(n)])
    selected = []
    remaining = set(range(n))

    # pick best initial by query similarity
    first = int(np.argmax(sims_to_query))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < min(k, n):
        best_score = None
        best_idx = None
        for idx in list(remaining):
            sim_to_query = sims_to_query[idx]
            sim_to_selected = max([_cos_sim(emb_matrix[idx], emb_matrix[s]) for s in selected]) if selected else 0.0
            score = lambda_mult * sim_to_query - (1 - lambda_mult) * sim_to_selected
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected

@router.post("/api/query")
def query_endpoint(req: QueryRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")
    if not req.model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not req.collection_name:
        raise HTTPException(status_code=400, detail="collection_name is required")

    start_total = time.time()

    # --- embed the query locally (SentenceTransformer) ---
    start = time.time()
    cache_path = _find_local_cache(req.model_id)
    model_src = cache_path if cache_path else req.model_id
    try:
        model = SentenceTransformer(model_src)
    except Exception as e:
        logger.exception("Failed to load embedding model %s: %s", model_src, e)
        raise HTTPException(status_code=500, detail=f"failed to load embedding model: {e}")

    q_emb = model.encode([req.query], convert_to_numpy=True)[0]
    embed_ms = (time.time() - start) * 1000.0

    # --- query chroma ---
    start = time.time()
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        col = client.get_collection(name=req.collection_name)
    except Exception as e:
        logger.exception("Chroma collection error: %s", e)
        raise HTTPException(status_code=404, detail=f"collection '{req.collection_name}' not found")

    # include metadatas, documents, distances and embeddings (for mmr)
    try:
        res = col.query(query_embeddings=[q_emb.tolist()], n_results=req.fetch_k, include=["metadatas", "documents", "distances", "embeddings"])
    except Exception as e:
        logger.exception("Chroma query failed: %s", e)
        raise HTTPException(status_code=500, detail=f"chroma query failed: {e}")

    db_fetch_ms = (time.time() - start) * 1000.0

    # parse results (chroma returns lists inside lists)
    ids = res.get("ids", [[]])[0]
    metadatas = res.get("metadatas", [[]])[0]
    documents = res.get("documents", [[]])[0]
    distances = res.get("distances", [[]])[0] if "distances" in res else [None] * len(ids)
    embeddings = res.get("embeddings", [[]])[0] if "embeddings" in res else [None] * len(ids)

    # prepare numpy embeddings list
    candidate_embs = []
    for e in embeddings:
        if e is None:
            candidate_embs.append(None)
        else:
            candidate_embs.append(np.array(e))

    # construct candidate_score from distances (if present)
    candidate_scores = []
    for d in distances:
        if d is None:
            candidate_scores.append(0.0)
        else:
            # chroma distances often are: smaller is better; convert to similarity-like score
            try:
                score = 1.0 - float(d)
            except Exception:
                score = 0.0
            candidate_scores.append(score)

    # if use_mmr and embeddings present -> rerank
    start = time.time()
    final_indices = list(range(min(req.k, len(ids))))
    if req.use_mmr and any(e is not None for e in candidate_embs):
        # filter out candidates missing embeddings
        valid_idxs = [i for i, e in enumerate(candidate_embs) if e is not None]
        valid_embs = [candidate_embs[i] for i in valid_idxs]
        if valid_embs:
            chosen_rel_idxs = _mmr_select(q_emb, valid_embs, [ids[i] for i in valid_idxs], [candidate_scores[i] for i in valid_idxs], req.k, req.lambda_mult)
            # map back to original indices
            final_indices = [valid_idxs[i] for i in chosen_rel_idxs]
        else:
            final_indices = list(range(min(req.k, len(ids))))
    else:
        # simple top-k by candidate_scores
        sorted_idx = sorted(range(len(ids)), key=lambda i: candidate_scores[i], reverse=True)
        final_indices = sorted_idx[:req.k]
    post_ms = (time.time() - start) * 1000.0

    # build final results
    final_candidates = []
    raw_candidates = []
    for i, (cid, md, doc, sc) in enumerate(zip(ids, metadatas, documents, candidate_scores)):
        cand = {
            "id": cid,
            "score": float(sc) if sc is not None else None,
            "metadata": md,
            "document": doc,
            "source": "chroma",
        }
        raw_candidates.append(cand)
    for idx in final_indices:
        final_candidates.append(raw_candidates[idx])

    total_ms = (time.time() - start_total) * 1000.0
    timings = {"embed_ms": embed_ms, "db_fetch_ms": db_fetch_ms, "postprocess_ms": post_ms, "total_ms": total_ms}

    return {
        "query": req.query,
        "dataset_id": req.dataset_id,
        "model_id": req.model_id,
        "collection_used": req.collection_name,
        "collection_name": req.collection_name,
        "k": req.k,
        "fetch_k": req.fetch_k,
        "use_mmr": req.use_mmr,
        "lambda_mult": req.lambda_mult,
        "timings_ms": timings,
        "results": final_candidates,
        "raw_candidates_count": len(raw_candidates),
    }
