# backend/generate_api.py
import os
import logging
import time
import re
import requests
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)
router = APIRouter()

OPENAI_CHAT_COMPLETIONS = "https://api.openai.com/v1/chat/completions"
CITATION_REGEX = re.compile(r"\[(\d+)\]")


class GenerateRequest(BaseModel):
    query: str
    retrieved: List[Dict[str, Any]]
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 256


@router.post("/generate")
def generate_endpoint(req: GenerateRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")
    if not req.retrieved or len(req.retrieved) == 0:
        raise HTTPException(status_code=400, detail="retrieved context required")

    # Build numbered context block and citation map
    context_lines = []
    citation_map = {}
    for idx, c in enumerate(req.retrieved[:12], start=1):
        md = c.get("metadata", {}) or {}
        fname = md.get("file_name") or md.get("file") or "unknown"
        page = md.get("page_no")
        section = md.get("section_name")
        label = f"{fname}{(' p.'+str(page)) if page else ''}{(' | '+section) if section else ''}"
        snippet = (c.get("document") or "").replace("\n", " ").strip()
        snippet = snippet[:800]
        context_lines.append(f"[{idx}] {label} :: {snippet}")
        citation_map[idx] = {
            "file_name": fname,
            "page_no": page,
            "section_name": section,
            "file_id": md.get("file_id"),
            "dataset_id": md.get("dataset_id"),
            "snippet": snippet,
        }

    context_block = "\n\n".join(context_lines)

    system_prompt = (
        "You are a helpful assistant. Use only the provided numbered context items when supporting claims. "
        "Cite using numeric tags like [1] or [1][2]. Do not invent a citation number not in the context."
    )
    user_prompt = (
        f"Context:\n{context_block}\n\nQuestion: {req.query}\n\nAnswer concisely and include numeric citations for supporting statements."
    )

    payload = {
        "model": req.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "n": 1,
    }

    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

    try:
        resp = requests.post(OPENAI_CHAT_COMPLETIONS, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # flexible handling: some providers return different shapes
        answer = data.get("choices", [{}])[0].get("message", {}).get("content")
        if answer is None:
            # fallback to older shape
            answer = data.get("choices", [{}])[0].get("text", "")
    except Exception as e:
        logger.exception("OpenAI call failed: %s", e)
        raise HTTPException(status_code=500, detail=f"OpenAI error: {e}")

    used_nums = [int(n) for n in set(CITATION_REGEX.findall(answer))]
    used_citations = {n: citation_map[n] for n in sorted(used_nums) if n in citation_map}

    elapsed_ms = (time.time() * 1000.0)

    return {"answer": answer, "citations": used_citations, "timings_ms": {"total_ms": elapsed_ms}}
