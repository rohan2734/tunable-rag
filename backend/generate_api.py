# backend/generate_api.py
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import requests
import os
import time

from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)
router = APIRouter()

class GenerateRequest(BaseModel):
    question: str
    context_docs: List[Dict[str, Any]]
    temperature: float = 0.0
    max_tokens: int = 256
    system_prompt: Optional[str] = None

def _build_context_text(docs: List[Dict[str, Any]]) -> str:
    pieces = []
    for i, d in enumerate(docs[:8]):
        md = d.get("metadata", {})
        fname = md.get("file_name", md.get("file", "file"))
        page = md.get("page_no")
        cite = f"{fname}{(' p.' + str(page)) if page else ''}"
        snippet = d.get("document", "").replace("\n", " ")[:900]
        pieces.append(f"[{i+1}] {cite} :: {snippet}")
    return "\n\n".join(pieces)

@router.post("/api/generate")
def generate_endpoint(req: GenerateRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question required")

    if not OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY missing on server")
        raise HTTPException(status_code=500, detail="server-side OpenAI key not configured")

    system_prompt = req.system_prompt or "You are an assistant. Use the provided context and answer concisely with citations."
    user_prompt = f"Question: {req.question}\n\nContext:\n{_build_context_text(req.context_docs)}\n\nAnswer concisely and include citations."

    # Try new SDK first
    try:
        import openai
        try:
            if hasattr(openai, "OpenAI"):
                client = openai.OpenAI(api_key=OPENAI_API_KEY)
                resp = client.chat.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=float(req.temperature),
                    max_tokens=int(req.max_tokens),
                )
                # normalize
                if isinstance(resp, dict):
                    text = resp["choices"][0]["message"]["content"]
                else:
                    text = getattr(resp.choices[0].message, "content", str(resp))
                return {"answer": text}
        except Exception as e:
            logger.warning("OpenAI SDK call failed, falling back to HTTP: %s", e)
    except Exception:
        logger.info("openai package not available or problematic; will use HTTP fallback.")

    # HTTP fallback
    try:
        endpoint = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "gpt-3.5-turbo",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(req.temperature),
            "max_tokens": int(req.max_tokens),
        }
        r = requests.post(endpoint, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        resp_json = r.json()
        text = resp_json["choices"][0]["message"]["content"]
        return {"answer": text}
    except requests.HTTPError as e:
        logger.exception("OpenAI HTTP fallback failed: %s", e)
        raise HTTPException(status_code=500, detail=f"openai http call failed: {e}")
    except Exception as e:
        logger.exception("OpenAI fallback failed: %s", e)
        raise HTTPException(status_code=500, detail=f"openai fallback failed: {e}")
