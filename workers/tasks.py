# workers/tasks.py
import logging_setup
import logging
import os
import json
import time
import re
from typing import List, Dict
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import redis

from config import (
    REDIS_URL,
    UPLOAD_DIR,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    HF_TOKEN,
    HF_HOME,
    HF_EMBEDDING_MODEL_GEMMA300M_CACHE,
)

import chromadb

from sentence_transformers import SentenceTransformer

# tokenizer & splitter
from transformers import AutoTokenizer
from langchain.text_splitter import TokenTextSplitter

# import the celery app defined elsewhere
from .celery_app import celery_app


from celery.utils.log import get_task_logger
logger = get_task_logger(__name__)


# -------------------- Redis client --------------------
redisClient = redis.Redis.from_url(REDIS_URL, decode_responses=True)

# -------------------- Ensure directories --------------------
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

# -------------------- Local model path & load --------------------
from pathlib import Path
import os

# repo_root = project root (one level above the workers/ package)
REPO_ROOT = Path(__file__).resolve().parents[1]

# HF_HOME in your .env may be './models' — make it absolute relative to repo root
hf_home_rel = Path(HF_HOME)  # HF_HOME from config.py (e.g. './models')
hf_home_abs = (REPO_ROOT / hf_home_rel).resolve()

# expected cache folder for gemma model (e.g. models--google-embeddinggemma-300m)
local_model_path = (hf_home_abs / HF_EMBEDDING_MODEL_GEMMA300M_CACHE).resolve()

logger.info(f"[worker] expecting local model at: {local_model_path}")
if not os.path.exists(local_model_path):
    raise RuntimeError(f"Local embedding model path not found: {local_model_path}")

logger.info(f"[worker] Loading embedding model from {local_model_path} ...")
# Load SentenceTransformer model (this may use torch under the hood)
embed_model = SentenceTransformer(str(local_model_path), use_auth_token=HF_TOKEN)
logger.info(f"[worker] Loaded embedding model from {local_model_path}")

# -------------------- Tokenizer & TokenTextSplitter --------------------
# Use the same tokenizer as the model for accurate token counts
tokenizer = AutoTokenizer.from_pretrained(local_model_path, use_fast=True, token=HF_TOKEN)

def make_token_splitter(chunk_size: int, chunk_overlap: int) -> TokenTextSplitter:
    return TokenTextSplitter(
        tokenizer=tokenizer.encode,  # function that maps text -> token ids
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

# -------------------- Initialize persistent Chroma client --------------------
# Use PersistentClient to persist on-disk to CHROMA_PERSIST_DIR
chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
try:
    collection = chroma_client.get_collection(name=CHROMA_COLLECTION)
except Exception:
    collection = chroma_client.create_collection(name=CHROMA_COLLECTION)

# -------------------- Utilities --------------------
def get_dataset_files(dataset_id: str) -> List[Dict]:
    logging.info("Calling get_dataset_files")
    meta = redisClient.hgetall(f"dataset:{dataset_id}")
    logging.info(f"meta {meta}")
    if not meta:
        return []
    files = json.loads(meta.get("files", "[]"))
    return files

def load_pages_from_file(path: str, mime: str = "") -> List[Dict]:
    """
    Extract text pages from supported file types.
    Returns list of {"page_no": int, "text": str, "section_name": None}
    """
    logging.info("Calling load_pages_from_file")
    try:
        p = path.lower()
        if p.endswith(".pdf") or "pdf" in mime:
            from pypdf import PdfReader
            reader = PdfReader(path)
            pages = []
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append({"page_no": i, "text": text, "section_name": None})
            return pages
        if p.endswith(".docx") or "word" in mime:
            import docx
            doc = docx.Document(path)
            paragraphs = [para.text for para in doc.paragraphs if para.text]
            text = "\n".join(paragraphs)
            return [{"page_no": 1, "text": text, "section_name": None}]
        # fallback for .txt and unknown types
        with open(path, "r", encoding="utf8", errors="ignore") as f:
            text = f.read()
        return [{"page_no": 1, "text": text, "section_name": None}]
    except Exception as e:
        logger.exception("Failed to load pages from file %s: %s", path, e)
        return [{"page_no": 1, "text": "", "section_name": None}]

def chunk_text_with_tokenizer(text: str, chunk_size: int, chunk_overlap: int) -> List[Dict]:
    """
    Use TokenTextSplitter which relies on the provided tokenizer.encode function.
    Returns list of {"text": chunk_text, "token_count": token_count}
    """
    logging.info(f"Calling chunk_text_with_tokenizer ")
    if not text or not text.strip():
        return []

    splitter = make_token_splitter(chunk_size, chunk_overlap)
    chunks = []
    for chunk in splitter.split_text(text):
        # compute token count using tokenizer to be accurate
        token_ids = tokenizer(chunk)["input_ids"]
        chunks.append({"text": chunk, "token_count": len(token_ids)})
    return chunks

def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Use SentenceTransformer to encode texts in batches.
    Returns list of python lists (floats).
    """
    logging.info(f"Calling embed_texts ")
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        embs = embed_model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        logging.info(f"embs {embs}")
        for e in embs:
            embeddings.append(e.tolist())
    return embeddings

def upsert_to_chroma(ids: List[str], embeddings: List[List[float]], metadatas: List[Dict], documents: List[str]):
    """
    Upsert vectors to Chroma persistent collection.
    """
    logging.info(f"upsert_to_chroma first emebedding {embeddings[0]},metadata={metadatas[0]}")
    collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

# -------------------- Celery task --------------------
@celery_app.task(bind=True)
def extract_and_chunk(self, dataset_id: str, file_ids: List[str], chunk_size: int, chunk_overlap: int, embedding_model: str):
    """
    Celery task that:
      - loads files listed under dataset metadata
      - extracts pages
      - tokenizes & chunks using the model tokenizer
      - embeds chunks in batches
      - upserts to Chroma
      - updates celery task state so UI can poll progress
    """
    logger.info("calling extract_and_chunk Task started: dataset_id=%s", dataset_id)
    files = get_dataset_files(dataset_id)
    logger.info(f"extract_and_chunk files in redis {files}")
    total_files = len(files)
    if total_files == 0:
        redisClient.hset(f"ingest:{dataset_id}", mapping={"state": "no_files"})
        logger.warning("extract_and_chunk No files found for dataset %s", dataset_id)
        return {"status": "no_files"}

    processed_files = 0
    total_chunks_indexed = 0

    for f in files:
        fname = f.get("filename")
        fpath = f.get("path")
        mime = f.get("mime_type", "")
        logger.info("Processing file %s (%s)", fname, fpath)
        pages = load_pages_from_file(fpath, mime)
        logging.info(f"extract_and_chunk Pages: {pages}")
        file_chunks = []

        for page in pages:
            page_no = page.get("page_no")
            section = page.get("section_name")
            # chunk using tokenizer-aware splitter
            chunks = chunk_text_with_tokenizer(page.get("text", ""), chunk_size, chunk_overlap)
            for idx, c in enumerate(chunks):
                meta = {
                    "dataset_id": dataset_id,
                    "file_id": f.get("file_id"),
                    "file_name": fname,
                    "page_no": page_no,
                    "section_name": section,
                    "chunk_index": idx,
                    "token_count": c["token_count"],
                    "embedding_model": embedding_model
                }
                file_chunks.append((c["text"], meta))

        # If no chunks found, continue
        if not file_chunks:
            processed_files += 1
            continue

        # embed & upsert in batches
        logging.info("extract_and_chunk embedding in batch started")
        batch_size = 32
        for i in range(0, len(file_chunks), batch_size):
            batch = file_chunks[i:i+batch_size]
            texts = [b[0] for b in batch]
            metadatas = [b[1] for b in batch]
            ids = [f"{dataset_id}::{f.get('file_id')}::{i+j}" for j in range(len(batch))]

            try:
                embeddings = embed_texts(texts, batch_size=batch_size)
                logging.info("embeddings:%s",embeddings)
            except Exception as e:
                logger.exception("extract_and_chunk Embedding failed: %s", e)
                self.update_state(state="FAILURE", meta={"error": f"embedding_failed: {repr(e)}"})
                redisClient.hset(f"ingest:{dataset_id}", mapping={"state": "failed"})
                raise

            logging.info(f"extract_and_chunk embeddings for batch[{i}:{i+batch_size}] completed")

            try:
                upsert_to_chroma(ids, embeddings, metadatas, texts)
            except Exception as e:
                logger.exception("Chroma upsert failed: %s", e)
                self.update_state(state="FAILURE", meta={"error": f"chroma_upsert_failed: {repr(e)}"})
                redisClient.hset(f"ingest:{dataset_id}", mapping={"state": "failed"})
                raise

            total_chunks_indexed += len(batch)
            logging.info(f"extract_and_chunk total_chunks_indexed in chroma_db: {total_chunks_indexed}")

            # progress metrics
            file_progress = int(min(100, ((i + len(batch)) / max(1, len(file_chunks))) * 100))
            overall_progress = int(min(100, ((processed_files + (i / max(1, len(file_chunks)))) / total_files) * 100))

            logger.info(f"file_progress:{file_progress} / overall_progress:{overall_progress}")
            # update Celery state meta so UI can poll progress
            self.update_state(state="PROGRESS", meta={
                "progress": overall_progress,
                "current_file": fname,
                "file_progress": file_progress,
                "indexed_chunks": total_chunks_indexed
            })

            # small sleep to yield CPU / avoid hogging tiny machines
            time.sleep(0.05)

        processed_files += 1

    # final state
    self.update_state(state="SUCCESS", meta={"progress": 100, "processed_files": processed_files, "total_chunks": total_chunks_indexed})
    redisClient.hset(f"ingest:{dataset_id}", mapping={"state": "done"})
    logger.info("extract_and_chunk Task completed: dataset_id=%s processed_files=%d total_chunks=%d", dataset_id, processed_files, total_chunks_indexed)
    return {"status": "done", "processed_files": processed_files, "total_chunks": total_chunks_indexed}
