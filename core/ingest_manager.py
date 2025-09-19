# core/ingest_manager.py
import os
import json
import hashlib
import logging
from typing import List, Dict, Optional
from core.loaders import LoaderFactory
from core.splitter import TokenizerSplitter
from core.adapter import LocalSentenceTransformerAdapter, OpenAIEmbeddingAdapter, EmbeddingAdapter
from core.chroma_wrapper import ChromaClientWrapper
from config import UPLOAD_DIR, CHROMA_PERSIST_DIR, CHROMA_COLLECTION, HF_TOKEN, OPENAI_API_KEY

logger = logging.getLogger(__name__)


class IngestManager:
    """
    Orchestrates:
      - loading files with LoaderFactory
      - token-aware chunking with TokenizerSplitter
      - embedding via chosen adapter (local HF adapter or OpenAI adapter)
      - upserting vectors + metadata to Chroma via ChromaClientWrapper
    """

    def __init__(self, model_id: str, provider: str, max_input_tokens: int):
        if not model_id:
            raise ValueError("model_id is required")
        if not max_input_tokens or not isinstance(max_input_tokens, int):
            raise ValueError("max_input_tokens (int) is required")

        self.model_id = model_id
        self.provider = provider
        self.max_input_tokens = max_input_tokens

        # instantiate adapter: OpenAI (paid) or LocalSentenceTransformer (open-source)
        if provider == "paid" or model_id.startswith("text-"):
            self.adapter: EmbeddingAdapter = OpenAIEmbeddingAdapter(
                model_id, max_input_tokens=max_input_tokens, api_key=OPENAI_API_KEY
            )
        else:
            self.adapter = LocalSentenceTransformerAdapter(
                model_id, max_input_tokens=max_input_tokens, hf_token=HF_TOKEN
            )

        # tokenizer splitter uses model_id (or cache path inside LocalSentenceTransformerAdapter)
        self.splitter = TokenizerSplitter(model_id, hf_token=HF_TOKEN)

        # chroma wrapper for persistent storage
        self.chroma = ChromaClientWrapper(persist_path=CHROMA_PERSIST_DIR, collection_name=CHROMA_COLLECTION)

    def _make_chunk_id(self, dataset_id: str, file_id: str, idx: int) -> str:
        raw = f"{dataset_id}:{file_id}:{idx}"
        return hashlib.sha1(raw.encode()).hexdigest()

    def _estimate_truncations(self, texts: List[str]) -> int:
        """
        Heuristic: if adapter exposes _tokenize_ids, use it to count texts that exceed max_input_tokens.
        """
        truncated = 0
        tokenizer_fn = getattr(self.adapter, "_tokenize_ids", None)
        if not tokenizer_fn:
            return 0
        for t in texts:
            try:
                ids = tokenizer_fn(t)
                if ids is None:
                    continue
                if len(ids) > self.max_input_tokens:
                    truncated += 1
            except Exception:
                continue
        return truncated

    def ingest(
        self,
        dataset_id: str,
        file_infos: List[Dict],
        chunk_size: int,
        chunk_overlap: int,
        collection_name: Optional[str] = None,
    ) -> Dict:
        """
        Synchronous ingest: extracts pages, splits into token-aware chunks,
        embeds chunks in batches, upserts to Chroma (collection_name), writes ingest summary file.
        """
        if chunk_size > self.max_input_tokens:
            raise ValueError(f"chunk_size {chunk_size} exceeds model max_input_tokens {self.max_input_tokens}")

        total_chunks = 0
        total_truncated = 0
        collection_used = None
        embedding_dim = None

        for f in file_infos:
            path = f.get("path")
            file_id = f.get("file_id")
            filename = f.get("filename")
            if not os.path.exists(path):
                logger.warning("File path missing, skipping: %s", path)
                continue

            loader = LoaderFactory.get_loader(path, f.get("mime_type", ""))
            pages = loader.load(path, file_id)

            docs: List[str] = []
            ids: List[str] = []
            metas: List[Dict] = []

            for page in pages:
                page_text = page.get("text", "") or ""
                if not page_text.strip():
                    continue
                chunks = self.splitter.split(page_text, chunk_size, chunk_overlap)
                for c in chunks:
                    cid = self._make_chunk_id(dataset_id, file_id, total_chunks)
                    ids.append(cid)
                    docs.append(c["text"])
                    metas.append({
                        "dataset_id": dataset_id,
                        "file_id": file_id,
                        "file_name": filename,
                        "page_no": page.get("page_no"),
                        "section_name": page.get("section_name"),
                        "char_start": c.get("char_start"),
                        "char_end": c.get("char_end"),
                        "token_count": c.get("token_count"),
                        "embedding_model": self.model_id
                    })
                    total_chunks += 1

            if not docs:
                continue

            # estimate truncations
            tr_count = self._estimate_truncations(docs)
            total_truncated += tr_count

            # get embeddings in batches
            batch_size = 32
            embeddings = []
            for i in range(0, len(docs), batch_size):
                batch_docs = docs[i:i+batch_size]
                try:
                    batch_embs = self.adapter.embed_texts(batch_docs, batch_size=batch_size)
                except Exception as e:
                    logger.exception("Embedding failed for batch: %s", e)
                    raise
                embeddings.extend(batch_embs)

            if embeddings:
                embedding_dim = len(embeddings[0])
                for m in metas:
                    m["embedding_dim"] = embedding_dim

                # upsert in target collection (collection_name passed from app.py)
                collection_used = self.chroma.upsert_for_dataset(
                    dataset_id=dataset_id,
                    model_name=self.model_id,
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metas,
                    documents=docs,
                    collection_name=collection_name
                )
                logger.info("Upserted %d vectors for file %s into collection %s", len(ids), filename, collection_used)

        summary = {
            "dataset_id": dataset_id,
            "chunks_indexed": total_chunks,
            "model_id": self.model_id,
            "collection_name": collection_used,
            "embedding_dim": embedding_dim,
            "truncated_chunks_estimate": total_truncated,
        }

        meta_file = os.path.join(UPLOAD_DIR, dataset_id, "ingest_meta.json")
        os.makedirs(os.path.join(UPLOAD_DIR, dataset_id), exist_ok=True)
        with open(meta_file, "w", encoding="utf8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

        return summary
