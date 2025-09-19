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
from config import UPLOAD_DIR, CHROMA_PERSIST_DIR, CHROMA_COLLECTION, HF_HOME, HF_TOKEN, OPENAI_API_KEY

logger = logging.getLogger(__name__)

def _local_cache_path_for_model(model_id: str) -> Optional[str]:
    if not HF_HOME:
        return None
    candidate = os.path.join(HF_HOME, f"models--{model_id.replace('/', '--')}")
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    alt = os.path.join(HF_HOME, model_id.replace("/", "-"))
    if os.path.exists(alt):
        return os.path.abspath(alt)
    return None

class IngestManager:
    def __init__(self, model_id: str, provider: str, max_input_tokens: int, local_cache_path: Optional[str] = None):
        if not model_id:
            raise ValueError("model_id is required")
        if not max_input_tokens or not isinstance(max_input_tokens, int):
            raise ValueError("max_input_tokens (int) is required")

        self.model_id = model_id
        self.provider = provider
        self.max_input_tokens = max_input_tokens

        # prefer explicit cache path, otherwise try heuristic
        cache_path = None
        if local_cache_path:
            cache_path = local_cache_path if os.path.isabs(local_cache_path) else os.path.abspath(local_cache_path)
            if not os.path.exists(cache_path):
                cache_path = None
        if not cache_path:
            cache_path = _local_cache_path_for_model(model_id)

        if provider == "open_source" and not cache_path:
            raise RuntimeError(f"Open-source model '{model_id}' requires a local cache path. Provide model_cache or place model under HF_HOME.")

        # instantiate adapter
        if provider == "paid" or model_id.startswith("text-"):
            self.adapter: EmbeddingAdapter = OpenAIEmbeddingAdapter(model_id, max_input_tokens=max_input_tokens, api_key=OPENAI_API_KEY)
        else:
            self.adapter = LocalSentenceTransformerAdapter(model_id, max_input_tokens=max_input_tokens, cache_root=cache_path, hf_token=HF_TOKEN)

        # splitter using the same tokenizer source
        tokenizer_source = cache_path if cache_path else model_id
        self.splitter = TokenizerSplitter(tokenizer_source, hf_token=HF_TOKEN)

        # chroma wrapper
        self.chroma = ChromaClientWrapper(persist_path=CHROMA_PERSIST_DIR, collection_name=CHROMA_COLLECTION)

    def _make_chunk_id(self, dataset_id: str, file_id: str, idx: int) -> str:
        raw = f"{dataset_id}:{file_id}:{idx}"
        return hashlib.sha1(raw.encode()).hexdigest()

    def _estimate_truncations(self, texts: List[str]) -> int:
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

    def ingest(self, dataset_id: str, file_infos: List[Dict], chunk_size: int, chunk_overlap: int, collection_name: Optional[str] = None) -> Dict:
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

            # embed & upsert in small batches (avoid building full embeddings list)
            batch_size = 32
            for i in range(0, len(docs), batch_size):
                batch_docs = docs[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                batch_metas = metas[i:i+batch_size]

                embeddings = self.adapter.embed_texts(batch_docs, batch_size=batch_size)
                if not embeddings:
                    continue

                if embedding_dim is None:
                    embedding_dim = len(embeddings[0])

                # attach embedding_dim to meta
                for m in batch_metas:
                    m["embedding_dim"] = embedding_dim

                # upsert into chroma (Ingest per-dataset+model collection naming inside wrapper)
                collection_used = self.chroma.upsert_for_dataset(dataset_id=dataset_id, model_name=self.model_id, ids=batch_ids, embeddings=embeddings, metadatas=batch_metas, documents=batch_docs)
                logger.info("Upserted %d vectors for file %s into collection %s", len(batch_ids), filename, collection_used)

        # final summary & persist metadata (note: use collection_name as canonical)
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
            json.dump(summary, fh, indent=2)

        return summary
