# core/adapter.py
import os
import logging
from abc import ABC, abstractmethod
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import openai
except Exception:
    openai = None


class EmbeddingAdapter(ABC):
    def __init__(self, max_input_tokens: int):
        self._max_input_tokens = int(max_input_tokens)

    @abstractmethod
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        raise NotImplementedError

    def max_input_tokens(self) -> int:
        return self._max_input_tokens


class LocalSentenceTransformerAdapter(EmbeddingAdapter):
    """
    Adapter backed by sentence-transformers SentenceTransformer.

    model_source: the HF model id (e.g. "sentence-transformers/all-MiniLM-L6-v2")
                  or a local path to the downloaded model cache.
    """

    def __init__(
        self,
        model_source: str,
        max_input_tokens: int,
        hf_token: Optional[str] = None,
        device: str = "cpu",
    ):
        super().__init__(max_input_tokens=max_input_tokens)

        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not installed; install it to use LocalSentenceTransformerAdapter")

        load_from = model_source
        logger.info("[adapter] Loading SentenceTransformer from: %s", load_from)
        try:
            # some versions accept use_auth_token, some don't — try gracefully
            try:
                self.model = SentenceTransformer(load_from, use_auth_token=hf_token)
            except TypeError:
                self.model = SentenceTransformer(load_from)
        except Exception as e:
            logger.exception("[adapter] Failed to load SentenceTransformer from %s: %s", load_from, e)
            raise
        logger.info("[adapter] SentenceTransformer loaded from %s", load_from)

        # try to get a tokenizer for token-length checks
        self._tokenizer = getattr(self.model, "tokenizer", None)
        if self._tokenizer is None:
            logger.warning("[adapter] SentenceTransformer has no .tokenizer attribute; token-length checks will be approximate.")

    def _tokenize_ids(self, text: str) -> Optional[List[int]]:
        """
        Return token ids for text using underlying tokenizer if available.
        """
        if not self._tokenizer:
            return None
        try:
            enc = self._tokenizer(text, add_special_tokens=False)
            ids = enc.get("input_ids")
            if isinstance(ids, list) and ids and isinstance(ids[0], list):
                ids = ids[0]
            return ids
        except Exception:
            logger.exception("[adapter] tokenizer.encode failed")
            return None

    def _truncate_by_token_ids(self, text: str) -> (str, int, int):
        """
        Truncate text by token ids to fit max_input_tokens.
        Returns (possibly_truncated_text, original_token_len, final_token_len).
        If tokenizer unavailable, returns original text with (-1, -1).
        """
        ids = self._tokenize_ids(text)
        if ids is None:
            return text, -1, -1
        orig_len = len(ids)
        if orig_len <= self._max_input_tokens:
            return text, orig_len, orig_len
        try:
            new_ids = ids[: self._max_input_tokens]
            truncated_text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
            final_len = len(new_ids)
            return truncated_text, orig_len, final_len
        except Exception:
            logger.exception("[adapter] token-id truncation/decoding failed")
            return text, orig_len, orig_len

    def _prepare_batch(self, texts: List[str]) -> List[str]:
        """
        Truncate texts to max_input_tokens where necessary.
        """
        out: List[str] = []
        for t in texts:
            if not t or not t.strip():
                out.append(t)
                continue
            truncated, orig_len, final_len = self._truncate_by_token_ids(t)
            if orig_len == -1:
                out.append(t)
                continue
            if orig_len > self._max_input_tokens:
                logger.warning(
                    "[adapter] Truncated input from %d -> %d tokens to fit model max %d",
                    orig_len,
                    final_len,
                    self._max_input_tokens,
                )
            out.append(truncated)
        return out

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            safe_batch = self._prepare_batch(batch)
            try:
                arr = self.model.encode(safe_batch, show_progress_bar=False, convert_to_numpy=True)
            except Exception:
                logger.exception("[adapter] SentenceTransformer.encode failed")
                raise
            for v in arr:
                out.append(v.tolist())
        return out


class OpenAIEmbeddingAdapter(EmbeddingAdapter):
    """
    Adapter that calls OpenAI embeddings API (text-embedding-3-small or similar).
    Requires openai package to be installed.
    """

    def __init__(self, model_id: str = "text-embedding-3-small", max_input_tokens: int = 8191, api_key: Optional[str] = None):
        if openai is None:
            raise RuntimeError("openai package not installed; install openai to use OpenAIEmbeddingAdapter")
        super().__init__(max_input_tokens=max_input_tokens)
        if api_key:
            openai.api_key = api_key
        self.model_id = model_id

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        results: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                resp = openai.Embedding.create(model=self.model_id, input=batch)
            except Exception:
                logger.exception("[adapter] OpenAI Embedding API failed")
                raise
            for item in resp["data"]:
                results.append(item["embedding"])
        return results


class AdapterFactory:
    """
    Factory to produce embedding adapters.

    Signature:
      AdapterFactory.get_embedding_adapter(
          model_id: str,
          provider: str = "open_source",
          hf_token: Optional[str] = None,
          device: str = "cpu",
          max_input_tokens: Optional[int] = None,
          openai_api_key: Optional[str] = None,
      )

    Note: local cache path is intentionally NOT passed here. Your ModelRegistry should
    be the single source of truth for where local caches live; if you need to use a
    local cache path, pass the cached path as the model_id (i.e. model_id can be a path).
    """

    @staticmethod
    def get_embedding_adapter(
        model_id: str,
        provider: str = "open_source",
        hf_token: Optional[str] = None,
        device: str = "cpu",
        max_input_tokens: Optional[int] = None,
        openai_api_key: Optional[str] = None,
    ) -> EmbeddingAdapter:
        # Paid/OpenAI models
        if provider == "paid" or (isinstance(model_id, str) and model_id.startswith("text-")):
            if max_input_tokens is None:
                max_input_tokens = 8191
            return OpenAIEmbeddingAdapter(model_id=model_id, max_input_tokens=max_input_tokens, api_key=openai_api_key)

        # Open-source local models: model_id may be an HF id or a local path to the cache
        if max_input_tokens is None:
            # reasonable conservative default; callers should pass real value from ModelSpec
            max_input_tokens = 2048

        model_source = model_id  # model_id can be an HF repo id or a local path
        return LocalSentenceTransformerAdapter(
            model_source=model_source,
            max_input_tokens=max_input_tokens,
            hf_token=hf_token,
            device=device,
        )
