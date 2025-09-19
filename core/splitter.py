# core/splitter.py
import logging
from typing import List, Dict, Optional, Tuple
from transformers import AutoTokenizer, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

class TokenizerSplitter:
    """
    Minimal token-aware splitter using a Hugging Face fast tokenizer.
    - Uses tokenizer(..., return_offsets_mapping=True, add_special_tokens=False)
    - Splits by token window of size chunk_size with chunk_overlap tokens overlap.
    - Ensures no chunk exceeds tokenizer.model_max_length (if available).
    """

    def __init__(self, model_id_or_path: str, hf_token: Optional[str] = None):
        try:
            self.tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(
                model_id_or_path, use_fast=True, token=hf_token
            )
        except Exception as e:
            logger.exception("Failed loading tokenizer for %s: %s", model_id_or_path, e)
            raise RuntimeError(f"Failed to load tokenizer for {model_id_or_path}: {e}") from e

        self.model_max_length = getattr(self.tokenizer, "model_max_length", None)
        logger.info("[splitter] Loaded tokenizer %s with model_max_length=%s", model_id_or_path, self.model_max_length)

    def _token_offsets(self, text: str) -> List[Tuple[int, int]]:
        enc = self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        return enc.get("offset_mapping", [])

    def split(self, text: str, chunk_size: int, chunk_overlap: int) -> List[Dict]:
        """
        Split text into token-counted chunks.
        Returns list of {"text": str, "token_count": int}
        Raises ValueError if args invalid, RuntimeError if tokenizer lacks offsets.
        """
        if not text or not text.strip():
            return []

        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not (0 <= chunk_overlap < chunk_size):
            raise ValueError("chunk_overlap must be >=0 and < chunk_size")

        # enforce chunk_size <= model_max_length if available
        if self.model_max_length and chunk_size > self.model_max_length:
            raise ValueError(f"chunk_size {chunk_size} exceeds tokenizer.model_max_length {self.model_max_length}")

        offsets = self._token_offsets(text)
        if not offsets:
            raise RuntimeError("Tokenizer did not return offsets; a fast tokenizer is required.")

        token_count = len(offsets)
        if token_count == 0:
            return []

        step = max(1, chunk_size - chunk_overlap)
        chunks: List[Dict] = []
        start_token = 0

        while start_token < token_count:
            end_token = min(start_token + chunk_size, token_count)
            char_start = offsets[start_token][0]
            char_end = offsets[end_token - 1][1] if (end_token - 1) < len(offsets) else offsets[-1][1]
            chunk_text = text[char_start:char_end]

            # sanity: compute token_count for this chunk via tokenizer (accurate)
            token_ids = self.tokenizer(chunk_text, add_special_tokens=False).get("input_ids", [])
            tok_len = len(token_ids)

            # If tok_len still > model_max_length, reduce window (rare)
            if self.model_max_length and tok_len > self.model_max_length:
                # shrink end_token until tok_len <= model_max_length
                while tok_len > self.model_max_length and end_token - 1 > start_token:
                    end_token -= 1
                    char_end = offsets[end_token - 1][1]
                    chunk_text = text[char_start:char_end]
                    token_ids = self.tokenizer(chunk_text, add_special_tokens=False).get("input_ids", [])
                    tok_len = len(token_ids)
                if tok_len > self.model_max_length:
                    # cannot shrink to satisfy model_max_length: fail loud
                    raise RuntimeError(f"Cannot split chunk to satisfy model_max_length={self.model_max_length}")

            chunks.append({"text": chunk_text, "token_count": tok_len})

            if end_token >= token_count:
                break
            start_token += step

        return chunks
