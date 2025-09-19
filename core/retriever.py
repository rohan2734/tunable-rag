# core/retriever.py
import time
import logging
from typing import List, Dict, Any, Optional

import numpy as np

from core.chroma_searcher import ChromaSearcher
from core.adapter import AdapterFactory

logger = logging.getLogger(__name__)


def _cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between rows of a (m x d) and rows of b (n x d) -> (m x n)
    """
    a_norm = np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-12)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True).clip(min=1e-12)
    a_n = a / a_norm
    b_n = b / b_norm
    return np.dot(a_n, b_n.T)


def mmr_select(query_emb: List[float], candidate_embs: List[List[float]], k: int, lambda_mult: float) -> List[int]:
    """
    Greedy MMR selection. Returns indices of selected candidates (len <= k).
    """
    if not candidate_embs:
        return []

    q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)  # (1, d)
    E = np.asarray(candidate_embs, dtype=np.float32)  # (N, d)

    sims_q_e = _cosine_sim_matrix(q, E)[0]  # (N,)
    pairwise = _cosine_sim_matrix(E, E)  # (N, N)

    selected: List[int] = []
    remaining = list(range(len(candidate_embs)))

    # pick highest similarity to query first
    first = int(np.argmax(sims_q_e))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < min(k, len(candidate_embs)):
        best_idx = None
        best_score = None
        for idx in remaining:
            relevance = float(sims_q_e[idx])
            diversity = float(max(pairwise[idx, s] for s in selected)) if selected else 0.0
            mmr_score = lambda_mult * relevance - (1.0 - lambda_mult) * diversity
            if (best_score is None) or (mmr_score > best_score):
                best_score = mmr_score
                best_idx = idx
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


class RetrievalResult:
    def __init__(self, final_candidates: List[Dict[str, Any]], timings: Dict[str, float], raw_candidates: Optional[List[Dict[str, Any]]] = None):
        self.final_candidates = final_candidates
        self.timings = timings
        self.raw_candidates = raw_candidates or []


class Retriever:
    """
    Retriever orchestration:
      - embed query using AdapterFactory (model_id required)
      - fetch candidates from ChromaSearcher (fetch_k)
      - optionally apply MMR (using candidate embeddings)
      - return final top_k candidates (no embeddings included)
    """

    def __init__(
        self,
        chroma_persist: str,
        chroma_collection: str,
        embedding_model_id: Optional[str] = None,
        # legacy / alternate name supported:
        embedding_model: Optional[str] = None,
        provider: str = "open_source",
        hf_token: Optional[str] = None,
        device: str = "cpu",
        max_input_tokens: Optional[int] = None,
        openai_api_key: Optional[str] = None,
    ):
        """
        Accepts either embedding_model (older callers) or embedding_model_id.
        """
        # prefer explicit embedding_model_id, fallback to embedding_model
        if embedding_model_id:
            self.embedding_model_id = embedding_model_id
        elif embedding_model:
            self.embedding_model_id = embedding_model
        else:
            raise ValueError("embedding_model_id (or embedding_model) is required")

        # init chroma searcher
        self.chroma = ChromaSearcher(chroma_persist, chroma_collection)

        # create adapter for chosen embedding model (query-time adapter)
        self.adapter = AdapterFactory.get_embedding_adapter(
            model_id=self.embedding_model_id,
            provider=provider,
            hf_token=hf_token,
            device=device,
            max_input_tokens=max_input_tokens,
            openai_api_key=openai_api_key,
        )

    def _embed_query(self, query: str) -> List[float]:
        emb_list = self.adapter.embed_texts([query], batch_size=1)
        if not emb_list:
            raise RuntimeError("Embedding adapter returned empty embedding")
        return emb_list[0]

    def retrieve(
        self,
        query: str,
        dataset_id: str,
        model_id: str,
        k: int = 5,
        fetch_k: int = 50,
        use_mmr: bool = True,
        lambda_mult: float = 0.3,
        return_raw_candidates: bool = False,
    ) -> RetrievalResult:
        """
        Main retrieval call.

        Args:
          query: user query text
          dataset_id: dataset filter in metadata (required)
          model_id: embedding model id to use both for query and to filter stored vectors (required)
          k: final top-k to return
          fetch_k: how many candidates to fetch from Chroma
          use_mmr: whether to apply MMR on candidate embeddings
          lambda_mult: MMR diversity weight (0..1)
          return_raw_candidates: whether to include full fetch_k candidates in result.raw_candidates

        Returns:
          RetrievalResult with final_candidates (list of candidate dicts), timings (ms), raw_candidates optionally.
        """
        timings: Dict[str, float] = {}
        t_start = time.time()

        # 1) embed query
        t0 = time.time()
        q_emb = self._embed_query(query)
        t1 = time.time()
        timings["embed_ms"] = (t1 - t0) * 1000.0

        # 2) fetch from chroma
        t2 = time.time()
        where = {"dataset_id": dataset_id, "embedding_model": model_id}
        candidates, candidate_embs = self.chroma.query_by_embedding(q_emb, n_results=fetch_k, filter=where, return_embeddings=True)
        t3 = time.time()
        timings["db_fetch_ms"] = (t3 - t2) * 1000.0

        # Normalize candidate_embs into a numpy array or None
        candidate_embs_np: Optional[np.ndarray]
        if candidate_embs is None:
            candidate_embs_np = None
        else:
            try:
                candidate_embs_np = np.asarray(candidate_embs, dtype=np.float32)
                if candidate_embs_np.ndim == 1:
                    # single vector -> make it 2D
                    candidate_embs_np = candidate_embs_np.reshape(1, -1)
            except Exception:
                candidate_embs_np = None

        # 3) prepare embeddings for MMR if needed
        if use_mmr:
            if candidate_embs_np is None or candidate_embs_np.size == 0:
                # attempt to re-embed the candidate texts via adapter
                logger.info("Chroma did not return embeddings; re-embedding candidate texts for MMR (fallback).")
                texts = [c.get("document", "") for c in candidates]
                try:
                    re_embs = self.adapter.embed_texts(texts, batch_size=32) if texts else []
                    candidate_embs_np = np.asarray(re_embs, dtype=np.float32) if re_embs else None
                except Exception as e:
                    logger.exception("Failed to re-embed candidate texts: %s", e)
                    candidate_embs_np = None

        # 4) MMR selection or top-k
        t4 = time.time()
        final_indices = list(range(min(k, len(candidates))))
        if use_mmr and (candidate_embs_np is not None) and (candidate_embs_np.shape[0] > 0):
            try:
                cand_list = candidate_embs_np.tolist()
                selected_indices = mmr_select(q_emb, cand_list, k=k, lambda_mult=lambda_mult)
                final_indices = selected_indices
            except Exception as e:
                logger.exception("MMR selection failed, falling back to top-k: %s", e)
                final_indices = list(range(min(k, len(candidates))))
        else:
            final_indices = list(range(min(k, len(candidates))))
        t5 = time.time()
        timings["postprocess_ms"] = (t5 - t4) * 1000.0

        # assemble final candidates (do not include embeddings)
        final_candidates: List[Dict[str, Any]] = []
        for idx in final_indices[:k]:
            if idx < 0 or idx >= len(candidates):
                continue
            final_candidates.append(candidates[idx])

        timings["total_ms"] = (time.time() - t_start) * 1000.0

        raw = candidates if return_raw_candidates else []
        return RetrievalResult(final_candidates=final_candidates, timings=timings, raw_candidates=raw)
