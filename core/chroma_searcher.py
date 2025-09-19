# core/chroma_searcher.py
import logging
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

import chromadb

logger = logging.getLogger(__name__)


def _normalize_where(filter: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Convert a simple metadata filter dict into a Chroma-acceptable 'where' expression.
    """
    if not filter:
        return None
    if not isinstance(filter, dict):
        return filter
    keys = list(filter.keys())
    if len(keys) == 1:
        return {keys[0]: filter[keys[0]]}
    clauses = []
    for k, v in filter.items():
        if isinstance(v, dict):
            clauses.append({k: v})
        else:
            clauses.append({k: {"$eq": v}})
    return {"$and": clauses}


class ChromaSearcher:
    """
    Thin wrapper around a persistent Chroma collection for querying by embedding.

    Returns candidate dicts WITHOUT including raw embeddings.
    Each candidate:
      {
        "id": str,
        "score": float,
        "metadata": dict,
        "document": str,
        "source": "chroma"
      }
    """

    def __init__(self, persist_path: str, collection_name: str):
        self.persist_path = str(Path(persist_path).resolve())
        self.collection_name = collection_name

        try:
            self.client = chromadb.PersistentClient(path=self.persist_path)
        except Exception as e:
            logger.exception("Failed to init Chroma PersistentClient at %s: %s", self.persist_path, e)
            raise

        try:
            self.col = self.client.get_collection(name=self.collection_name)
        except Exception:
            self.col = self.client.create_collection(name=self.collection_name)

        logger.info("ChromaSearcher initialized: path=%s collection=%s", self.persist_path, self.collection_name)

    def _normalize_scores(self, distances: List[float]) -> List[float]:
        """
        Convert Chroma distances/similarities into a higher-is-better score in [0,1].
        Heuristic: if values look like similarity in [-1,1] scale them; otherwise convert distances -> 1/(1+dist).
        """
        if not distances:
            return []
        mn, mx = min(distances), max(distances)
        if mx <= 1.5 and mn >= -1.5:
            def clamp_and_scale(x):
                v = max(-1.0, min(1.0, float(x)))
                return (v + 1.0) / 2.0
            return [clamp_and_scale(d) for d in distances]
        return [1.0 / (1.0 + float(d)) for d in distances]

    def query_by_embedding(
        self,
        query_embedding: List[float],
        n_results: int = 50,
        filter: Optional[Dict[str, Any]] = None,
        return_embeddings: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[List[List[float]]]]:
        """
        Query the Chroma collection using a single query_embedding.

        Returns:
          - candidates: list of dicts (id, score, metadata, document, source)
          - embeddings: if return_embeddings True (otherwise None)
        """
        q_emb = [query_embedding]
        where_expr = _normalize_where(filter)

        # Request only fields accepted across Chroma versions.
        include_fields = ["metadatas", "documents", "distances"]
        if return_embeddings:
            include_fields.append("embeddings")

        logger.debug("ChromaSearcher.query_by_embedding n_results=%s where=%s include=%s", n_results, where_expr, include_fields)
        try:
            results = self.col.query(
                query_embeddings=q_emb,
                n_results=n_results,
                include=include_fields,
                where=where_expr,
            )
        except Exception as e:
            logger.exception("Chroma query failed: %s", e)
            raise

        # results structure: keys map to lists per input query (we used single query)
        metadatas = results.get("metadatas", [[]])[0]
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else []
        embeddings = results.get("embeddings", [[]])[0] if (return_embeddings and "embeddings" in results) else None

        # Some chroma versions include 'ids' even if not requested; use them if present
        ids = results.get("ids", [[]])[0] if "ids" in results else []

        # If ids missing, try to build stable ids from metadata
        if not ids:
            logger.debug("Chroma query did not return 'ids'; constructing synthetic ids from metadata.")
            ids = []
            for md in metadatas:
                chunk_id = "unknown"
                if isinstance(md, dict):
                    chunk_id = md.get("id") or md.get("chunk_id")
                    if not chunk_id:
                        ds = md.get("dataset_id", "ds")
                        fid = md.get("file_id", "file")
                        cidx = md.get("chunk_index", md.get("chunk_idx", "0"))
                        chunk_id = f"{ds}::{fid}::{cidx}"
                ids.append(chunk_id)

        scores = self._normalize_scores(distances) if distances else [1.0] * len(ids)

        candidates: List[Dict[str, Any]] = []
        for i, cid in enumerate(ids):
            meta = metadatas[i] if i < len(metadatas) else {}
            doc = documents[i] if i < len(documents) else ""
            score = float(scores[i]) if i < len(scores) else 0.0
            candidates.append({
                "id": cid,
                "score": score,
                "metadata": meta,
                "document": doc,
                "source": "chroma"
            })

        return candidates, (embeddings if return_embeddings else None)

    def count(self, filter: Optional[Dict[str, Any]] = None) -> int:
        """
        Return number of vectors satisfying metadata filter.
        Prefer col.count(where=...) when available; otherwise fetch metadatas and count.
        """
        where_expr = _normalize_where(filter)
        try:
            try:
                cnt = self.col.count(where=where_expr)
                return int(cnt)
            except Exception:
                # Fallback: fetch metadatas (supported across versions) and count entries.
                res = self.col.get(where=where_expr, include=["metadatas", "documents"])
                metadatas_lists = res.get("metadatas", [])
                # `metadatas_lists` may be list of lists; sum their lengths
                return sum(len(x) for x in metadatas_lists)
        except Exception as e:
            logger.exception("Chroma count failed: %s", e)
            return 0
