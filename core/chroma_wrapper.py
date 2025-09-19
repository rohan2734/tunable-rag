# core/chroma_wrapper.py
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings
from chromadb.errors import InvalidArgumentError
import logging
import time
import os

logger = logging.getLogger(__name__)

class ChromaClientWrapper:
    def __init__(self, persist_path: str, collection_name: str = "default_collection"):
        """
        Generic Chroma wrapper.
        persist_path: on-disk path for chroma persistence
        collection_name: default base collection name (used if you call generic upsert)
        """
        self.persist_path = persist_path
        os.makedirs(os.path.abspath(persist_path), exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_path)
        self.base_collection_name = collection_name
        # ensure base collection exists
        try:
            self.col = self.client.get_collection(name=collection_name)
        except Exception:
            self.col = self.client.create_collection(name=collection_name)

    def get_collection(self, name: str):
        try:
            return self.client.get_collection(name=name)
        except Exception:
            return None

    def create_collection(self, name: str):
        try:
            return self.client.create_collection(name=name)
        except Exception as e:
            logger.exception("Failed to create chroma collection %s: %s", name, e)
            raise

    def upsert(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict], documents: List[str]):
        """
        Simple upsert into the base collection. Will raise if embedding dim mismatch.
        """
        self.col.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

    def upsert_for_dataset(self, dataset_id: str, model_name: str, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict], documents: List[str]):
        """
        Upsert logic that uses a per-dataset+model collection name to avoid embedding-dimension clashes.
        Collection name format: {base_collection}_{dataset_id}_{model_name}
        If a name would be too long or contain unsafe chars, you can sanitize it here.
        """
        safe_model = model_name.replace("/", "_").replace(" ", "_")
        collection_name = f"{self.base_collection_name}_{dataset_id}_{safe_model}"

        # try get or create
        try:
            try:
                coll = self.client.get_collection(name=collection_name)
            except Exception:
                coll = self.client.create_collection(name=collection_name)

            # perform add
            coll.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
            logger.info("Upserted %d vectors into collection %s", len(ids), collection_name)
            return collection_name
        except InvalidArgumentError as e:
            # Likely dimension mismatch. Create a fallback collection with timestamp to avoid conflicts.
            logger.warning("InvalidArgumentError while adding to %s: %s. Creating fallback collection.", collection_name, e)
            fallback_name = f"{collection_name}_{int(time.time())}"
            try:
                fallback = self.client.create_collection(name=fallback_name)
                fallback.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
                logger.info("Upserted %d vectors into fallback collection %s", len(ids), fallback_name)
                return fallback_name
            except Exception as ex:
                logger.exception("Failed to upsert to fallback collection %s: %s", fallback_name, ex)
                raise
        except Exception as e:
            logger.exception("Unexpected error during upsert_for_dataset: %s", e)
            raise

    def count_by_dataset(self, dataset_id: str, model_name: Optional[str] = None) -> int:
        """
        Count vectors for a dataset. If model_name supplied, count in that specific collection.
        Otherwise try base_collection filtered by metadata (works only if single-dim or same model).
        """
        if model_name:
            safe_model = model_name.replace("/", "_").replace(" ", "_")
            collection_name = f"{self.base_collection_name}_{dataset_id}_{safe_model}"
            try:
                coll = self.client.get_collection(name=collection_name)
                return coll.count()
            except Exception:
                # if no such collection, return 0
                return 0
        # fallback: attempt to query base collection for metadata dataset_id (works if same-dim)
        try:
            res = self.client.get_collection(name=self.base_collection_name).get(where={"dataset_id": dataset_id}, limit=1)
            return len(res.get("ids", []))
        except Exception:
            return 0

    def total_count(self) -> int:
        try:
            return self.client.get_collection(name=self.base_collection_name).count()
        except Exception:
            return 0
