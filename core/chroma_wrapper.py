# core/chroma_wrapper.py
import chromadb
import logging

logger = logging.getLogger(__name__)


class ChromaClientWrapper:
    def __init__(self, persist_path: str, collection_name: str):
        self.persist_path = persist_path
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=persist_path)

    def upsert_for_dataset(
        self,
        dataset_id,
        model_name,
        ids,
        embeddings,
        metadatas,
        documents,
        collection_name=None,
    ):
        cname = collection_name or self.collection_name
        try:
            col = self.client.get_collection(name=cname)
        except Exception:
            col = self.client.create_collection(name=cname)
        col.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
        logger.info("Upserted %d vectors into collection %s", len(ids), cname)
        return cname

    def query(self, collection_name, embedding, n_results=10, where=None, include=["metadatas","documents","distances"]):
        """
        Wrapper to query a collection by vector embedding.
        `where` should be a metadata filter dict (Chroma supports a simple 'where' map)
        """
        try:
            col = self.client.get_collection(name=collection_name)
        except Exception:
            raise RuntimeError(f"Collection {collection_name} not found")

        # Chroma expects include to be a subset of allowed fields
        allowed = {"documents","embeddings","metadatas","distances","uris","data"}
        include = [i for i in (include or []) if i in allowed]
        res = col.query(query_embeddings=[embedding], n_results=n_results, where=where, include=include)
        return res
