from pathlib import Path
import chromadb
c = chromadb.PersistentClient(path=Path("./chroma_store").resolve())
print([col.name for col in c.list_collections()])

client = chromadb.PersistentClient(path="./chroma_store")
col = client.get_collection(name="default_collection_default_dataset_sentence-transformers_all-MiniLM-L6-v2")
try:
    print("count:", col.count())          # preferred if supported
except Exception:
    # fallback: fetch metadatas and count
    res = col.get(include=["metadatas"])
    ids_lists = res.get("ids") or []
    print("count (fallback):", sum(len(x) for x in ids_lists))


from backend.app import app
print([r.path for r in app.router.routes])
