import chromadb
client = chromadb.PersistentClient(path="./chroma_store")
c = client.get_collection("default_collection")
print("count:", c.count())               # number of items
print("first 5:", c.get(limit=5) )