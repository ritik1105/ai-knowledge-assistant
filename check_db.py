import chromadb

client = chromadb.PersistentClient(path="data/vector_db")

collection = client.get_collection("knowledge_base")

print("Collection count:", collection.count())