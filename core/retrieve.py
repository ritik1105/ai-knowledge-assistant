import chromadb
import ollama
import logging
import os

# Align logging patterns with embed.py
if not os.path.exists("logs/"):
    os.makedirs("logs/")
logging.basicConfig(filename="logs/retrieve.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def get_collection():
    """Connects to the persistent local Chroma vector store layer."""
    client = chromadb.PersistentClient(path="data/vector_db")
    return client.get_collection("knowledge_base")

def expand_query(question):
    question = question.lower()

    synonyms = {
        "policy": "rules guidelines process",
        "carry forward": "carry forward unused leave days",
        "leave": "leave vacation annual leave",
    }

    expanded = question

    for term, expansion in synonyms.items():
        if term in question:
            expanded += " " + expansion

    return expanded

def generate_query_embedding(query):
    """Generates the query embedding vector using nomic-embed-text."""
    try:
        response = ollama.embed(
            model="nomic-embed-text",
            input=query 
        )
        # Safely extract response vectors
        if hasattr(response, 'embeddings'):
            return response.embeddings[0]
        elif isinstance(response, dict) and 'embeddings' in response:
            return response['embeddings'][0]
        return response[0]
    except Exception as e:
        logger.error(f"Failed to generate embedding for query string: {e}")
        raise RuntimeError(f"Ollama embedding engine failure: {e}")

def query_vector_db(query,top_k=3):
    """Queries ChromaDB to retrieve context matching the question."""
    collection = get_collection()
    
    expanded_question = expand_query(query)

    query_embedding = generate_query_embedding(
        expanded_question
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    retrieved_chunks = []

    # If the collection search returns completely empty records, prevent index crashes
    if not results or not results["documents"] or not results["documents"][0]:
        print("⚠ No matching context records found in the vector store.")
        return retrieved_chunks

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(
    documents,
    metadatas,
    distances
    ):
        retrieved_chunks.append({
            "chunk_id": meta.get(
                "chunk_id",
                "unknown"
            ),

            "text": doc,

            "source": meta.get(
                "source",
                "Unknown"
            ),

            "section": meta.get(
                "section",
                "General"
            ),

            "subsection": meta.get(
                "subsection",
                "General"
            ),

            "distance": dist
    })

    # FIXED: Replaced unconfigured asyncio logger with safe standard logging utilities
    logger.info(f"Executed query. Collection total count context: {collection.count()}")
    
    return retrieved_chunks


if __name__ == "__main__":
    
    question = "How many annual leaves do employees receive?"
    print(f"Searching index for question: '{question}'\n")
    
    try:
        results = query_vector_db(question, top_k=3)

        # Print out the results dynamically in a clean readable layout
        for i, chunk in enumerate(results, 1):
            print(f"--- MATCHING RESULT #{i} (Score Distance: {chunk['distance']:.4f}) ---")
            print(f"📂 Source Document : {chunk['source']}")
            print(f"🏷 Section/Sub-sec : {chunk['section']} → {chunk['subsection']}")
            print(f"📖 Context Snippet : {chunk['text']}\n")
            
    except Exception as e:
        print(f"✗ Retrieval run failed: {e}")