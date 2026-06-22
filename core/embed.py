import ollama
import json
import chromadb
import logging
import os

if not os.path.exists("logs/"):
    os.makedirs("logs/")
logging.basicConfig(filename="logs/embed.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_chunks(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks

def generate_embeddings(chunk_text, chunk_id):
    """
    Generates embeddings via Ollama.
    FIXED: Now takes chunk_id explicitly to prevent NameError on logging failure.
    """
    if not chunk_text.strip():
        return None  # Return None for empty or whitespace-only text

    try:
        response = ollama.embed(
            model="nomic-embed-text",
            input=chunk_text
        )
        # Safely extract the vector array
        return response.embeddings[0]

    except Exception as e:
        logger.error(f"Chunk {chunk_id} embedding generation failed: {e}")
        print(f"✗ Failed to embed chunk {chunk_id}. See logs/embed.log")
        return None

def get_collection(reset=False):
    logger.info("Initializing ChromaDB client.")
    client = chromadb.PersistentClient(path="data/vector_db")

    collection_name = "knowledge_base"

    if reset:
        try:
            logger.info(f"Resetting collection: {collection_name}")
            client.delete_collection(collection_name)
            logger.info(f"Collection '{collection_name}' deleted successfully.")
        except Exception as e:
            logger.warning(f"Collection not found during reset: {e}")
            pass
    
    try:
        collection = client.get_collection(collection_name)
        logger.info(f"Collection '{collection_name}' retrieved successfully.")
    except Exception as e:
        collection = client.create_collection(collection_name)
        logger.info(f"Collection '{collection_name}' created successfully.")

    return collection

def build_vector_db(chunks):
    """
    Processes chunks and pushes them to ChromaDB in fast structural batches.
    """
    logger.info("Starting vector database creation.")
    collection = get_collection(reset=False)
    
    # Initialize batch lists to take full advantage of ChromaDB batching speeds
    batch_ids = []
    batch_embeddings = []
    batch_metadatas = []
    batch_documents = []
    
    print(f"Processing and embedding {len(chunks)} chunks via Ollama...")
    
    for idx, chunk in enumerate(chunks, 1):
        chunk_id = chunk["chunk_id"]
        
        # FIX: Passed chunk_id to handle logging exceptions properly
        embedding = generate_embeddings(chunk["text"], chunk_id)
        
        if embedding is not None:
            batch_ids.append(str(chunk_id))
            batch_embeddings.append(embedding)
            batch_metadatas.append({
                "chunk_id": str(chunk_id),
                "source": chunk["source"],
                "section": chunk["section"],
                "subsection": chunk["subsection"],
            })
            batch_documents.append(chunk["text"])
            
            logger.info(f"Successfully processed embedding matrix for chunk '{chunk_id}'")
        else:
            logger.warning(f"Skipping chunk '{chunk_id}' due to empty or invalid embedding.")

        # Print a progress indicator every 100 entries so you aren't staring at a blank screen
        if idx % 100 == 0 or idx == len(chunks):
            print(f"  → Embedded {idx}/{len(chunks)} text items...")

    # -------------------------------------------------------------
    # FIXED: Store all items in a single rapid batch injection pass
    # -------------------------------------------------------------
    if batch_ids:
        try:
            print(f"\nFinalizing write pass: Storing all vectors into ChromaDB...")
            collection.upsert(
            ids=batch_ids,
            embeddings=batch_embeddings,
            metadatas=batch_metadatas,
            documents=batch_documents
            )
            logger.info(
            f"Successfully upserted {len(batch_ids)} vectors."
            )
            print(f"🎉 Success! Upserted {len(batch_ids)} vectors into ChromaDB.")
        except Exception as e:
            logger.error(f"Critical error writing batch payload block directly to storage: {e}")
            print(f"✗ Database write transaction failed: {e}")
    else:
        print("⚠ Error: No valid embeddings were generated to upload.")

    logger.info("Vector database creation completed.")

def embed_chunks(chunks):
    """
    Embed a list of chunks and upsert them
    directly into ChromaDB.
    """

    logger.info(
        f"Embedding {len(chunks)} chunks."
    )

    collection = get_collection(
        reset=False
    )

    batch_ids = []
    batch_embeddings = []
    batch_metadatas = []
    batch_documents = []

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        embedding = generate_embeddings(
            chunk["text"],
            chunk_id
        )

        if embedding is None:
            continue

        batch_ids.append(
            str(chunk_id)
        )

        batch_embeddings.append(
            embedding
        )

        batch_metadatas.append(
            {
                "chunk_id":
                    str(chunk_id),

                "source":
                    chunk["source"],

                "section":
                    chunk["section"],

                "subsection":
                    chunk["subsection"],
            }
        )

        batch_documents.append(
            chunk["text"]
        )

    if not batch_ids:
        print(
            "⚠ No valid embeddings generated."
        )
        return

    collection.upsert(
        ids=batch_ids,
        embeddings=batch_embeddings,
        metadatas=batch_metadatas,
        documents=batch_documents,
    )

    print(
        f"🎉 Upserted "
        f"{len(batch_ids)} chunks."
    )

    logger.info(
        f"Upserted {len(batch_ids)} chunks."
    )
    
def embed_documents():

    chunks_path = "data/processed/chunks.json"

    if not os.path.exists(chunks_path):
        print(
            f"✗ Critical Error: Could not locate '{chunks_path}'."
        )
        return

    chunks = load_chunks(chunks_path)

    build_vector_db(chunks)


if __name__ == "__main__":
    logger.info("Embedding pipeline started.")

    embed_documents()

    logger.info("Embedding pipeline finished.")