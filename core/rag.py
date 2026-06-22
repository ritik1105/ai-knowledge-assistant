import ollama
import time

from core.retrieve import query_vector_db
from utils.logger import log_query
from utils.redaction import redact
# --------------------------------------------------
# Retrieval Configuration
# --------------------------------------------------

DEFAULT_THRESHOLD = 2.0


# --------------------------------------------------
# Filtering
# --------------------------------------------------

def filter_chunks(chunks, threshold=DEFAULT_THRESHOLD):
    """
    Remove irrelevant chunks based on distance score.
    Lower distance = better match.
    """
    return [
        chunk
        for chunk in chunks
        if chunk.get("distance", 999) <= threshold
    ]


# --------------------------------------------------
# Context Builder
# --------------------------------------------------

def build_context(chunks):
    if not chunks:
        return ""

    context_blocks = []

    for chunk in chunks:
        block = (
            f"Source: {chunk.get('source', 'Unknown')}\n"
            f"Section: {chunk.get('section', 'Unknown')}\n"
            f"Subsection: {chunk.get('subsection', 'General')}\n\n"
            f"{chunk.get('text', '')}"
        )

        context_blocks.append(block)

    return "\n\n-------------------------\n\n".join(context_blocks)


# --------------------------------------------------
# Prompt Builder
# --------------------------------------------------

def build_prompt(context, question):

    return f"""
You are an AI Knowledge Assistant.

Rules:
- Use ONLY the information present in CONTEXT.
- Do not invent facts.
- Do not use outside knowledge.
- If the answer cannot be found, reply exactly:
Information not found in knowledge base.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""


# --------------------------------------------------
# Citations
# --------------------------------------------------
def build_citations(chunks):

    citations = []
    seen = set()

    for chunk in chunks:

        key = (
            chunk["source"],
            chunk.get("section")
        )

        if key in seen:
            continue

        seen.add(key)

        citations.append({
            "source": chunk["source"],
            "section": chunk.get("section", "")
        })

    return citations

# --------------------------------------------------
# Confidence Score
# --------------------------------------------------

def get_confidence(chunks):

    if not chunks:
        return "Low"

    distances = [
        chunk["distance"]
        for chunk in chunks
    ]

    avg_distance = sum(distances) / len(distances)
    best_distance = min(distances)

    if best_distance <= 0.85 and avg_distance <= 0.95:
        return "High"

    if best_distance <= 1.0:
        return "Medium"

    return "Low"


# --------------------------------------------------
# Source Formatter
# --------------------------------------------------

def format_sources(chunks):

    unique_sources = []
    seen = set()

    for chunk in chunks:

        source = (
            chunk["source"],
            chunk["section"]
        )

        if source not in seen:
            unique_sources.append(
                f"{chunk['source']} → {chunk['section']}"
            )
            seen.add(source)

    return unique_sources


# --------------------------------------------------
# Main API Function
# --------------------------------------------------

def answer_question(
    question,
    top_k=5,
    threshold=DEFAULT_THRESHOLD
):
    """
    FastAPI-friendly RAG function.

    Returns:
    {
        "answer": "...",
        "citations": [...],
        "confidence": "High"
    }
    """
    question = redact(question)
    start_time = time.time()

    # ----------------------------------------
    # Retrieve
    # ----------------------------------------
    raw_chunks = query_vector_db(
        question,
        top_k=top_k
    )



    # ----------------------------------------
    # Filter
    # ----------------------------------------
    chunks = filter_chunks(
        raw_chunks,
        threshold
    )
    chunk_ids = [
    chunk.get("chunk_id", "unknown")
    for chunk in chunks
    ]

    

    if not chunks:

        print("\nNo chunks passed threshold filtering.")

        latency = round(
            time.time() - start_time,
            2
        )

        log_query(
            question=question,
            answer="Information not found in knowledge base.",
            latency=latency,
            confidence="Low",
            chunk_ids=[],
            citations=[]
        )

        return {
            "answer": "Information not found in knowledge base.",
            "citations": [],
            "confidence": "Low"
        }

    # ----------------------------------------
    # Build Context
    # ----------------------------------------
    context = build_context(chunks)
    

    # ----------------------------------------
    # Build Prompt
    # ----------------------------------------
    prompt = build_prompt(
        context,
        question
    )

    # ----------------------------------------
    # Generate Answer
    # ----------------------------------------
    try:

        print("\n========== GENERATING ANSWER ==========")

        full_response = []

        stream = ollama.generate(
            model="qwen2.5",
            prompt=prompt,
            stream=True
        )

        for chunk in stream:

            if hasattr(chunk, "response"):
                token = chunk.response

            elif isinstance(chunk, dict):
                token = chunk.get(
                    "response",
                    ""
                )

            else:
                token = ""

            full_response.append(token)

        answer = "".join(
            full_response
        ).strip()


        if answer.startswith(
            "Information not found in knowledge base."
        ):
            answer = "Information not found in knowledge base."

        if not answer:
            answer = (
                "Information not found in knowledge base."
            )

    except Exception as e:

        print(
            f"\nGeneration Error: {e}"
        )

        latency = round(
            time.time() - start_time,
            2
        )

        log_query(
            question=question,
            answer="Generation failure.",
            latency=latency,
            confidence="Low",
            chunk_ids=chunk_ids,
            citations=[]
        )

        return {
            "answer": "Generation failure.",
            "citations": [],
            "confidence": "Low"
        }
    
    latency = round(
        time.time() - start_time,
        2
    )

    citations = build_citations(
        chunks
    )

    confidence = get_confidence(
        chunks
    )

    result = {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,

        # Evaluation support
        "chunk_ids": chunk_ids,
        "context": context
    }

    log_query(
        question=question,
        answer=answer,
        latency=latency,
        confidence=confidence,
        chunk_ids=chunk_ids,
        citations=citations
    )

    return result


# --------------------------------------------------
# Terminal Streaming Version
# --------------------------------------------------

def answer_question_stream(
    question,
    top_k=4,
    threshold=DEFAULT_THRESHOLD
):

    raw_chunks = query_vector_db(
        question,
        top_k=top_k
    )

    chunks = filter_chunks(
        raw_chunks,
        threshold
    )

    if not chunks:
        print("\nAnswer:")
        print("Information not found in knowledge base.")

        return {
            "answer": "Information not found in knowledge base.",
            "citations": [],
            "confidence": "Low"
        }

    context = build_context(chunks)

    prompt = build_prompt(
        context,
        question
    )

    print("\nAnswer:\n", end="")

    full_response = []

    response = ollama.generate(
        model="qwen2.5",
        prompt=prompt,
        stream=False
    )

    answer = response["response"].strip()

    for chunk in stream:

        token = chunk.response

        print(token, end="", flush=True)

        full_response.append(token)

    print("\n")

    return {
        "answer": "".join(full_response),
        "citations": build_citations(chunks),
        "confidence": get_confidence(chunks)
    }


if __name__ == "__main__":

    print("=== COMPANY KNOWLEDGE ASSISTANT ===")

    question = input("Ask a question: ")

    if question.strip():

        result = answer_question_stream(question)

        print("\n" + "=" * 50)
        print("CITATIONS")
        print("=" * 50)

        for citation in result["citations"]:
            print(
                f"- {citation['source']} → {citation['section']}"
            )

        print("\nConfidence:", result["confidence"])

    else:
        print("Empty query entered.")