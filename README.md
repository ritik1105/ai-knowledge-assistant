# AI Knowledge Assistant

Enterprise-style Retrieval Augmented Generation (RAG) application built using:

- FastAPI
- Next.js
- Ollama
- Qwen 2.5
- nomic-embed-text
- ChromaDB
- MarkItDown

## Features

- Multi-format document ingestion
- Automatic markdown conversion
- Chunking and metadata extraction
- Vector embeddings
- ChromaDB retrieval
- LLM answer generation
- Source citations
- Confidence scoring
- Incremental knowledge base updates
- Modern dark-mode UI

## Architecture

Documents
→ MarkItDown
→ Chunking
→ Embeddings
→ ChromaDB
→ Retrieval
→ Qwen 2.5
→ Answer + Citations

## Tech Stack

Backend:
- FastAPI
- Ollama
- ChromaDB

Frontend:
- Next.js
- React
- TailwindCSS

Embedding Model:
- nomic-embed-text

LLM:
- qwen2.5