

from fastapi import (
    FastAPI,
    UploadFile,
    File
)

from pydantic import BaseModel

from fastapi.middleware.cors import CORSMiddleware

from pathlib import Path

import shutil

from core.rag import answer_question

from core.convert import (
    convert_documents,
    convert_file
)

from core.ingest import (
    ingest_documents,
    ingest_file
)

from core.embed import (
    embed_documents,
    embed_chunks
)

app = FastAPI()

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "status": "running"
    }


@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    result = answer_question(
        request.question
    )

    return result


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...)
):

    file_path = RAW_DIR / file.filename

    if file_path.exists():
        return {
            "filename": file.filename,
            "status": "already_exists"
        }

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # ---------------------------------
    # Incremental Pipeline
    # ---------------------------------

    markdown_file = convert_file(
        file_path
    )

    if markdown_file is None:
        return {
            "filename": file.filename,
            "status": "conversion_failed"
        }

    chunks = ingest_file(
        markdown_file
    )

    embed_chunks(
        chunks
    )

    return {
        "filename": file.filename,
        "chunks_added": len(chunks),
        "status": "incremental_upload_complete"
    }

@app.get("/files")
def get_files():
    files = []

    if RAW_DIR.exists():
        for file in RAW_DIR.iterdir():
            if file.is_file():
                files.append(file.name)

    return {"files": files}