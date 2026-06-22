from docx import Document
from openpyxl import Workbook
from fastapi.responses import FileResponse
from dotenv import load_dotenv
load_dotenv()
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Depends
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
from auth import verify_token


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


class ExportRequest(BaseModel):
    question: str
    answer: str


@app.get("/")
def home():
    return {
        "status": "running"
    }



@app.post("/ask")
async def ask(
    data: QuestionRequest,
    _=Depends(verify_token)
):
    result = answer_question(
        data.question
    )

    return result


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    _=Depends(verify_token)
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

@app.post("/reindex")
async def reindex(
    _=Depends(verify_token)
):

    convert_documents()

    ingest_documents()

    embed_documents()

    return {
        "message": "Knowledge base rebuilt"
    }

@app.post("/export/excel")
async def export_excel(
    data: ExportRequest,
    _=Depends(verify_token)
):
    
    wb = Workbook()

    ws = wb.active

    ws.append(["Question"])
    ws.append([data.question])

    ws.append([])

    ws.append(["Answer"])
    ws.append([data.answer])

    filepath = "exports/answer.xlsx"

    wb.save(filepath)

    return FileResponse(
        filepath,
        filename="answer.xlsx"
    )


@app.post("/export/docx")
async def export_docx(
    data: ExportRequest,
    _=Depends(verify_token)
):

    # Project root
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Ensure exports folder exists
    export_dir = BASE_DIR / "exports"
    export_dir.mkdir(parents=True,exist_ok=True)

    # Output file
    filepath = export_dir / "answer.docx"

    # Create document
    doc = Document()

    doc.add_heading(
        "AI Knowledge Assistant",
        level=1
    )

    doc.add_heading(
        "Question",
        level=2
    )

    doc.add_paragraph(
        data.question
    )

    doc.add_heading(
        "Answer",
        level=2
    )

    doc.add_paragraph(
        data.answer
    )

    doc.save(filepath)

    return FileResponse(
        path=filepath,
        filename="answer.docx",
        media_type=(
            "application/vnd.openxmlformats-"
            "officedocument.wordprocessingml.document"
        )
    )

@app.get("/files")
def get_files():
    files = []

    if RAW_DIR.exists():
        for file in RAW_DIR.iterdir():
            if file.is_file():
                files.append(file.name)

    return {"files": files}