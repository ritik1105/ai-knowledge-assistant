from pathlib import Path
import json

# Modified Chunking parameters for shorter, high-density RAG datasets
# We target a smaller, overlapping sliding character window to maximize chunks safely.
CHARACTER_CHUNK_SIZE = 800  # Roughly 35-40 words per chunk
CHARACTER_OVERLAP = 150      # Roughly 12-15 words of overlap
STEP = CHARACTER_CHUNK_SIZE - CHARACTER_OVERLAP

# Project directories
BASE_DIR = Path(__file__).parent.parent
MARKDOWN_DIR = BASE_DIR / "data" / "markdown"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

def get_markdown_files(directory):
    """Recursively get all markdown files in the specified directory."""
    return list(Path(directory).rglob("*.md"))

def read_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return ""

import re

def extract_sections(content):
    """
    An ultra-robust section extractor that catches Markdown, HTML, 
    and Bolded variations of sub-headers to fix the 'General' bug permanently.
    """
    sections = []
    
    current_section = "Document Introduction"
    current_subsection = "General"
    buffer = []

    lines = content.splitlines()

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue

        # 1. Standardize cleaning variations (remove bold markers from headers if present)
        clean_line = line_stripped.replace("**", "").replace("__", "").strip()

        # -------------------------------------------------------------
        # DETECT MAIN SECTIONS (H1 / # / Underlined with ===)
        # -------------------------------------------------------------
        if line_stripped.startswith("# ") or line_stripped.startswith("<h1>") or (line_stripped.startswith("===") and buffer):
            if buffer:
                # If we hit an underline match, the header text is actually the last item in the buffer
                section_content = " ".join(buffer[:-1]) if line_stripped.startswith("===") else " ".join(buffer)
                if section_content.strip():
                    sections.append({
                        "section": current_section,
                        "subsection": current_subsection,
                        "content": section_content
                    })
            
            if not line_stripped.startswith("==="):
                current_section = re.sub(r'<[^>]*>', '', line_stripped.lstrip("# ")).strip()
            elif buffer:
                current_section = buffer[-1]
                
            current_subsection = "General"
            buffer = []

        # -------------------------------------------------------------
        # DETECT SUBSECTIONS (## / ### / <h2> / <h3> / Bold text alone)
        # -------------------------------------------------------------
        elif (
            line_stripped.startswith("## ") or 
            line_stripped.startswith("### ") or 
            line_stripped.startswith("<h2>") or 
            line_stripped.startswith("<h3>") or
            # Catch plain lines that match common header properties (e.g., "2.1 Standard Operating Hours")
            re.match(r'^\d+\.\d+\s+[A-Z]', clean_line) or
            # Catch completely bolded standalone lines often spit out by converters
            (line_stripped.startswith("**") and line_stripped.endswith("**") and len(clean_line.split()) <= 6)
        ):
            # Save whatever text was active under the previous subsection context
            if buffer:
                sections.append({
                    "section": current_section,
                    "subsection": current_subsection,
                    "content": " ".join(buffer)
                })
            
            # Clean up raw markdown/HTML syntax to extract the raw text title
            sub_title = re.sub(r'<[^>]*>', '', line_stripped).lstrip("# ").replace("**", "").strip()
            current_subsection = sub_title if sub_title else "General"
            buffer = []

        # -------------------------------------------------------------
        # REGULAR CONTENT LINES
        # -------------------------------------------------------------
        else:
            buffer.append(line_stripped)

    # Catch the remaining block at the end of the file loop execution
    if buffer:
        sections.append({
            "section": current_section,
            "subsection": current_subsection,
            "content": " ".join(buffer)
        })

    return sections

import hashlib

def chunk_text(markdown_files):
    """
    Create highly granular chunks using a character window over text segments.

    Gate 6B:
    Uses deterministic hash-based chunk IDs so that the same chunk
    always gets the same ID across rebuilds.
    """

    chunks = []

    for file in markdown_files:
        content = read_file(file)

        if not content.strip():
            continue

        sections = extract_sections(content)

        for section_data in sections:
            section = section_data["section"]
            subsection = section_data["subsection"]
            text_content = section_data["content"]

            for start in range(
                0,
                len(text_content),
                STEP
            ):
                end = start + CHARACTER_CHUNK_SIZE

                chunk_text_segment = (
                    text_content[start:end]
                    .strip()
                )

                if len(chunk_text_segment) < 15:
                    continue

                
                chunk_id = hashlib.md5(
                    (
                        f"{file.name}|"
                        f"{section}|"
                        f"{subsection}|"
                        f"{start}"
                    ).encode("utf-8")
                ).hexdigest()

                chunk_object = {
                    "chunk_id": chunk_id,
                    "source": file.name,
                    "section": section,
                    "subsection": subsection,
                    "text": chunk_text_segment,
                }

                chunks.append(chunk_object)

    return chunks

def save_chunks(chunks, json_file):
    Path(json_file).parent.mkdir(parents=True, exist_ok=True)
    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)
    print(f"\n🚀 Success! Generated {len(chunks)} high-density chunks from your current data files.")

def ingest_documents():
    markdown_files = get_markdown_files(MARKDOWN_DIR)

    print(
        f"Found {len(markdown_files)} markdown files."
    )

    chunks = chunk_text(markdown_files)

    save_chunks(
        chunks,
        PROCESSED_DIR / "chunks.json"
    )

def ingest_file(markdown_file):
    """
    Process a single markdown file and return
    its generated chunks.
    """

    markdown_file = Path(markdown_file)

    if not markdown_file.exists():
        print(
            f"✗ Markdown file not found: "
            f"{markdown_file}"
        )
        return []

    chunks = chunk_text(
        [markdown_file]
    )

    print(
        f"✓ Generated "
        f"{len(chunks)} chunks from "
        f"{markdown_file.name}"
    )

    return chunks

if __name__ == "__main__":
    ingest_documents()