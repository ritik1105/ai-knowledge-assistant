from pathlib import Path
import json
import hashlib
import re

# Modified Chunking parameters for shorter, high-density RAG datasets
# We target a smaller, overlapping sliding character window to maximize chunks safely.
CHARACTER_CHUNK_SIZE = 1200  # Roughly 35-40 words per chunk
CHARACTER_OVERLAP = 250      # Roughly 12-15 words of overlap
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

def normalize_text(text):
    """
    Clean and normalize text before chunking.
    Improves embedding quality and retrieval accuracy.
    """

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove markdown headers
    text = re.sub(r'#+\s*', '', text)

    # Replace table separators
    text = re.sub(r'\|+', ' ', text)

    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def extract_sections(content):
    """
    Extract sections/subsections from markdown-like documents.

    Improvements:
    - Preserves line breaks
    - Handles H1/H2/H3 markdown headers
    - Handles numbered subsection titles (1.2 Something)
    - Prevents accidental loss of list items
    - Much simpler and more predictable
    """

    sections = []

    current_section = "Document Introduction"
    current_subsection = "General"

    buffer = []

    def save_buffer():
        nonlocal buffer

        if buffer:
            sections.append({
                "section": current_section,
                "subsection": current_subsection,
                "content": "\n".join(buffer).strip()
            })
            buffer = []

    lines = content.splitlines()

    for line in lines:

        line = line.rstrip()

        if not line.strip():
            continue

        clean_line = (
            line.replace("**", "")
                .replace("__", "")
                .strip()
        )

        # --------------------------------------------------
        # H1 SECTION
        # --------------------------------------------------
        if line.startswith("# "):

            save_buffer()

            current_section = line[2:].strip()
            current_subsection = "General"

            continue

        # --------------------------------------------------
        # H2 / H3 SUBSECTION
        # --------------------------------------------------
        if line.startswith("## "):

            save_buffer()

            current_subsection = line[3:].strip()

            continue

        if line.startswith("### "):

            save_buffer()

            current_subsection = line[4:].strip()

            continue

        # --------------------------------------------------
        # HTML HEADERS
        # --------------------------------------------------
        if line.startswith("<h1>"):

            save_buffer()

            current_section = re.sub(
                r"<[^>]+>",
                "",
                line
            ).strip()

            current_subsection = "General"

            continue

        if line.startswith("<h2>") or line.startswith("<h3>"):

            save_buffer()

            current_subsection = re.sub(
                r"<[^>]+>",
                "",
                line
            ).strip()

            continue

        # --------------------------------------------------
        # NUMBERED SUBSECTION TITLES
        #
        # Example:
        # 1.2 Structural Rating Tier Breakdown
        # 3.4 Promotion Criteria
        # --------------------------------------------------
        if (
            re.match(
                r"^\d+\.\d+\s+.+$",
                clean_line
            )
            and len(clean_line.split()) <= 12
        ):

            save_buffer()

            current_subsection = clean_line

            continue

        # --------------------------------------------------
        # SHORT BOLD TITLES
        # --------------------------------------------------
        if (
            line.startswith("**")
            and line.endswith("**")
            and len(clean_line.split()) <= 8
        ):

            save_buffer()

            current_subsection = clean_line

            continue

        # --------------------------------------------------
        # NORMAL CONTENT
        # --------------------------------------------------
        buffer.append(line)

    save_buffer()

    return sections

def chunk_text(markdown_files):
    """
    Gate 6B - Robust Chunking

    Improvements:
    - Deterministic chunk IDs
    - Never discards valid text
    - Preserves tail content
    - Handles short sections correctly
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
            text_content = normalize_text(section_data["content"])

            if not text_content:
                continue

            text_length = len(text_content)

            # --------------------------------------------------
            # Small sections
            # Store entire section as a single chunk
            # --------------------------------------------------
            if text_length <= CHARACTER_CHUNK_SIZE:

                chunk_id = hashlib.md5(
                    (
                        f"{file.name}|"
                        f"{section}|"
                        f"{subsection}|"
                        f"0"
                    ).encode("utf-8")
                ).hexdigest()

                chunks.append({
                    "chunk_id": chunk_id,
                    "source": file.name,
                    "section": section,
                    "subsection": subsection,
                    "text": text_content,
                })

                continue

            # --------------------------------------------------
            # Large sections
            # Sliding window chunking
            # --------------------------------------------------
            start = 0

            while start < text_length:

                end = min(
                    start + CHARACTER_CHUNK_SIZE,
                    text_length
                )

                chunk_text_segment = (
                    text_content[start:end]
                    .strip()
                )

                # Only skip truly empty chunks
                if chunk_text_segment:

                    chunk_id = hashlib.md5(
                        (
                            f"{file.name}|"
                            f"{section}|"
                            f"{subsection}|"
                            f"{start}"
                        ).encode("utf-8")
                    ).hexdigest()

                    chunks.append({
                        "chunk_id": chunk_id,
                        "source": file.name,
                        "section": section,
                        "subsection": subsection,
                        "text": chunk_text_segment,
                    })

                start += STEP

    print(f"Generated {len(chunks)} chunks.")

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