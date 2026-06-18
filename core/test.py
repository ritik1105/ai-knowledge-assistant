from convert import convert_file
from ingest import ingest_file
from embed import embed_chunks

markdown_file = convert_file(
    "data/raw/test.pdf"
)

chunks = ingest_file(
    markdown_file
)

embed_chunks(chunks)