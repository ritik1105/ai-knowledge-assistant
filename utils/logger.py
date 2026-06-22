import os
import json
from datetime import datetime

os.makedirs(
    "logs",
    exist_ok=True
)

LOG_FILE = "logs/queries.jsonl"


def log_query(
    question,
    answer,
    latency,
    confidence,
    chunk_ids,
    citations
):

    record = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "latency": latency,
        "confidence": confidence,
        "chunk_ids": chunk_ids,
        "citations": citations
    }

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(record)
            + "\n"
        )