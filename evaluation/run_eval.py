import json
import pandas as pd
from core.rag import answer_question
from evaluation.metrics import (
    recall_at_k,
    citation_coverage,
    grounding_score
)

with open(
    "evaluation/eval_questions.json",
    "r",
    encoding="utf-8"
) as f:
    questions = json.load(f)

results = []

for item in questions:

    question = item["question"]

    response = answer_question(
        question
    )

    recall = recall_at_k(
        item["expected_chunks"],
        response["chunk_ids"]
    )

    coverage = citation_coverage(
        response["citations"],
        response["chunk_ids"]
    )

    grounding = grounding_score(
        response["answer"],
        response["context"]
    )

    results.append({
        "question": question,
        "recall": recall,
        "coverage": coverage,
        "grounding": grounding
    })

df = pd.DataFrame(results)

df.to_csv(
    "evaluation/results.csv",
    index=False
)

print(df)