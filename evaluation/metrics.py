def recall_at_k(
    expected,
    retrieved
):
    if not expected:
        return 0

    expected = set(expected)
    retrieved = set(retrieved)

    hits = len(
        expected.intersection(
            retrieved
        )
    )

    return hits / len(expected)


def citation_coverage(
    citations,
    retrieved_chunks
):
    if not retrieved_chunks:
        return 0

    return (
        len(citations)
        /
        len(retrieved_chunks)
    )


def grounding_score(
    answer,
    context
):
    answer_words = set(
        answer.lower().split()
    )

    context_words = set(
        context.lower().split()
    )

    overlap = len(
        answer_words.intersection(
            context_words
        )
    )

    return overlap / max(
        len(answer_words),
        1
    )