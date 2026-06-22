import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "evaluation/results.csv"
)

# Recall Chart
plt.figure(figsize=(10, 5))

plt.bar(
    df["question"],
    df["recall"]
)

plt.title("Recall@K")

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "evaluation/recall.png"
)

# Grounding Chart
plt.figure(figsize=(10, 5))

plt.bar(
    df["question"],
    df["grounding"]
)

plt.title("Answer Grounding Score")

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "evaluation/grounding.png"
)
plt.figure(figsize=(10, 5))

plt.bar(
    df["question"],
    df["coverage"]
)

plt.title("Citation Coverage")

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "evaluation/coverage.png"
)
print("Saved evaluation charts.")