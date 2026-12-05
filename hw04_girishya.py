# Guillaume Girishya
# CSC734 - Homework 04

from pathlib import Path
from collections import Counter
import math

def load_labels(label_path):
    """this helps read each document's relevance label into a dictionary."""
    labels = {}

    for line in label_path.read_text(encoding="utf-8").splitlines():
        # A row like file_1,0 has the document name and its label.
        file_name, label = line.split(",")
        labels[file_name] = int(label)

    return labels

def tokenize(text):
    """Convert text to lowercase and split it into words."""
    return text.lower().split()


def load_documents(documents_folder):
    """Store each document's word counts and length."""
    documents = {}

    for path in documents_folder.glob("file_*.txt"):
        words = tokenize(path.read_text(encoding="utf-8"))

        # file_1.txt becomes file_1 so it matches the label file.
        documents[path.stem] = {
            "counts": Counter(words),
            "length": len(words),
        }

    return documents

def calculate_bim_weights(query, documents, labels):
    """Calculate one smoothed BIM weight for each query term."""
    total_documents = len(documents)  # N
    total_relevant = sum(labels.values())  # R
    weights = {}

    # Count each query word once, even if it appears twice in the query.
    for term in dict.fromkeys(tokenize(query)):
        containing_term = 0  # n
        relevant_containing_term = 0  # r

        for file_name, document in documents.items():
            if term in document["counts"]:
                containing_term += 1
                relevant_containing_term += labels[file_name]

        # Compare the odds of seeing the term in each group.
        relevant_odds = (relevant_containing_term + 0.5) / (
            total_relevant - relevant_containing_term + 0.5
        )

        nonrelevant_with_term = containing_term - relevant_containing_term
        nonrelevant_without_term = (
            total_documents - total_relevant - nonrelevant_with_term
        )
        nonrelevant_odds = (nonrelevant_with_term + 0.5) / (
            nonrelevant_without_term + 0.5
        )

        weights[term] = math.log10(relevant_odds / nonrelevant_odds)

    return weights

def rank_bim(documents, weights):
    """finding the BIM Score for` every document and return the highest scores first."""
    ranking = []

    for file_name, document in documents.items():
        score = 0.0

        # Add each matching query term's weight once.
        for term, weight in weights.items():
            if term in document["counts"]:
                score += weight

        ranking.append((file_name, score))

    # here Sort by highest score first, then filename to break ties.
    ranking.sort(key=lambda result: (-result[1], result[0]))
    return ranking

# this funtion is sused to calculate the precision, recall and F1 score for the top results.
def calculate_metrics(top_results, labels):
    """Calculate precision, recall, and F1 for the displayed results."""
    relevant_retrieved = sum(labels[file_name] for file_name, _ in top_results)
    total_relevant = sum(labels.values())

    precision = relevant_retrieved / len(top_results)
    recall = relevant_retrieved / total_relevant if total_relevant else 0.0

    # F1 is zero when the search finds no relevant documents.
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1

# Find the data files in the same folder as this script.
folder = Path(__file__).resolve().parent

query = (folder / "query1.txt").read_text(encoding="utf-8").strip()
labels = load_labels(folder / "file_label_query1.txt")
documents = load_documents(folder / "documents")
weights = calculate_bim_weights(query, documents, labels)
bim_ranking = rank_bim(documents, weights)

print("\nBIM — Query 1 — Top 5")
while True:
    try:
        k = int(input(f"How many results should we show (1–{len(bim_ranking)})? "))
        if 1 <= k <= len(bim_ranking):
            break
    except ValueError:
        pass

    print(f"Enter a whole number from 1 to {len(bim_ranking)}.")

# i want to Use the same top k results for printing and evaluating.
top_results = bim_ranking[:k]

print(f"\nBIM — Query 1 — Top {k}")
for file_name, score in top_results:
    print(f"RSV{{{file_name}}} = {score:.4f}  Label: {labels[file_name]}")

precision, recall, f1 = calculate_metrics(top_results, labels)
print(f"Precision@{k}: {precision:.4f}")
print(f"Recall@{k}:    {recall:.4f}")
print(f"F1@{k}:        {f1:.4f}")   
print(f"BIM weight for 'cathode': {weights['cathode']:.4f}")
print("Documents loaded:", len(documents))
print("Word count for 'data' in file_1:", documents["file_1"]["counts"]["data"])
print(query)
print("Total labeled documents:", len(labels))

# Relevant documents have a label of 1, so adding the labels counts them.
print("Relevant documents:", sum(labels.values()))