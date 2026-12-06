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
#  addding a term's weight once if it appears
def rank_bm25(query, documents):
    """Score and rank documents using BM25."""
    k1 = 1.5
    b = 0.75
    total_documents = len(documents)
    average_length = sum(doc["length"] for doc in documents.values()) / total_documents

    # Count how many documents contain each unique query term.
    idf = {}
    for term in dict.fromkeys(tokenize(query)):
        document_frequency = sum(
            term in doc["counts"] for doc in documents.values()
        )
        idf[term] = math.log10(
            (total_documents - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    ranking = []
    for file_name, document in documents.items():
        length_factor = 1 - b + b * document["length"] / average_length
        score = 0.0

        for term, weight in idf.items():
            term_frequency = document["counts"][term]
            # Repeated matches help, but each extra match helps less.
            score += weight * (
                (k1 + 1) * term_frequency
                / (term_frequency + k1 * length_factor)
            )

        ranking.append((file_name, score))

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

# this is for calculating  the average precision for querry 1

def average_precision(ranking, labels):
    """Average the precision values at ranks with relevant documents."""
    total_relevant = sum(labels.values())
    if total_relevant == 0:
        return 0.0

    relevant_found = 0
    precision_sum = 0.0

    for rank, (file_name, _) in enumerate(ranking, start=1):
        if labels[file_name] == 1:
            relevant_found += 1
            # Record precision at this rank.
            precision_sum += relevant_found / rank

    return precision_sum / total_relevant

folder = Path(__file__).resolve().parent
documents = load_documents(folder / "documents")

# Ask for k once and use it for both queries.
while True:
    try:
        k = int(input(f"How many results should we show (1–{len(documents)})? "))
        if 1 <= k <= len(documents):
            break
    except ValueError:
        pass

    print(f"Enter a whole number from 1 to {len(documents)}.")

ap_scores = []

for query_number in (1, 2):
    # Each query has its own relevance labels and BIM weights.
    query = (folder / f"query{query_number}.txt").read_text(encoding="utf-8").strip()
    labels = load_labels(folder / f"file_label_query{query_number}.txt")
    weights = calculate_bim_weights(query, documents, labels)
    ranking = rank_bim(documents, weights)
    top_results = ranking[:k]

    print(f"\nBIM — Query {query_number} — Top {k}")
    for file_name, score in top_results:
        print(f"RSV{{{file_name}}} = {score:.4f}  Label: {labels[file_name]}")

    precision, recall, f1 = calculate_metrics(top_results, labels)
    print(f"Precision@{k}: {precision:.4f}")
    print(f"Recall@{k}:    {recall:.4f}")
    print(f"F1@{k}:        {f1:.4f}")

    # Use the full ranking for average precision.
    ap = average_precision(ranking, labels)
    ap_scores.append(ap)
    print(f"Average Precision: {ap:.4f}")

map_score = sum(ap_scores) / len(ap_scores)
print(f"\nBIM MAP: {map_score:.4f}")

bm25_ap_scores = []

for query_number in (1, 2):
    query_path = folder / f"query{query_number}.txt"
    query = query_path.read_text(encoding="utf-8").strip()
    labels = load_labels(folder / f"file_label_query{query_number}.txt")

    ranking = rank_bm25(query, documents)
    top_results = ranking[:k]

    print(f"\nBM25 — Query {query_number} — Top {k}")
    for file_name, score in top_results:
        print(f"RSV{{{file_name}}} = {score:.4f}  Label: {labels[file_name]}")

    # Evaluate the results shown to the user.
    precision, recall, f1 = calculate_metrics(top_results, labels)
    print(f"Precision@{k}: {precision:.4f}")
    print(f"Recall@{k}:    {recall:.4f}")
    print(f"F1@{k}:        {f1:.4f}")

    # Average precision uses the full ranking.
    ap = average_precision(ranking, labels)
    bm25_ap_scores.append(ap)
    print(f"Average Precision: {ap:.4f}")

bm25_map = sum(bm25_ap_scores) / len(bm25_ap_scores)
print(f"\nBM25 MAP: {bm25_map:.4f}")