# Guillaume Girishya
# CSC734 - Homework 04

from pathlib import Path
from collections import Counter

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

# Find the data files in the same folder as this script.
folder = Path(__file__).resolve().parent

query = (folder / "query1.txt").read_text(encoding="utf-8").strip()
labels = load_labels(folder / "file_label_query1.txt")
documents = load_documents(folder / "documents")

print("Documents loaded:", len(documents))
print("Word count for 'data' in file_1:", documents["file_1"]["counts"]["data"])
print(query)
print("Total labeled documents:", len(labels))

# Relevant documents have a label of 1, so adding the labels counts them.
print("Relevant documents:", sum(labels.values()))