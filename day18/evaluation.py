
# Relevant documents
relevant_documents = {"doc1", "doc2", "doc3", "doc4"}

# Documents retrieved by our RAG system
retrieved_documents = {"doc1", "doc2", "doc5"}

# Find relevant retrieved documents
relevant_retrieved = (
    relevant_documents.intersection(retrieved_documents)
)

# Calculate precision
precision = (
    len(relevant_retrieved) / len(retrieved_documents)
)

# Calculate recall
recall = (
    len(relevant_retrieved) / len(relevant_documents)
)

# Calculate F1 score
if precision + recall > 0:
    f1 = 2 * precision * recall / (precision + recall)
else:
    f1 = 0

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))
