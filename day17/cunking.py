
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)

text = """
Artificial Intelligence is a field of computer science.

Machine Learning is a subset of Artificial Intelligence.

Deep Learning is a subset of Machine Learning.

RAG stands for Retrieval Augmented Generation.
It combines retrieval with language model generation.
"""

# 1. Fixed-size chunking
fixed_splitter = CharacterTextSplitter(
    separator=" ",
    chunk_size=80,
    chunk_overlap=0
)

fixed_chunks = fixed_splitter.split_text(text)

print("FIXED SIZE CHUNKS")
for i, chunk in enumerate(fixed_chunks):
    print(f"\nChunk {i+1}: {chunk}")


# 2. Recursive character chunking
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=10,
    separators=["\n\n", "\n", " ", ""]
)

recursive_chunks = recursive_splitter.split_text(text)

print("\nRECURSIVE CHUNKS")
for i, chunk in enumerate(recursive_chunks):
    print(f"\nChunk {i+1}: {chunk}")


# 3. Overlapping chunking
overlap_splitter = CharacterTextSplitter(
    separator=" ",
    chunk_size=80,
    chunk_overlap=20
)

overlap_chunks = overlap_splitter.split_text(text)

print("\nOVERLAPPING CHUNKS")
for i, chunk in enumerate(overlap_chunks):
    print(f"\nChunk {i+1}: {chunk}")
