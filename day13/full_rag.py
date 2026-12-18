
import os
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq client
client = Groq(api_key=my_api_key)

groqmodel = "llama-3.3-70b-versatile"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Knowledge base
documents = [
    "Employees receive 24 days of paid leave per year.",

    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",

    "Employees receive Rs 3000 per month for gym reimbursement.",

    "Employees can claim Rs 2000 per month for home internet.",

    "Employees have a 90 day notice period."
]

# Generate document embeddings
document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

print("Document embeddings shape:", document_embeddings.shape)


# Calculate cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b)


# Retrieve the most relevant document
def retrieve(query_embedding):
    scores = []

    for i, document_embedding in enumerate(document_embeddings):
        score = cosine_similarity(query_embedding, document_embedding)
        scores.append((score, documents[i]))

    scores.sort(reverse=True, key=lambda x: x[0])

    return scores[0]


# Generate answer using Groq
def ask_llm(question, context):

    sys_prompt = f"""
    Answer in one line only.
    Answer only based on the given context.
    Do not hallucinate.
    If the answer is not available in the context,
    say "I don't know based on the provided information."

    Context:
    {context}
    """

    messages = [
        {
            "role": "system",
            "content": sys_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = client.chat.completions.create(
        model=groqmodel,
        messages=messages,
        temperature=0.2
    )

    return response.choices[0].message.content


# Main RAG pipeline
while True:

    query = input("\nAsk a question (type exit to stop): ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    # Convert query into embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Retrieve relevant document
    score, context = retrieve(query_embedding)

    print("\nSimilarity Score:", round(float(score), 4))
    print("Retrieved Context:", context)

    # Generate answer
    answer = ask_llm(query, context)

    print("\nAI Answer:", answer)
