
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# Initialize Qdrant
client = QdrantClient(":memory:")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

collection_name = "company_documents"

# Create collection
client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    )
)

# Create sample documents
documents = [
    {
        "id": 1,
        "tenant_id": "company_A",
        "text": "Company A provides 24 days of paid leave."
    },
    {
        "id": 2,
        "tenant_id": "company_A",
        "text": "Company A provides Rs 3000 gym reimbursement."
    },
    {
        "id": 3,
        "tenant_id": "company_B",
        "text": "Company B provides 30 days of paid leave."
    },
    {
        "id": 4,
        "tenant_id": "company_B",
        "text": "Company B provides Rs 5000 gym reimbursement."
    }
]

# Generate embeddings and insert points
points = []

for doc in documents:
    vector = embedding_model.encode(
        doc["text"],
        normalize_embeddings=True
    ).tolist()

    points.append(
        models.PointStruct(
            id=doc["id"],
            vector=vector,
            payload={
                "tenant_id": doc["tenant_id"],
                "text": doc["text"]
            }
        )
    )

client.upsert(
    collection_name=collection_name,
    points=points
)

# Create payload index for tenant filtering
client.create_payload_index(
    collection_name=collection_name,
    field_name="tenant_id",
    field_schema=models.PayloadSchemaType.KEYWORD
)

# User question
query = "How many paid leaves are available?"

query_vector = embedding_model.encode(
    query,
    normalize_embeddings=True
).tolist()

# Assume authenticated server has identified this tenant
authenticated_tenant_id = "company_A"

# Apply tenant filter
query_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="tenant_id",
            match=models.MatchValue(
                value=authenticated_tenant_id
            )
        )
    ]
)

# Search relevant documents
results = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    query_filter=query_filter,
    limit=2
).points

# Display results
for result in results:
    print("\nScore:", result.score)
    print("Tenant:", result.payload["tenant_id"])
    print("Document:", result.payload["text"])
