
import chromadb
from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Connect to the existing ChromaDB database
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="unemployment_documents"
)


# Get question from the user
question = input("Enter your question: ")


# Convert question into an embedding
question_embedding = model.encode(question)


# Search for the most relevant chunks
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=2
)


# Display retrieved information
print("\nRelevant information from PDF:")

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}:")
    print(document)
