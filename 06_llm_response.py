import chromadb
from sentence_transformers import SentenceTransformer
import ollama

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="unemployment_documents"
)

# Get question from user
question = input("Enter your question: ")

# Convert question into embedding
question_embedding = embedding_model.encode(question)

# Retrieve relevant chunks
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=2
)

# Combine retrieved chunks
context = "\n\n".join(results["documents"][0])

# Generate answer using Ollama
response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "system",
            "content": (
                "Answer using only the provided PDF context. "
                "If the answer is not available in the context, "
                "say that the PDF does not contain the answer."
            )
        },
        {
            "role": "user",
            "content": f"""
PDF Context:
{context}

Question:
{question}
"""
        }
    ]
)

# Display answer
print("\nAnswer:")
print(response["message"]["content"])