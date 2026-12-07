
from sentence_transformers import SentenceTransformer
import pickle


# Load saved chunks from Step 1
with open("chunks.pkl", "rb") as file:
    chunks = pickle.load(file)


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Generate embeddings for all chunks
embeddings = model.encode(chunks)


# Display results
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))

print("\nFirst chunk:")
print(chunks[0])

print("\nFirst chunk embedding:")
print(embeddings[0])

print("\nEmbedding dimensions:")
print(embeddings.shape)


# Save embeddings for the next step
with open("embeddings.pkl", "wb") as file:
    pickle.dump(embeddings, file)

print("\nEmbeddings saved successfully!")
