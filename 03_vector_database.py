
import chromadb
import pickle


# Load chunks from Step 1
with open("chunks.pkl", "rb") as file:
    chunks = pickle.load(file)


# Load embeddings from Step 2
with open("embeddings.pkl", "rb") as file:
    embeddings = pickle.load(file)


# Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")


# Create or access a collection
collection = client.get_or_create_collection(
    name="unemployment_documents"
)


# Store chunks and their embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings.tolist(),
    documents=chunks
)


# Display results
print("Total documents stored:", collection.count())

print("Vector database created successfully!")
