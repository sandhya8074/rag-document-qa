
from sentence_transformers import SentenceTransformer


# Load the same embedding model used in Step 2
model = SentenceTransformer("all-MiniLM-L6-v2")


# Get a question from the user
question = input("Enter your question: ")


# Convert the question into an embedding
question_embedding = model.encode(question)


# Display results
print("\nYour question:")
print(question)

print("\nQuestion embedding:")
print(question_embedding)

print("\nEmbedding dimensions:")
print(question_embedding.shape)
