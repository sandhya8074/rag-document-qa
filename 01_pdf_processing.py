
import fitz
import pickle


def extract_text_from_pdf(file_path):
    """Extract text from a PDF document."""

    document = fitz.open(file_path)

    text = ""

    for page in document:
        text += page.get_text() + "\n"

    document.close()

    return text


def split_text(text, chunk_size=500, overlap=100):
    """Split text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# PDF file location
pdf_path = "documents/unemployment_india.pdf"


# Extract text from PDF
extracted_text = extract_text_from_pdf(pdf_path)


# Split extracted text into chunks
chunks = split_text(extracted_text)


# Display results
print("Total characters:", len(extracted_text))

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)


# Save chunks for embedding generation
with open("chunks.pkl", "wb") as file:
    pickle.dump(chunks, file)

print("\nChunks saved successfully!")
