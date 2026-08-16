from pathlib import Path
from pypdf import PdfReader
import tiktoken


PDF_FOLDER = Path("documents")

CHUNK_SIZE = 300
OVERLAP = 45  # ~15% of 300


# Tokenizer used by OpenAI models
tokenizer = tiktoken.get_encoding("cl100k_base")


def load_pdf(file_path):
    """Extract plain text from a PDF."""
    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text):
    """Split text into ~300-token chunks with 45-token overlap."""

    tokens = tokenizer.encode(text)

    chunks = []

    start = 0

    while start < len(tokens):
        end = start + CHUNK_SIZE

        chunk_tokens = tokens[start:end]

        chunk = tokenizer.decode(chunk_tokens)

        chunks.append(chunk)

        # Move forward by chunk size minus overlap
        start += CHUNK_SIZE - OVERLAP

    return chunks


def main():

    all_chunks = []

    pdf_files = list(PDF_FOLDER.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files\n")

    for pdf_file in pdf_files:

        print(f"Processing: {pdf_file.name}")

        text = load_pdf(pdf_file)

        print(f"Extracted characters: {len(text)}")

        chunks = chunk_text(text)

        print(f"Chunks created: {len(chunks)}\n")

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": len(all_chunks),
                "source": pdf_file.name,
                "text": chunk
            })

    print("=" * 60)
    print(f"TOTAL CHUNKS: {len(all_chunks)}")
    print("=" * 60)

    # Inspect first 3 chunks
    for chunk in all_chunks[:3]:

        print("\n")
        print(f"Chunk ID: {chunk['id']}")
        print(f"Source: {chunk['source']}")
        print("-" * 60)
        print(chunk["text"])
        print("-" * 60)
    return all_chunks;

if __name__ == "__main__":
    main()