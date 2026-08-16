print("script of embed_store.py")
from sentence_transformers import SentenceTransformer
import chromadb

from ingest import main


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Create persistent ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# Create collection
collection = client.get_or_create_collection(
    name="documents"
)


def create_embeddings_and_store():

    # Get chunks from ingest.py
    chunks = main()

    documents = []
    metadatas = []
    ids = []

    for chunk in chunks:

        documents.append(chunk["text"])
        print("documents-----",documents)

        metadatas.append({
            "source": chunk["source"]
        })

        ids.append(str(chunk["id"]))


    # Generate embeddings
    embeddings = model.encode(documents).tolist()


    # Store chunks + embeddings + metadata
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )


    print(f"Stored {len(chunks)} chunks in ChromaDB")


if __name__ == "__main__":
    create_embeddings_and_store()