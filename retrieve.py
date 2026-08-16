from sentence_transformers import SentenceTransformer
import chromadb
from ollama import chat

# Load the same embedding model used during ingestion
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to existing ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get existing collection
collection = client.get_collection("documents")


def search_documents(question, top_k=3):

    # 1. Convert question into embedding
    question_embedding = model.encode(question).tolist()
    print("question_embedding",question_embedding)

    # 2. Search ChromaDB
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    # 3. Prepare results
    retrieved_chunks = []

    for i in range(len(results["documents"][0])):

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"]
        })

    return retrieved_chunks
# --------------------------------------------------
# 4. Build prompt
# --------------------------------------------------

def build_prompt(question, chunks):

    context = "\n\n".join(
        f"Source: {chunk['source']}\n"
        f"Content: {chunk['text']}"
        for chunk in chunks
    )

    prompt = f"""
# You are a question-answering assistant.

# Answer the question ONLY using the information provided
# in the context below.

# Do NOT use your own knowledge.
# Do NOT make assumptions.
# Do NOT invent information.

# If the answer is not present in the provided context,
# respond exactly:

# I don't know based on the provided documents

# Context:
# ----------------
{context}
# ----------------

# Question:
{question}

# Answer:
# """

    return prompt
# --------------------------------------------------
# 5. Send prompt to LLM
# --------------------------------------------------

def generate_answer(question, chunks):

    prompt = build_prompt(question, chunks)

    response = chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]    


if __name__ == "__main__":

    while True:

        question = input("\nEnter your question (or type 'exit'): ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        # Retrieve chunks
        chunks = search_documents(question)

        # Generate answer
        answer = generate_answer(question, chunks)

        # Print answer
        print("\n==============================")
        print("ANSWER")
        print("==============================")
        print(answer)

        # Print sources
        sources = set(
            chunk["source"]
            for chunk in chunks
        )

        print("\n==============================")
        print("SOURCES")
        print("==============================")

        for source in sources:
            print("-", source)