from flask import Flask, render_template, request, jsonify
from retrieve import search_documents, generate_answer

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():

    question = request.json["question"]

    chunks = search_documents(question)

    answer = generate_answer(question, chunks)

    sources = list(set(
        chunk["source"]
        for chunk in chunks
    ))

    return jsonify({
        "answer": answer,
        "sources": sources
    })


if __name__ == "__main__":
    app.run(debug=True)