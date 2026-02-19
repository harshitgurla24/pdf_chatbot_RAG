from flask import Flask, render_template, request, jsonify, session
from werkzeug.exceptions import RequestEntityTooLarge
from app.loader import load_pdf
from app.splitter import split_documents
from app.embeddings import get_embeddings
from app.vector_store import create_vector_store
from app.llm import get_llm
from app.rag_pipline import generate_answer

import os
import uuid

app = Flask(__name__)
app.secret_key = "rag-secret-key-2024"
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max upload

MAX_PDF_MB = 50

UPLOAD_FOLDER = "uploaded_pdfs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global store: session_id -> vectorstore
vectorstores = {}

embeddings = get_embeddings()
llm = get_llm()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "pdf" not in request.files:
        return jsonify({"error": "No PDF file received"}), 400

    file = request.files["pdf"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are allowed"}), 400

    # File size check
    file.seek(0, 2)
    file_size_mb = file.tell() / (1024 * 1024)
    file.seek(0)
    if file_size_mb > MAX_PDF_MB:
        return jsonify({"error": f"File too large ({file_size_mb:.1f} MB). Maximum allowed size is {MAX_PDF_MB} MB."}), 400

    session_id = str(uuid.uuid4())
    pdf_path = os.path.join(UPLOAD_FOLDER, f"{session_id}.pdf")
    file.save(pdf_path)

    try:
        documents = load_pdf(pdf_path)
        docs = split_documents(documents)
        vectorstore = create_vector_store(docs, embeddings)
        vectorstores[session_id] = vectorstore
        session["session_id"] = session_id
        return jsonify({
            "success": True,
            "message": f"PDF loaded! You can now ask questions about '{file.filename}'.",
            "filename": file.filename
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question", "").strip()
    session_id = session.get("session_id")

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    if not session_id or session_id not in vectorstores:
        return jsonify({"error": "Please upload a PDF first"}), 400

    try:
        vectorstore = vectorstores[session_id]
        answer = generate_answer(question, vectorstore, llm)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)

@app.errorhandler(RequestEntityTooLarge)
def file_too_large(e):
    return jsonify({"error": f"File too large. Maximum allowed size is {MAX_PDF_MB} MB."}), 413
