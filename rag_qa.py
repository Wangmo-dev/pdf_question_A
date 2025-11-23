# rag_qa.py
import os
import torch
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import google.generativeai as genai

# Load models once
print("Loading models...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
qa_pipeline = pipeline(
    "question-answering",
    model="./fine_tuned_qa_model",
    tokenizer="./fine_tuned_qa_model",
    device=0 if torch.cuda.is_available() else -1   # ← THIS LINE CAUSES ERROR
)
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

index = None
chunks = []

def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + " "
    return text.strip()

def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def build_vector_db(pdf_path):
    global index, chunks
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)
    if len(chunks) == 0:
        return "No text found in PDF."
    
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return f"PDF processed! Found {len(chunks)} chunks."

def retrieve_context(question, top_k=3):
    if index is None:
        return None
    q_emb = embedder.encode([question])
    D, I = index.search(np.array(q_emb), top_k)
    return " ".join([chunks[i] for i in I[0]])

def answer_question(question):
    context = retrieve_context(question)
    if not context:
        return "No PDF uploaded yet."

    result = qa_pipeline(question=question, context=context)
    answer = result["answer"].strip()
    score = result["score"]

    if score < 0.15:
        try:
            prompt = f"""Based ONLY on this document content, answer the question.
If the answer is not in the document, say exactly: "Sorry, the uploaded PDF does not contain the answer to your question."

Document:
{context}

Question: {question}

Answer:"""
            response = gemini_model.generate_content(prompt)
            gemini_answer = response.text.strip()
            if "sorry" in gemini_answer.lower() or len(gemini_answer) < 20:
                return "Sorry, the uploaded PDF does not contain the answer to your question."
            return gemini_answer
        except:
            return "Answer confidence low, but Gemini unavailable."
    
    return answer