import os
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from pypdf import PdfReader
import faiss
import numpy as np
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing in .env file!")

client = genai.Client(api_key=api_key)

app = FastAPI(title="DocuMind AI - Multi-Document RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store chunks with metadata: {"text": ..., "source": ..., "page": ...}
document_chunks = []
faiss_index = None
uploaded_files = []


def chunk_text_with_overlap(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embeddings(texts: List[str]) -> np.ndarray:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
    )
    vectors = [item.values for item in response.embeddings]
    return np.array(vectors, dtype="float32")


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    history: List[ChatMessage] = []


@app.get("/")
def serve_frontend():
    return FileResponse("../index.html")


@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    global document_chunks, faiss_index, uploaded_files

    new_chunks = []
    processed_names = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{file.filename} is not a PDF file.")

        reader = PdfReader(file.file)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                chunks = chunk_text_with_overlap(page_text)
                for chunk in chunks:
                    new_chunks.append({
                        "text": chunk,
                        "source": file.filename,
                        "page": page_num
                    })
        processed_names.append(file.filename)

    if not new_chunks:
        raise HTTPException(status_code=400, detail="No readable text found in uploaded PDFs.")

    texts_to_embed = [item["text"] for item in new_chunks]
    embeddings = get_embeddings(texts_to_embed)

    if faiss_index is None:
        dimension = embeddings.shape[1]
        faiss_index = faiss.IndexFlatL2(dimension)

    faiss_index.add(embeddings)
    document_chunks.extend(new_chunks)
    for name in processed_names:
        if name not in uploaded_files:
            uploaded_files.append(name)

    return {
        "message": f"Successfully indexed {len(processed_names)} PDF(s)!",
        "files": uploaded_files,
        "total_chunks": len(document_chunks)
    }


@app.post("/reset")
def reset_knowledge_base():
    global document_chunks, faiss_index, uploaded_files
    document_chunks = []
    faiss_index = None
    uploaded_files = []
    return {"message": "Knowledge base cleared."}


@app.post("/ask")
def ask_question(request: AskRequest):
    if faiss_index is None or not document_chunks:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF first.")

    question_embedding = get_embeddings([request.question])
    top_k = min(5, len(document_chunks))
    distances, indices = faiss_index.search(question_embedding, top_k)

    retrieved_items = [document_chunks[idx] for idx in indices[0] if idx < len(document_chunks)]

    context_blocks = []
    citations = []
    seen_citations = set()

    for item in retrieved_items:
        context_blocks.append(f"[File: {item['source']}, Page: {item['page']}]\n{item['text']}")
        cite_key = (item["source"], item["page"])
        if cite_key not in seen_citations:
            seen_citations.add(cite_key)
            citations.append({"source": item["source"], "page": item["page"]})

    context_text = "\n\n---\n\n".join(context_blocks)

    history_text = ""
    if request.history:
        recent = request.history[-4:]
        history_text = "Recent Conversation:\n" + "\n".join(
            [f"{msg.role.capitalize()}: {msg.content}" for msg in recent]
        ) + "\n\n"

    prompt = f"""You are DocuMind AI, an accurate and helpful document assistant.
Answer the user's question strictly using the provided document context below.
If the answer is not in the context, clearly say you cannot find it in the uploaded documents.
Cite the file name and page number inline when helpful.

{history_text}Document Context:
{context_text}

User Question: {request.question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2)
    )

    return {
        "answer": response.text,
        "citations": citations
    }
