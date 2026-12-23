import os
import io
import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

chunks = []
index = None

class QuestionRequest(BaseModel):
    question: str

def get_embedding(text: str):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return np.array(response.embeddings[0].values, dtype="float32")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global chunks, index
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="कृपया सिर्फ PDF फाइल अपलोड करें।")
    
    content = await file.read()
    reader = PdfReader(io.BytesIO(content))
    
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    
    chunk_size = 1000
    chunks = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]
    
    if not chunks:
        raise HTTPException(status_code=400, detail="PDF से टेक्स्ट नहीं निकल पाया।")

    embeddings = np.array([get_embedding(c) for c in chunks])
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    return {"message": f"PDF सफलतापूर्वक प्रोसेस हो गई ({len(chunks)} हिस्सों में)।"}

@app.post("/ask")
async def ask_question(req: QuestionRequest):
    global chunks, index
    if index is None or not chunks:
        raise HTTPException(status_code=400, detail="पहले कोई PDF अपलोड करें।")
    
    q_embedding = np.array([get_embedding(req.question)])
    distances, indices = index.search(q_embedding, k=min(3, len(chunks)))
    
    context = "\n\n".join([chunks[i] for i in indices[0]])
    
    prompt = f"""नीचे दिए गए डॉक्यूमेंट के हिस्से के आधार पर सवाल का सटीक जवाब दें। अगर जवाब डॉक्यूमेंट में नहीं है, तो साफ बता दें।

डॉक्यूमेंट:
{context}

सवाल: {req.question}"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        )
    return {"answer": response.text}
