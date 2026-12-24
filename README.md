# DocuMind AI — Multi-Document RAG Assistant
**Live Demo:** https://documind-ai-at9t.onrender.com *(Note: Hosted on Render free tier; initial load may take ~30 seconds if idle)*

An end-to-end Retrieval-Augmented Generation (RAG) web application that allows users to upload multiple PDF documents and ask context-aware questions with automated page-level source citations.

## Key Features
- Multi-PDF Knowledge Base: Upload and query across multiple PDFs simultaneously.
- Page-Level Citations: Displays exact file names and page numbers for every answer.
- Overlapping Text Chunking: Splits documents with context overlap for higher search accuracy.
- Conversational Memory: Supports follow-up questions using chat history.

## Tech Stack
- Backend: Python, FastAPI, Uvicorn
- AI & Vector Search: Google Gemini API, FAISS
- Frontend: HTML5, CSS3, Vanilla JavaScript
