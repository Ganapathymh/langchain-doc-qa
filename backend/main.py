"""
FastAPI server — same contract as the original doc-qa-bot but backed by LangChain.

Endpoints:
  GET  /health          → {"status": "ok"}
  POST /upload          → multipart PDF → {"session_id", "filename", "chunks", "pages", "characters"}
  POST /ask             → {"session_id", "question"} → {"answer", "sources_used"}
"""

import os
import sys
import tempfile
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))
from qa_engine import QAEngine

app = FastAPI(title="LangChain Doc Q&A API")

# Allow the Vite dev server (port 5173) to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: session_id → QAEngine instance
# Each session holds its own vectorstore + LangChain memory,
# so conversations are fully isolated per uploaded PDF.
sessions: dict[str, QAEngine] = {}


class AskRequest(BaseModel):
    session_id: str
    question:   str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    tmp_path = None
    try:
        # Write the uploaded bytes to a temp file so PyMuPDFLoader can open it
        suffix = f"_{file.filename}"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        engine     = QAEngine()
        info       = engine.load_pdf(tmp_path)
        session_id = str(uuid.uuid4())
        sessions[session_id] = engine

        return {
            "session_id": session_id,
            "filename"  : file.filename,
            **info,          # characters, chunks, pages
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask(req: AskRequest):
    engine = sessions.get(req.session_id)
    if not engine:
        raise HTTPException(status_code=404, detail="Session not found. Please re-upload your PDF.")

    try:
        return engine.ask(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
