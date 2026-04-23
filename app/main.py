"""
main.py – FastAPI backend for the Document Analysis Chatbot.

Endpoints
---------
POST /upload        Upload one or more .pptx / .xlsx / .xls files.
POST /chat          Send a question; get an AI-generated answer.
GET  /chats         List saved chats.
GET  /chats/{id}    Get chat history for a specific chat.
GET  /status        Check whether any documents are loaded.
DELETE /reset       Clear all uploaded documents and reset the index.
GET  /              Serve the frontend HTML.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.parsers import parse_excel, parse_pptx
from app.rag import DocumentChatbot

load_dotenv()

app = FastAPI(title="Document Analysis Chatbot")

# One global chatbot instance (single-user / demo mode).
# For multi-user deployments, replace with a session-keyed store.
chatbot = DocumentChatbot()

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ALLOWED_EXTENSIONS = {".pptx", ".xlsx", ".xls"}


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    chat_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    chat_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Accept .pptx/.xlsx/.xls files, parse them, and add to the RAG index."""
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured on the server.",
        )

    processed = []
    errors = []

    for upload in files:
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            errors.append(f"{upload.filename}: unsupported file type (use .pptx, .xlsx, or .xls)")
            continue

        raw = await upload.read()
        try:
            if suffix == ".pptx":
                chunks = parse_pptx(raw, api_key=os.getenv("OPENAI_API_KEY"))
            else:
                chunks = parse_excel(raw, suffix, api_key=os.getenv("OPENAI_API_KEY"))
        except Exception as exc:
            errors.append(f"{upload.filename}: failed to parse file ({type(exc).__name__}: {exc})")
            continue

        if not chunks:
            errors.append(f"{upload.filename}: no readable content found")
            continue

        try:
            chatbot.add_chunks(chunks)
            chatbot.add_document_name(upload.filename)
            processed.append({"filename": upload.filename, "chunks": len(chunks)})
        except Exception as exc:
            errors.append(f"{upload.filename}: failed to index content ({type(exc).__name__}: {exc})")

    if not processed and errors:
        raise HTTPException(status_code=422, detail=errors)

    return JSONResponse(
        {
            "processed": processed,
            "errors": errors,
            "total_documents": len(chatbot.document_names()),
            "loaded_documents": chatbot.document_names(),
        }
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a question based on the uploaded documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    chat_id = request.chat_id.strip() or "default"
    result = chatbot.query(request.question.strip(), chat_id=chat_id)
    return ChatResponse(answer=result["answer"], sources=result["sources"], chat_id=chat_id)


@app.get("/chats")
async def list_chats(limit: int = 50):
    """List known chats ordered by recent activity."""
    return {"chats": chatbot.list_chats(limit=limit)}


@app.get("/chats/{chat_id}")
async def get_chat(chat_id: str, limit: int = 50):
    """Get recent message history for a chat id."""
    chat_id = chat_id.strip()
    if not chat_id:
        raise HTTPException(status_code=400, detail="chat_id must not be empty.")
    return {"chat_id": chat_id, "messages": chatbot.chat_history(chat_id, limit=limit)}


@app.get("/status")
async def status():
    """Return the current state of the chatbot index."""
    return {
        "ready": chatbot.is_ready(),
        "loaded_documents": chatbot.document_names(),
        "api_key_configured": bool(os.getenv("OPENAI_API_KEY")),
    }


@app.delete("/reset")
async def reset():
    """Clear all uploaded documents and reset the chatbot."""
    chatbot.reset_all()
    return {"message": "Chatbot reset. All documents cleared."}
