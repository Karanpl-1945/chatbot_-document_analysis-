"""
rag.py – Build and query a retrieval-augmented generation (RAG) pipeline.

The pipeline:
  1. Accepts a list of document chunks (dicts with 'source' and 'text').
  2. Splits them into smaller chunks using LangChain's text splitter.
  3. Embeds them with OpenAI embeddings and stores them in a FAISS index.
  4. At query time, retrieves the most relevant chunks and passes them
     together with the user's question to an OpenAI chat model.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import deque
from pathlib import Path
from typing import List

import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.schema import AIMessage, Document, HumanMessage, SystemMessage
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert business analyst. You have been given content extracted
from company documents (presentations and spreadsheets). Use ONLY the information
in the context below to answer the user's question.

If the user message is conversational (for example: greeting, thanks, goodbye,
or asks to stop/end chat), respond naturally and briefly without saying that
context is missing.

If the answer is not contained in the context, say so clearly and ask one
helpful follow-up question to guide the user.

Context:
{context}

Question: {question}

Answer (be concise, data-driven, and highlight key numbers or insights where relevant):""",
)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _conversation_short_circuit(question: str) -> dict | None:
    q = _normalize_text(question)

    stop_patterns = {
        "stop",
        "lets stop",
        "let's stop",
        "end",
        "end chat",
        "stop chat",
        "bye",
        "goodbye",
    }
    if q in stop_patterns:
        return {
            "answer": "Sure, we can stop here. Upload more files anytime if you want to continue.",
            "sources": [],
        }

    thanks_patterns = {"thanks", "thank you", "thx"}
    if q in thanks_patterns:
        return {
            "answer": "You're welcome. How can I help next?",
            "sources": [],
        }

    return None


def _looks_like_non_answer(answer: str) -> bool:
    text = _normalize_text(answer)
    markers = [
        "does not provide",
        "cannot provide",
        "not contained in the context",
        "based on the given information",
        "insufficient information",
    ]
    return any(marker in text for marker in markers)


def _is_document_question(question: str) -> bool:
    q = _normalize_text(question)
    document_keywords = [
        "slide",
        "slides",
        "sheet",
        "sheets",
        "spreadsheet",
        "workbook",
        "row",
        "column",
        "cell",
        "table",
        "chart",
        "document",
        "file",
        "uploaded",
        "upload",
        "ppt",
        "pptx",
        "xls",
        "xlsx",
        "data",
        "report",
    ]
    return any(keyword in q for keyword in document_keywords)


class DocumentChatbot:
    """Manages document retrieval and three-layer conversational memory."""

    def __init__(self) -> None:
        self._api_key = os.getenv("OPENAI_API_KEY", "")
        self._vectorstore: FAISS | None = None
        self._qa_chain: RetrievalQA | None = None
        self._doc_names: List[str] = []
        self._session_memories: dict[str, deque[dict]] = {}
        self._session_turn_limit = 16

        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = data_dir / "memory.db"
        self._init_db()

        # Lazy-created embedding model used by both FAISS and semantic memory.
        self._embedding_model: OpenAIEmbeddings | None = None

    def _init_db(self) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    chat_id TEXT PRIMARY KEY,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(chat_id) REFERENCES chats(chat_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(chat_id) REFERENCES chats(chat_id)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _embedding_client(self) -> OpenAIEmbeddings:
        if self._embedding_model is None:
            self._embedding_model = OpenAIEmbeddings(api_key=self._api_key)
        return self._embedding_model

    def _get_session_memory(self, chat_id: str) -> deque[dict]:
        if chat_id not in self._session_memories:
            session = deque(maxlen=self._session_turn_limit)
            for item in self._load_recent_messages(chat_id, limit=self._session_turn_limit):
                session.append(item)
            self._session_memories[chat_id] = session
        return self._session_memories[chat_id]

    def _history_as_text(self, chat_id: str, turns: int = 6) -> str:
        recent = list(self._get_session_memory(chat_id))[-turns:]
        if not recent:
            return ""
        return "\n".join(f"{item['role']}: {item['content']}" for item in recent)

    def _ensure_chat(self, chat_id: str) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "INSERT OR IGNORE INTO chats(chat_id) VALUES (?)",
                (chat_id,),
            )
            conn.execute(
                "UPDATE chats SET updated_at=CURRENT_TIMESTAMP WHERE chat_id=?",
                (chat_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def _save_message(self, chat_id: str, role: str, content: str) -> None:
        self._ensure_chat(chat_id)
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "INSERT INTO messages(chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, role, content),
            )
            conn.execute(
                "UPDATE chats SET updated_at=CURRENT_TIMESTAMP WHERE chat_id=?",
                (chat_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def _load_recent_messages(self, chat_id: str, limit: int = 16) -> List[dict]:
        conn = sqlite3.connect(self._db_path)
        try:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE chat_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()
        finally:
            conn.close()

        rows.reverse()
        return [{"role": role, "content": content} for role, content in rows]

    def _store_semantic_memory(self, chat_id: str, role: str, content: str) -> None:
        text = content.strip()
        if not text or len(text) < 8:
            return

        try:
            vector = self._embedding_client().embed_query(text)
        except Exception:
            return

        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "INSERT INTO semantic_memory(chat_id, role, content, embedding) VALUES (?, ?, ?, ?)",
                (chat_id, role, text, json.dumps(vector)),
            )
            # Keep semantic memory bounded per chat.
            conn.execute(
                """
                DELETE FROM semantic_memory
                WHERE chat_id=? AND id NOT IN (
                    SELECT id FROM semantic_memory WHERE chat_id=? ORDER BY id DESC LIMIT 500
                )
                """,
                (chat_id, chat_id),
            )
            conn.commit()
        finally:
            conn.close()

    def _retrieve_semantic_memory(self, chat_id: str, query: str, top_k: int = 3) -> List[str]:
        try:
            query_vec = np.array(self._embedding_client().embed_query(query), dtype=np.float32)
        except Exception:
            return []

        conn = sqlite3.connect(self._db_path)
        try:
            rows = conn.execute(
                """
                SELECT content, embedding
                FROM semantic_memory
                WHERE chat_id=?
                ORDER BY id DESC
                LIMIT 400
                """,
                (chat_id,),
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            return []

        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0:
            return []

        scored: List[tuple[float, str]] = []
        for content, emb_json in rows:
            try:
                vec = np.array(json.loads(emb_json), dtype=np.float32)
                denom = float(np.linalg.norm(vec) * q_norm)
                if denom == 0:
                    continue
                score = float(np.dot(query_vec, vec) / denom)
                scored.append((score, content))
            except Exception:
                continue

        scored.sort(key=lambda item: item[0], reverse=True)
        return [content for score, content in scored[:top_k] if score > 0.25]

    def _remember(self, chat_id: str, user_text: str, assistant_text: str) -> None:
        user_text = user_text.strip()
        assistant_text = assistant_text.strip()
        memory = self._get_session_memory(chat_id)

        user_item = {"role": "user", "content": user_text}
        assistant_item = {"role": "assistant", "content": assistant_text}
        memory.append(user_item)
        memory.append(assistant_item)

        self._save_message(chat_id, "user", user_text)
        self._save_message(chat_id, "assistant", assistant_text)

        self._store_semantic_memory(chat_id, "user", user_text)
        self._store_semantic_memory(chat_id, "assistant", assistant_text)

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def build_index(self, chunks: List[dict]) -> None:
        """
        Build (or rebuild) the FAISS index from a list of
        {"source": str, "text": str} dicts.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
        )
        documents: List[Document] = []
        for chunk in chunks:
            sub_docs = splitter.create_documents(
                [chunk["text"]],
                metadatas=[{"source": chunk["source"]}],
            )
            documents.extend(sub_docs)

        embeddings = self._embedding_client()
        self._vectorstore = FAISS.from_documents(documents, embeddings)
        self._qa_chain = self._build_chain()

    def add_chunks(self, chunks: List[dict]) -> None:
        """Add more chunks to an existing index (incremental upload)."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        documents: List[Document] = []
        for chunk in chunks:
            sub_docs = splitter.create_documents(
                [chunk["text"]],
                metadatas=[{"source": chunk["source"]}],
            )
            documents.extend(sub_docs)

        embeddings = self._embedding_client()
        if self._vectorstore is None:
            self._vectorstore = FAISS.from_documents(documents, embeddings)
        else:
            new_store = FAISS.from_documents(documents, embeddings)
            self._vectorstore.merge_from(new_store)

        self._qa_chain = self._build_chain()

    def _build_chain(self) -> RetrievalQA:
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=self._api_key,
        )
        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 6},
        )
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": SYSTEM_PROMPT},
            return_source_documents=True,
        )

    def _general_chat(self, question: str, chat_id: str) -> dict:
        """Use regular LLM chat for non-document conversation."""
        try:
            llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.3,
                api_key=self._api_key,
            )
            messages = [
                SystemMessage(
                    content=(
                        "You are a helpful AI assistant. "
                        "Answer naturally and concisely."
                    )
                )
            ]

            semantic_snippets = self._retrieve_semantic_memory(chat_id, question, top_k=3)
            if semantic_snippets:
                memory_block = "\n".join(f"- {text}" for text in semantic_snippets)
                messages.append(
                    SystemMessage(
                        content=(
                            "Relevant long-term memory from this chat:\n"
                            f"{memory_block}"
                        )
                    )
                )

            for item in list(self._get_session_memory(chat_id))[-8:]:
                if item["role"] == "user":
                    messages.append(HumanMessage(content=item["content"]))
                else:
                    messages.append(AIMessage(content=item["content"]))

            messages.append(HumanMessage(content=question))
            response = llm.invoke(messages)
            answer = (response.content or "").strip()
            if not answer:
                answer = "I am here. Ask me anything, or upload files to ask document-based questions."
            return {"answer": answer, "sources": []}
        except Exception:
            return {
                "answer": "I can help with general questions. For document analysis, upload a presentation or spreadsheet.",
                "sources": [],
            }

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, question: str, chat_id: str = "default") -> dict:
        """
        Run a question against the loaded documents.
        Returns {"answer": str, "sources": [str]}.
        """
        short_circuit = _conversation_short_circuit(question)
        if short_circuit is not None:
            self._remember(chat_id, question, short_circuit["answer"])
            return short_circuit

        doc_question = _is_document_question(question)

        if self._qa_chain is None:
            if not doc_question:
                result = self._general_chat(question, chat_id=chat_id)
                self._remember(chat_id, question, result["answer"])
                return result
            result = {
                "answer": "No documents have been uploaded yet. Please upload a presentation or spreadsheet first.",
                "sources": [],
            }
            self._remember(chat_id, question, result["answer"])
            return result

        if not doc_question:
            result = self._general_chat(question, chat_id=chat_id)
            self._remember(chat_id, question, result["answer"])
            return result

        history_text = self._history_as_text(chat_id=chat_id, turns=6)
        semantic_snippets = self._retrieve_semantic_memory(chat_id, question, top_k=3)
        rag_question = question
        if history_text or semantic_snippets:
            semantic_block = ""
            if semantic_snippets:
                semantic_block = "\n".join(f"- {text}" for text in semantic_snippets)

            rag_question = (
                "Use the recent conversation when needed to resolve references like pronouns.\n"
                "Use long-term memory snippets only when they are relevant to the current question.\n"
                f"Conversation:\n{history_text}\n\n"
                f"Long-term memory:\n{semantic_block}\n\n"
                f"Current question: {question}"
            )

        result = self._qa_chain.invoke({"query": rag_question})
        answer = result["result"].strip()

        if _looks_like_non_answer(answer):
            cleaned = {
                "answer": "I could not find that in the uploaded documents yet. Try asking with a sheet name, slide number, or exact column/title.",
                "sources": [],
            }
            self._remember(chat_id, question, cleaned["answer"])
            return cleaned

        sources = list(
            {doc.metadata.get("source", "Unknown") for doc in result.get("source_documents", [])}
        )
        final_result = {"answer": answer, "sources": sources}
        self._remember(chat_id, question, final_result["answer"])
        return final_result

    def chat_history(self, chat_id: str, limit: int = 50) -> List[dict]:
        return self._load_recent_messages(chat_id, limit=limit)

    def list_chats(self, limit: int = 50) -> List[dict]:
        conn = sqlite3.connect(self._db_path)
        try:
            rows = conn.execute(
                """
                SELECT chat_id, updated_at
                FROM chats
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            conn.close()

        return [{"chat_id": chat_id, "updated_at": updated_at} for chat_id, updated_at in rows]

    def reset_all(self) -> None:
        self._vectorstore = None
        self._qa_chain = None
        self._doc_names = []
        self._session_memories.clear()

        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute("DELETE FROM semantic_memory")
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM chats")
            conn.commit()
        finally:
            conn.close()

    def is_ready(self) -> bool:
        return self._vectorstore is not None

    def document_names(self) -> List[str]:
        return self._doc_names

    def add_document_name(self, name: str) -> None:
        if name not in self._doc_names:
            self._doc_names.append(name)
