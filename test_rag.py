"""Unit and integration tests for Gemini RAG Studio."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_engine import (
    RAGChatbot,
    VectorKnowledgeBase,
    chunk_text,
    extract_pages_from_bytes,
)


def _load_server_module():
    spec = importlib.util.spec_from_file_location("chatbot_v2", ROOT / "chatbot_v2 (1).py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_sample_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.drawString(72, 750, text)
    pdf.showPage()
    pdf.save()
    return buf.getvalue()


def test_chunk_text_splits_with_overlap():
    paragraphs = [f"Paragraph {i}. " + ("word " * 40) for i in range(6)]
    long_text = "\n\n".join(paragraphs)
    chunks = chunk_text(long_text, chunk_size=350, chunk_overlap=80)

    assert len(chunks) > 2
    assert all(len(c) <= 420 for c in chunks)
    assert all(c.strip() for c in chunks)


def test_extract_pages_supports_pdf_json_csv_and_txt():
    pdf_bytes = _make_sample_pdf("Quarterly revenue increased by 24 percent.")
    pages = extract_pages_from_bytes("report.pdf", pdf_bytes)
    assert len(pages) == 1
    assert pages[0][0] == 1
    assert "Quarterly revenue" in pages[0][1]

    json_bytes = json.dumps({"service": "rag", "status": "healthy"}).encode("utf-8")
    json_pages = extract_pages_from_bytes("config.json", json_bytes)
    assert '"service": "rag"' in json_pages[0][1]

    csv_bytes = b"name,role\nAlice,Engineer\nBob,Designer\n"
    csv_pages = extract_pages_from_bytes("team.csv", csv_bytes)
    assert "name: Alice | role: Engineer" in csv_pages[0][1]

    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_pages_from_bytes("archive.zip", b"123")


def test_knowledge_base_persistence_and_retrieval(tmp_path):
    store_file = tmp_path / "store.json"
    kb = VectorKnowledgeBase(storage_path=store_file)

    doc1 = kb.add_text(
        title="Deployment Guide",
        text="Our FastAPI service runs on port 8000 and connects to PostgreSQL via SSL.",
        chunk_size=300,
        chunk_overlap=50,
    )
    doc2 = kb.add_text(
        title="Vacation Policy",
        text="Employees receive 20 days of paid annual leave and national holidays.",
        chunk_size=300,
        chunk_overlap=50,
    )

    assert len(kb.documents) == 2
    results, mode = kb.retrieve("What port does FastAPI run on?", top_k=2, mode="tfidf")
    assert mode == "tfidf"
    assert results[0].doc_id == doc1.doc_id
    assert "8000" in results[0].text

    # Reload from disk and verify persistence
    reloaded = VectorKnowledgeBase(storage_path=store_file)
    assert len(reloaded.documents) == 2
    assert reloaded.delete_document(doc2.doc_id) is True
    assert len(reloaded.documents) == 1


def test_hybrid_retrieval_with_mocked_embeddings(tmp_path, monkeypatch):
    bot = RAGChatbot(api_key="test-key", storage_path=tmp_path / "store.json")

    def fake_embed(texts):
        vectors = []
        for t in texts:
            low = t.lower()
            if "apollo" in low or "moon" in low:
                vectors.append([1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0])
        return vectors

    monkeypatch.setattr(bot.client, "embed_texts", fake_embed)

    bot.kb.add_text("Space History", "Apollo 11 landed astronauts on the Moon in 1969.", gemini_client=bot.client)
    bot.kb.add_text("Cooking", "Sourdough bread requires flour, water, salt, and starter.", gemini_client=bot.client)

    results, effective_mode = bot.kb.retrieve(
        "Tell me about the lunar mission",
        top_k=2,
        mode="hybrid",
        gemini_client=bot.client,
    )
    assert effective_mode == "hybrid"
    assert results[0].source_name == "Space History"


def test_rag_chatbot_and_fastapi_endpoints(tmp_path, monkeypatch):
    server_mod = _load_server_module()
    bot = RAGChatbot(api_key="dummy-key", storage_path=tmp_path / "store.json")

    captured = {}

    def fake_generate_chat(model, system_instruction, history, user_prompt, temperature=0.3):
        captured["model"] = model
        captured["system_instruction"] = system_instruction
        captured["history_len"] = len(history)
        captured["user_prompt"] = user_prompt
        return "The deployment uses port 8000 [1]."

    monkeypatch.setattr(bot.client, "embed_texts", lambda texts: None)
    monkeypatch.setattr(bot.client, "generate_chat", fake_generate_chat)

    app = server_mod.create_app(bot=bot)
    client = TestClient(app)

    # UI root loads
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Gemini RAG" in root_resp.text

    # Health & config
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["api_key_configured"] is True

    cfg_resp = client.post("/api/config", json={"top_k": 3, "retrieval_mode": "tfidf"})
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["top_k"] == 3

    # Upload file & add text
    upload_resp = client.post(
        "/api/documents/upload",
        files=[("files", ("architecture.md", b"# Architecture\nThe service listens on port 8000.", "text/markdown"))],
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["total_documents"] == 1

    # Search preview
    search_resp = client.post("/api/search", json={"query": "port 8000"})
    assert search_resp.status_code == 200
    assert len(search_resp.json()["results"]) == 1

    # Chat
    chat_resp = client.post("/api/chat", json={"message": "Which port does the service use?", "session_id": "s1"})
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["used_retrieval"] is True
    assert "[1]" in body["answer"]
    assert body["sources"][0]["source_name"] == "architecture.md"
    assert "Context Excerpts:" in captured["user_prompt"]

    # Clear session & clear KB
    assert client.post("/api/chat/clear", json={"session_id": "s1"}).status_code == 200
    assert client.delete("/api/documents").status_code == 200
    assert client.get("/api/documents").json()["total_documents"] == 0
