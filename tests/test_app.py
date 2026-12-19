"""Uygulama testleri. Ağ, API anahtarı veya model indirme gerektirmez."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rag_class():
    from app import RAGSystem
    return RAGSystem


def make_rag(rag_class, docs, chain):
    rag = rag_class.__new__(rag_class)  # model yükleyen __init__ atlanır
    rag.retriever = SimpleNamespace(invoke=lambda q: docs)
    rag.rag_chain = SimpleNamespace(invoke=chain)
    return rag


def test_pdf_sayfasi_kaynakta_1_tabanli(rag_class, tmp_path):
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=200)
    pdf = tmp_path / "rapor.pdf"
    writer.write(pdf)

    docs = PyPDFLoader(str(pdf)).load()
    response = make_rag(rag_class, docs, lambda q: "yanıt").query("soru")

    assert response["answer"] == "yanıt"
    assert [s["page"] for s in response["source_documents"]] == [1, 2, 3]


def test_kota_hatasi_anlasilir_mesaj_verir(rag_class):
    def fail(question):
        raise RuntimeError("Error code: 429")

    response = make_rag(rag_class, [], fail).query("soru")
    assert "limiti aşıldı" in response["answer"]
    assert response["source_documents"] == []


def test_api_anahtari_yoksa_hata(rag_class, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        rag_class()


def test_env_ornegi_koddaki_anahtari_icerir():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=" in text


def test_arayuz_kaynak_kartini_gosterir(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "deneme-modeli")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert "deneme-modeli" in at.sidebar.caption[0].value

    source = {
        "content": "<b>2025</b> bütçe",
        "source": "data/rapor.pdf",
        "page": 4,
        "score": 62.5,
        "details": {"accessibility": 25, "consistency": 17.5, "recency": 0, "accountability": 20},
    }
    at.session_state.rag_system = SimpleNamespace(
        query=lambda q: {"answer": "yanıt", "source_documents": [source]}
    )
    at.session_state.system_status = "Sistem hazır"
    at.chat_input[0].set_value("soru").run()

    assert not at.exception
    card = next(m.value for m in at.markdown if "source-card" in m.value and "KAYNAK" in m.value)
    assert "rapor.pdf (Sayfa 4)" in card
    assert "62.5/100" in card
    assert "Tutarlılık: 17.5/35" in card
    assert "Hesap Verebilirlik: 20/20" in card
    assert "&lt;b&gt;2025" in card


def test_ayarlari_farkli_indeks_kullanilmaz(rag_class, tmp_path):
    from langchain_core.embeddings import DeterministicFakeEmbedding

    def new_rag():
        rag = rag_class.__new__(rag_class)
        rag.vector_db_path = str(tmp_path)
        rag.embeddings = DeterministicFakeEmbedding(size=4)
        return rag

    assert not new_rag().load_vectorstore()
    new_rag().create_vectorstore([Document(page_content="metin")])
    assert new_rag().load_vectorstore()
    (tmp_path / "ayarlar.txt").write_text("başka-model 5000/300", encoding="utf-8")
    assert not new_rag().load_vectorstore()
