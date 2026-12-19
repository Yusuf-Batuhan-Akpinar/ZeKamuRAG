import pytest

from llm import create_llm, get_api_key, get_model


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(name, "")


def test_varsayilan_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "deneme")
    llm = create_llm()
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    assert get_model() in llm.model
    assert get_model().startswith("gemini-")


def test_groq_ve_model_secilebilir(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    monkeypatch.setenv("LLM_MODEL", "baska-model")
    monkeypatch.setenv("GROQ_API_KEY", "deneme")
    llm = create_llm()
    assert type(llm).__name__ == "ChatGroq"
    assert llm.model_name == "baska-model"


def test_eksik_anahtar_ve_gecersiz_saglayici(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "deneme")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        get_api_key()
    monkeypatch.setenv("LLM_PROVIDER", "yok")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        get_api_key()
