"""
Yanıt üreten dil modelinin seçimi. Ayarlar .env dosyasından okunur:

    LLM_PROVIDER    gemini (varsayılan) veya groq
    LLM_MODEL       isteğe bağlı; boşsa sağlayıcının varsayılan modeli
    GEMINI_API_KEY / GROQ_API_KEY
"""

import os

PROVIDERS = {
    "gemini": {"key": "GEMINI_API_KEY", "model": "gemini-3.5-flash-lite"},
    "groq": {"key": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
}
GROQ_TEMPERATURE = 0.3  # güncel Gemini modelleri sıcaklık ayarını yok sayar
TIMEOUT = 180  # saniye


def get_provider():
    provider = os.getenv("LLM_PROVIDER", "").strip().lower() or "gemini"
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER geçersiz: {provider}. Seçenekler: {', '.join(PROVIDERS)}")
    return provider


def get_model():
    return os.getenv("LLM_MODEL", "").strip() or PROVIDERS[get_provider()]["model"]


def get_api_key():
    name = PROVIDERS[get_provider()]["key"]
    key = os.getenv(name, "").strip()
    if not key:
        raise ValueError(f"{name} bulunamadı! Lütfen .env dosyasını kontrol edin.")
    return key


def create_llm():
    key = get_api_key()
    if get_provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=get_model(), google_api_key=key, timeout=TIMEOUT, max_retries=2)
    from langchain_groq import ChatGroq
    return ChatGroq(model=get_model(), groq_api_key=key, temperature=GROQ_TEMPERATURE, timeout=TIMEOUT)
