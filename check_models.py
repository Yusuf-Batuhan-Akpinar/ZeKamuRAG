"""Seçili sağlayıcıda (.env) kullanılabilen modelleri listeler."""

from dotenv import load_dotenv

from llm import get_api_key, get_provider

load_dotenv()

try:
    key = get_api_key()
except ValueError as e:
    raise SystemExit(f"Hata: {e}")

print(f"Kullanılabilir modeller ({get_provider()}):")
if get_provider() == "gemini":
    from google import genai
    for model in genai.Client(api_key=key).models.list():
        if "generateContent" in (model.supported_actions or []):
            print(model.name.removeprefix("models/"))
else:
    from groq import Groq
    for model in Groq(api_key=key).models.list().data:
        print(model.id)
