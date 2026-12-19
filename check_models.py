"""Groq hesabında kullanılabilen modelleri listeler."""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("Hata: GROQ_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

print("Kullanılabilir modeller:")
for model in Groq(api_key=api_key).models.list().data:
    print(model.id)
