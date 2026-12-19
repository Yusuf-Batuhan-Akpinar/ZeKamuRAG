"""
Şeffaflık puanı hesaplama.

TÜBİTAK 2209-A başvuru formundaki formül:
    T = 0,25·A + 0,35·C + 0,20·R + 0,20·H
    A: Erişilebilirlik, C: Tutarlılık, R: Güncellik, H: Hesap Verebilirlik

Streamlit'e bağlı değildir; bu yüzden arayüz açılmadan test edilebilir.
"""

import os
import re

WEIGHTS = {
    "accessibility": 0.25,
    "consistency": 0.35,
    "recency": 0.20,
    "accountability": 0.20,
}

# Her göstergenin toplam 100 puandaki payı
MAX_POINTS = {name: round(weight * 100) for name, weight in WEIGHTS.items()}

# Güncellik bu yıla göre ölçülür. Sabit olduğu için aynı belge her yıl aynı puanı alır.
# Yeni bir analiz yılı için .env dosyasına ANALYSIS_YEAR yazılır.
DEFAULT_ANALYSIS_YEAR = 2026

# Kelime başında aranır; böylece ekler yakalanır ("bütçesi"), kelime içi eşleşme olmaz.
ACCOUNTABILITY_PATTERNS = [
    r"bütçe",
    r"gider(?!ek|il|me)",  # "giderek", "giderilmesi", "gidermek" gider kalemi değildir
    r"gelir",
    r"harcama",
    r"denetim",
    r"faaliyet",
    r"performans",
    r"hedef",
    r"gerçekleşme",
    r"sapma",
    r"tutar(?!l|s[ıi]z)",  # "tutarlı", "tutarsız" tutar bildirmez
]
TARGET_PATTERNS = [r"hedef", r"ama[çc]", r"plan", r"öngörü"]
RESULT_PATTERNS = [r"sonu[çc]", r"gerçekleşme", r"tamamlanma", r"çıktı"]

_LETTER = "a-zçğıöşüâîû"
_CURRENCY = re.compile(rf"(?<![{_LETTER}])tl(?![{_LETTER}])|₺")
_YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d|,\d)")


def tr_lower(text):
    """Türkçe küçük harf: İ -> i, I -> ı (str.lower() bunu yanlış yapar)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def get_analysis_year():
    """Analiz yılı: ANALYSIS_YEAR ortam değişkeni, yoksa sabit varsayılan."""
    value = os.getenv("ANALYSIS_YEAR", "").strip()
    return int(value) if value else DEFAULT_ANALYSIS_YEAR


def _contains(pattern, lowered):
    return re.search(rf"(?<![{_LETTER}]){pattern}", lowered) is not None


def count_accountability_keywords(text):
    """Metinde geçen farklı hesap verebilirlik göstergelerinin sayısı."""
    lowered = tr_lower(text)
    count = sum(_contains(p, lowered) for p in ACCOUNTABILITY_PATTERNS)
    count += _CURRENCY.search(lowered) is not None
    count += "%" in lowered
    return count


def latest_year(text, analysis_year):
    """Metindeki en güncel yıl. Analiz yılından sonraki yıllar (ör. 2053 hedefi) sayılmaz."""
    years = [int(y) for y in _YEAR.findall(text) if int(y) <= analysis_year]
    return max(years) if years else None


def calculate_transparency_score(text, analysis_year=None):
    """(toplam puan, gösterge puanları) döndürür; toplam 0-100 arasıdır."""
    if analysis_year is None:
        analysis_year = get_analysis_year()

    lowered = tr_lower(text)
    levels = {}  # Her gösterge önce 0-100 arası ölçülür, sonra ağırlıkla çarpılır

    # Erişilebilirlik: çok kısa metin OCR hatasına veya boş sayfaya işaret eder
    if len(text) > 500:
        levels["accessibility"] = 100
    elif len(text) > 200:
        levels["accessibility"] = 60
    else:
        levels["accessibility"] = 20

    # Tutarlılık: hedef ve sonuç kavramlarının birlikte geçmesi
    has_target = any(_contains(p, lowered) for p in TARGET_PATTERNS)
    has_result = any(_contains(p, lowered) for p in RESULT_PATTERNS)
    levels["consistency"] = {2: 100, 1: 50, 0: 25}[has_target + has_result]

    # Güncellik: belgedeki en güncel yıl ile analiz yılı arasındaki fark
    year = latest_year(text, analysis_year)
    if year is None:
        levels["recency"] = 0
    elif analysis_year - year <= 1:
        levels["recency"] = 100
    elif analysis_year - year <= 3:
        levels["recency"] = 50
    else:
        levels["recency"] = 25

    # Hesap verebilirlik: sayısal veri yoğunluğu ve denetim terimleri
    numeric_density = len(re.findall(r"\d+", text)) / (len(text.split()) + 1)
    keyword_count = count_accountability_keywords(text)
    if numeric_density > 0.05 and keyword_count > 3:
        levels["accountability"] = 100
    elif numeric_density > 0.02 or keyword_count > 1:
        levels["accountability"] = 60
    else:
        levels["accountability"] = 15

    scores = {name: round(WEIGHTS[name] * levels[name], 2) for name in WEIGHTS}
    return round(sum(scores.values()), 1), scores


def display_page(metadata):
    """PyPDFLoader sayfaları 0'dan sayar; kullanıcıya gösterilecek numara 1'den başlar."""
    page = metadata.get("page")
    return "?" if page is None else int(page) + 1
