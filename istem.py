"""Yanıt istemi, belge parçalarının modele sunuluşu ve modelin kaynak satırının okunması."""

import hashlib
import re
from pathlib import PureWindowsPath

from seffaflik import display_page

NOT_FOUND = "Belgelerde bu bilgi yok."

PROMPT = """Sen Türkiye'deki kamu mali yönetimi ve denetim konularında uzman bir asistansın.
Soruyu yalnızca aşağıdaki numaralı belge parçalarına dayanarak yanıtla.

Kurallar:
- Yalnızca sorulan bilgiyi ver. Giriş cümlesi yazma, soruyu tekrarlama, açıklama veya yorum ekleme.
- Bilgiyi belgede geçtiği ifadeyle, sözcükleri ve sayıları değiştirmeden aktar.
- Tutar, tarih, ad veya başlık soruluyorsa yalnızca onu yaz: cümle kurma, ek getirme, "BULGU 1:" gibi etiketleri alma.
- Görüş veya değerlendirme soruluyorsa kurumu, yılı ve raporu yeniden anmadan yalnızca varılan sonucu yaz.
- Parçanın, soruda adı geçen kuruma ve yıla ait olduğundan emin ol.
- Parçalarda olmayan hiçbir bilgiyi ekleme. Cevap parçalarda yoksa yalnızca "Belgelerde bu bilgi yok." yaz.
- Cevabı verdiysen son satıra dayandığın parçanın numarasını yaz. Örnek: Kaynak: [2]

Belge Parçaları:
{context}

Soru: {question}

Yanıt:"""

# İstem değişince saklanan eski yanıtların yeniden kullanılmaması için
PROMPT_VERSION = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:8]

_SOURCE_LINE = re.compile(r"\s*\**Kaynak(?:lar)?\**\s*:\**\s*((?:\[?\d+\]?[\s,;ve]*)+)\.?\s*$", re.IGNORECASE)


def describe(metadata):
    """Örnek: rapor.pdf, s. 16"""
    name = PureWindowsPath(metadata.get("source", "Bilinmeyen Belge")).name
    return f"{name}, s. {display_page(metadata)}"


def format_context(docs):
    return "\n\n".join(f"[{i}] {describe(doc.metadata)}\n{doc.page_content}" for i, doc in enumerate(docs, 1))


def split_answer(text):
    """(yanıt metni, kaynak gösterilen parça numaraları)"""
    match = _SOURCE_LINE.search(text)
    if not match:
        return text.strip(), []
    body = text[:match.start()].strip()
    if body.startswith(NOT_FOUND.rstrip(".")):
        return body, []  # cevap bulunamadıysa kaynak da yoktur
    return body, [int(n) for n in re.findall(r"\d+", match[1])]


def cited_docs(numbers, docs):
    return [docs[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(docs)]


def show_sources(text, docs):
    """Modelin "[2]" biçimindeki kaynağını belge adı ve sayfa numarasına çevirir."""
    body, numbers = split_answer(text)
    cited = cited_docs(numbers, docs)
    if not cited:
        return body
    return f"{body}\n\nKaynak: " + "; ".join(describe(doc.metadata) for doc in cited)
