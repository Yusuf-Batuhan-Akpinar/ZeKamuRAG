import pytest
from langchain_core.documents import Document

from degerlendirme import evaluate
from istem import NOT_FOUND, PROMPT, format_context, show_sources, split_answer

DOCS = [
    Document(page_content="metin bir", metadata={"source": r"data\a.pdf", "page": 0}),
    Document(page_content="metin iki", metadata={"source": r"data\b.pdf", "page": 15}),
]


def test_parcalar_numara_belge_ve_sayfayla_sunulur():
    assert format_context(DOCS) == "[1] a.pdf, s. 1\nmetin bir\n\n[2] b.pdf, s. 16\nmetin iki"
    assert "{context}" in PROMPT and "{question}" in PROMPT and NOT_FOUND in PROMPT


@pytest.mark.parametrize("text, expected", [
    ("5 TL\nKaynak: [2]", ("5 TL", [2])),
    ("5 TL\n\n**Kaynak:** [1], [2]", ("5 TL", [1, 2])),
    ("5 TL Kaynaklar: 1 ve 2.", ("5 TL", [1, 2])),
    ("Belgelerde bu bilgi yok.", ("Belgelerde bu bilgi yok.", [])),
    ("Belgelerde bu bilgi yok.\nKaynak: [3]", ("Belgelerde bu bilgi yok.", [])),
    ("Kaynak: bütçe gelirleri", ("Kaynak: bütçe gelirleri", [])),
])
def test_kaynak_satiri(text, expected):
    assert split_answer(text) == expected


def test_kullaniciya_belge_ve_sayfa_gosterilir():
    assert show_sources("5 TL\nKaynak: [2]", DOCS) == "5 TL\n\nKaynak: b.pdf, s. 16"
    assert show_sources("5 TL\nKaynak: [9]", DOCS) == "5 TL"


def test_atif_dogrulugu_ve_kaynak_satiri_em_disinda():
    gold = [{"question": q, "answer": "5 TL", "doc": "b", "pages": {16}} for q in ("doğru", "yanlış", "yok")]
    answers = {"doğru": "5 TL\nKaynak: [2]", "yanlış": "5 TL\nKaynak: [1]", "yok": "5 TL"}
    result = evaluate(gold, lambda q: DOCS, answer=answers.get)
    assert result["em"] == 1
    assert result["atif_dogrulugu"] == pytest.approx(1 / 3)
