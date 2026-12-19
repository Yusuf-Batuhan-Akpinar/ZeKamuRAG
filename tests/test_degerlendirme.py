import pytest
from langchain_core.documents import Document

from degerlendirme import (
    doc_key,
    evaluate,
    exact_match,
    f1_score,
    load_gold,
    normalize_answer,
    parse_pages,
)


def doc(source, page):
    return Document(page_content="x", metadata={"source": source, "page": page})


def test_sayfa_bicimleri():
    assert parse_pages("16") == {16}
    assert parse_pages("16;17, 20-22") == {16, 17, 20, 21, 22}


def test_belge_adi_klasor_ve_uzantidan_bagimsiz():
    assert doc_key(r"data\2025\Rapor.PDF") == doc_key("data/rapor.pdf") == "rapor"


def test_sayi_bicimi_ve_em():
    assert normalize_answer("8.328.412.614,72 TL.") == "8328412614.72 tl"
    assert exact_match("1.234,5 TL", "1234,5 tl") == 1
    assert exact_match("10 TL", "11 TL") == 0


def test_f1():
    assert f1_score("a b c", "a b") == pytest.approx(0.8)
    assert f1_score("a", "b") == 0
    assert f1_score("", "b") == 0


def test_kontrol_kumesi_filtreleri(tmp_path):
    path = tmp_path / "gold.csv"
    path.write_text(
        "question,answer,gold_doc,gold_pages,answerable,verified,split\n"
        "s1,c1,a.pdf,3,1,1,test\n"
        "s2,,,,0,1,test\n"
        "s3,c3,a.pdf,3,1,0,test\n"
        "s4,c4,a.pdf,3,1,1,dev\n",
        encoding="utf-8",
    )
    assert [g["question"] for g in load_gold(path, "test")] == ["s1"]
    assert [g["question"] for g in load_gold(path)] == ["s1", "s4"]


def test_olcutler_bilinen_siralamada():
    gold = [
        {"question": "ilk", "answer": "10 TL", "doc": "a", "pages": {3}},
        {"question": "ikinci", "answer": "x", "doc": "a", "pages": {3}},
        {"question": "yok", "answer": "x", "doc": "a", "pages": {3}},
    ]
    results = {
        "ilk": [doc("data/a.pdf", 2)],  # 0 tabanlı 2 = 3. sayfa
        "ikinci": [doc("data/a.pdf", 3), doc("data/a.pdf", 2)],
        "yok": [doc("data/b.pdf", 2)],
    }
    result = evaluate(gold, results.get, answer=lambda q: "10 TL", ks=(1, 3))
    assert result["recall@1"] == pytest.approx(1 / 3)
    assert result["recall@3"] == pytest.approx(2 / 3)
    assert result["mrr@3"] == pytest.approx(0.5)
    assert result["em"] == result["f1"] == pytest.approx(1 / 3)


def test_bos_kontrol_kumesi_hata_verir():
    with pytest.raises(ValueError):
        evaluate([], lambda q: [])
