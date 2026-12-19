import pytest
from langchain_core.documents import Document

from seffaflik_raporu import score_reports
from degerlendirme import (
    cached_answers,
    contains_match,
    doc_key,
    evaluate,
    exact_match,
    f1_score,
    groundedness,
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


def test_belge_dogru_sayfa_yanlis():
    gold = [{"question": "s", "answer": "x", "doc": "a", "pages": {3}}]
    result = evaluate(gold, lambda q: [doc("data/a.pdf", 9)], ks=(1,))
    assert result["recall@1"] == 0
    assert result["belge_recall@1"] == 1


def fake_embed(texts):
    return [[1.0, 0.0] if "bütçe" in t else [0.0, 1.0] for t in texts]


def test_groundedness():
    assert groundedness("bütçe arttı.", ["kurum. bütçe 5 TL."], fake_embed) == 1
    assert groundedness("bütçe arttı. hava güzel.", ["bütçe 5 TL."], fake_embed) == 0.5
    assert groundedness("", ["bütçe"], fake_embed) == 0


def test_yanitlar_saklanir_ve_kota_hatasinda_yeniden_denenir(tmp_path):
    calls = []

    def answer(question):
        calls.append(question)
        if len(calls) == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return "yanıt"

    path = tmp_path / "yanitlar.jsonl"
    assert cached_answers(answer, path, "m1", wait=0)("soru") == "yanıt"
    assert cached_answers(answer, path, "m1", wait=0)("soru") == "yanıt"
    assert len(calls) == 2
    cached_answers(answer, path, "m2", wait=0)("soru")  # başka modelin yanıtı kullanılmaz
    assert len(calls) == 3


def test_rapor_puani_parcalarin_ortalamasi():
    docs = [Document(page_content=t, metadata={"source": r"data\a.pdf"}) for t in ("", "hedef ve sonuç")]
    (report,) = score_reports(docs, 2026)
    assert (report["report"], report["chunks"]) == ("a.pdf", 2)
    assert report["consistency"] == pytest.approx((8.75 + 35) / 2, abs=0.01)


def test_kalici_hata_yeniden_denenmez_ve_kalan_istekler_gonderilmez(tmp_path):
    calls = []

    def answer(question):
        calls.append(question)
        raise RuntimeError("API key not valid")

    gold = [{"question": f"s{i}", "answer": "x", "doc": "a", "pages": {1}} for i in range(20)]
    with pytest.raises(RuntimeError):
        evaluate(gold, lambda q: [], answer=cached_answers(answer, tmp_path / "y.jsonl", "m", wait=0))
    assert len(calls) < 20


def test_paralel_yanitlar_soru_sirasini_korur(tmp_path):
    gold = [{"question": f"s{i}", "answer": f"s{i}", "doc": "a", "pages": {1}} for i in range(20)]
    ask = cached_answers(lambda q: q, tmp_path / "y.jsonl", "m")
    assert evaluate(gold, lambda q: [], answer=ask, workers=4)["em"] == 1
    assert len((tmp_path / "y.jsonl").read_text(encoding="utf-8").splitlines()) == 20


def test_gunluk_kota_dolunca_beklenmez(tmp_path):
    calls = []

    def answer(question):
        calls.append(question)
        raise RuntimeError("429 RESOURCE_EXHAUSTED requests per day limit exceeded")

    with pytest.raises(RuntimeError):
        cached_answers(answer, tmp_path / "y.jsonl", "m", wait=0)("soru")
    assert len(calls) == 1


def test_icerir():
    assert contains_match("Toplam ödenek **8.328.412.614,72 TL**'ye ulaştı.", "8.328.412.614,72 TL") == 1
    assert contains_match("Toplam 18 TL", "8 TL") == 0
