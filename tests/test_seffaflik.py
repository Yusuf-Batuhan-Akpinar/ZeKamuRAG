import pytest

from seffaflik import (
    MAX_POINTS,
    WEIGHTS,
    calculate_transparency_score,
    count_accountability_keywords,
    display_page,
    latest_year,
    tr_lower,
)

FULL_TEXT = (
    "2025 yılı bütçe hedefi 100 TL, gider tutarı 90 TL, gerçekleşme oranı %90. "
    "Denetim sonucu olumludur. " * 10
)


def test_agirliklar_basvuru_formuyla_ayni():
    assert WEIGHTS == {
        "accessibility": 0.25,
        "consistency": 0.35,
        "recency": 0.20,
        "accountability": 0.20,
    }
    assert sum(MAX_POINTS.values()) == 100


def test_tam_puan_100():
    total, scores = calculate_transparency_score(FULL_TEXT, analysis_year=2026)
    assert total == 100
    assert scores == MAX_POINTS


def test_bos_metin():
    total, scores = calculate_transparency_score("", analysis_year=2026)
    assert scores == {"accessibility": 5, "consistency": 8.75, "recency": 0, "accountability": 3}
    assert total == pytest.approx(16.8, abs=0.06)


@pytest.mark.parametrize("text", ["atlas", "Atletizm kulübü", "kartlar", "mutlak"])
def test_tl_kelime_icinde_sayilmaz(text):
    assert count_accountability_keywords(text) == 0


@pytest.mark.parametrize("text", ["500 TL", "500TL", "TL'dir", "(tl)", "500 ₺"])
def test_tl_para_birimi_sayilir(text):
    assert count_accountability_keywords(text) == 1


@pytest.mark.parametrize("text", ["eksikliğin giderilmesi", "giderek", "tutarlı", "tutarsız"])
def test_benzer_yazilan_kelimeler_sayilmaz(text):
    assert count_accountability_keywords(text) == 0


def test_buyuk_harf_ve_ekli_kelimeler_sayilir():
    assert tr_lower("DENETİM IŞIK") == "denetim ışık"
    assert count_accountability_keywords("BÜTÇE GİDERLERİ VE DENETİMİ") == 3


def test_guncellik_verilen_analiz_yilina_gore():
    text = "2024 yılı raporu"
    recency = [calculate_transparency_score(text, y)[1]["recency"] for y in (2025, 2027, 2030)]
    assert recency == [20, 10, 5]


def test_guncellik_bugunun_tarihine_bagli_degil(monkeypatch):
    monkeypatch.delenv("ANALYSIS_YEAR", raising=False)
    assert calculate_transparency_score(FULL_TEXT) == calculate_transparency_score(FULL_TEXT, 2026)
    monkeypatch.setenv("ANALYSIS_YEAR", "2030")
    assert calculate_transparency_score(FULL_TEXT)[1]["recency"] == 5


@pytest.mark.parametrize("text, expected", [
    ("31.12.2025 tarihinde", 2025),
    ("2053 vizyonu, 2024 raporu", 2024),
    ("120250 adet", None),
    ("2025,50 TL", None),
    ("tarih yok", None),
])
def test_yil_bulma(text, expected):
    assert latest_year(text, 2026) == expected


@pytest.mark.parametrize("text, expected", [
    ("Hedefin sonucu", 35),
    ("AMACI ve SONUÇLARI", 35),
    ("yalnız hedef", 17.5),
    ("kaplan", 8.75),
])
def test_tutarlilik(text, expected):
    assert calculate_transparency_score(text, 2026)[1]["consistency"] == expected


def test_sayfa_numarasi_1_tabanli():
    assert display_page({"page": 0}) == 1
    assert display_page({}) == "?"
