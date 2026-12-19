"""İndirme testleri. Gerçek siteye bağlanmaz; yerel bir sahte sunucu kullanır."""

import csv
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import rapor_indir


def report_id(category, n):
    return f"{category.split('-')[0].zfill(3)}x{n:06d}"


@pytest.fixture
def site(monkeypatch):
    """Her kategoride iki sayfada 40 rapor: 30'u 2023-2025, 10'u 2020."""
    state = SimpleNamespace(requests=[], responses={})

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests.append(self.path)
            status, body = state.responses.get(self.path, (200, None))
            if body is None:
                body = self.page() if "/category/" in self.path else b"%PDF-1.4 " + self.path.encode()
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def page(self):
            category, _, page = self.path.split("/category/")[1].partition("?page=")
            start = {"": 0, "2": 20}.get(page)
            if start is None:
                return b"<html></html>"
            return "".join(
                f'<a href="/reports/{report_id(category, n)}-kurum-{n}">Kurum</a><td>{2025 - n % 3 if n < 30 else 2020}</td>'
                for n in range(start, start + 20)
            ).encode()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(rapor_indir, "BASE", f"http://127.0.0.1:{server.server_port}")
    yield state
    server.shutdown()
    server.server_close()


def run(folder, *args):
    return rapor_indir.main(["--klasor", str(folder), "--bekleme", "0", *map(str, args)])


def manifest(folder):
    return rapor_indir.read_manifest(folder / "orneklem.csv")


def write_gold(path, *names):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "gold_doc"])
        writer.writerows(["soru", name] for name in names)


def test_kotalar_yillar_ve_indirme(site, tmp_path):
    assert run(tmp_path) == 0
    rows = manifest(tmp_path)
    assert len(rows) == sum(rapor_indir.CATEGORIES.values()) == 90
    for category, quota in rapor_indir.CATEGORIES.items():
        assert sum(row["category"] == category for row in rows) == quota
    assert {row["year"] for row in rows} == {"2023", "2024", "2025"}
    assert {row["status"] for row in rows} == {"indirildi"}
    assert len(list(tmp_path.glob("*.pdf"))) == 90


def test_ayni_tohum_ayni_orneklem(site, tmp_path):
    for name, seed in [("a", 42), ("b", 42), ("c", 7)]:
        assert run(tmp_path / name, "--liste", "--tohum", seed) == 0
    a, b, c = ([row["id"] for row in manifest(tmp_path / n)] for n in "abc")
    assert a == b != c
    assert not any("/download/" in path for path in site.requests)


def test_yeniden_calistirma_inenleri_atlar(site, tmp_path):
    run(tmp_path)
    site.requests.clear()
    assert run(tmp_path) == 0
    assert site.requests == []
    assert {row["status"] for row in manifest(tmp_path)} == {"var"}


def test_hatalar_kaydedilir_ve_sonra_yeniden_denenir(site, tmp_path, capsys):
    run(tmp_path, "--liste")
    missing, not_pdf = manifest(tmp_path)[:2]
    for row, response in [(missing, (404, b"yok")), (not_pdf, (200, b"<html>"))]:
        site.responses[f"/reports/download/{row['id']}-{row['slug']}"] = response
    site.requests.clear()

    assert run(tmp_path) == 1
    assert "90 rapor, 88 yeni indi, 0 zaten vardı, 2 başarısız" in capsys.readouterr().out
    assert "404" in manifest(tmp_path)[0]["status"]
    assert sum(missing["id"] in path for path in site.requests) == 1  # 404 tekrar denenmez
    assert "404" in (tmp_path / "indirme.log").read_text(encoding="utf-8")

    site.responses.clear()
    assert run(tmp_path) == 0
    assert "90 rapor, 2 yeni indi, 88 zaten vardı" in capsys.readouterr().out


def test_kategori_okunamazsa_orneklem_yazilmaz(site, tmp_path):
    site.responses["/reports/category/33-kalkinma-ajanslari"] = (503, b"")
    assert run(tmp_path) == 1
    assert manifest(tmp_path) == []
    assert sum("33-" in path for path in site.requests) == 4


def test_yalniz_soru_seti(site, tmp_path):
    gold = tmp_path / "gold.csv"
    write_gold(gold, "qZoxn7KQ5P-ondokuz-mayis-universitesi.pdf", "", "../kotu.pdf")
    assert run(tmp_path / "data", "--gold", gold, "--yalniz-gold") == 0
    assert site.requests == ["/reports/download/qZoxn7KQ5P-ondokuz-mayis-universitesi"]
    assert (tmp_path / "data/qZoxn7KQ5P-ondokuz-mayis-universitesi.pdf").exists()


def test_soru_seti_orneklemle_cakisirsa_iki_kez_yazilmaz(site, tmp_path):
    run(tmp_path, "--liste")
    common = manifest(tmp_path)[0]["file"]
    gold = tmp_path / "gold.csv"
    write_gold(gold, common, "qZoxn7KQ5P-yeni.pdf")
    run(tmp_path, "--liste", "--gold", gold)
    assert [row["file"] for row in manifest(tmp_path)].count(common) == 1
    assert len(manifest(tmp_path)) == 91
