"""
Sayıştay kamu idareleri denetim raporlarını data/ klasörüne indirir.

    python rapor_indir.py --liste                   # yalnız örneklemi seç, PDF indirme
    python rapor_indir.py                           # örneklemi seç ve indir (~90 rapor)
    python rapor_indir.py --gold goldset.csv        # ayrıca soru setindeki raporları indir
    python rapor_indir.py --gold goldset.csv --yalniz-gold

Örneklem: her kategorinin 2023-2025 raporlarından sabit kota kadar, sabit tohumla (42) rastgele seçilir.
Seçim data/orneklem.csv dosyasına yazılır ve sonraki çalıştırmalarda aynen kullanılır; böylece sitedeki
liste değişse de örneklem değişmez. Baştan seçmek için --yeniden-sec verilir.

İnmiş dosyalar atlanır, başarısız olanlar yeniden denenir. Ayrıntılar data/indirme.log dosyasındadır.
"""

import argparse
import csv
import logging
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

BASE = "https://sayistay.gov.tr"
USER_AGENT = "Mozilla/5.0 (compatible; akademik-arastirma)"
FIELDS = ["category", "id", "slug", "year", "file", "status"]

# Kategori: seçilecek rapor sayısı (toplam 90)
CATEGORIES = {
    "6-genel-butce-kapsamindaki-kamu-idareleri": 15,
    "7-ozel-butceli-idareler---a": 20,
    "27-ozel-butceli-idareler---b": 5,
    "28-duzenleyici-ve-denetleyici-kurumlar": 5,
    "29-sosyal-guvenlik-kurumlari": 4,
    "30-ozel-idareler": 12,
    "31-belediyeler---bagli-idareler": 25,
    "33-kalkinma-ajanslari": 4,
}

LINK = re.compile(r'href="(?:https?://[^/"]+)?/reports/(?!category|download)([A-Za-z0-9]{10})-([^"?#/]+)"', re.I)
YEAR = re.compile(r"\b20[12]\d\b")
GOLD_FILE = re.compile(r"([A-Za-z0-9]{10})-([\w-]+)\.pdf")

log = logging.getLogger("rapor_indir")


class DownloadError(Exception):
    pass


def fetch(session, url, delay, retries=4):
    """Geçici hatalarda artan beklemeyle yeniden dener; 404 gibi kalıcı hatalarda hemen vazgeçer."""
    error = ""
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=60)
            if response.status_code == 200:
                return response
            error = f"HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        except requests.RequestException as e:
            error = f"{type(e).__name__}: {e}"
        log.debug("deneme %d/%d başarısız: %s (%s)", attempt, retries, url, error)
        if attempt < retries:
            time.sleep(2 * delay * attempt)
    raise DownloadError(f"{url} alınamadı ({error})")


def parse_listing(html):
    """Liste sayfasındaki raporlar. Yıl, bağlantıdan sonraki metinden okunur."""
    items = {}
    links = list(LINK.finditer(html))
    for i, link in enumerate(links):
        end = links[i + 1].start() if i + 1 < len(links) else link.end() + 1500
        year = YEAR.search(html[link.end():end])
        report_id, slug = link.groups()
        if report_id not in items:
            items[report_id] = {"id": report_id, "slug": slug, "year": int(year.group()) if year else None}
    return list(items.values())


def crawl_category(session, category, years, delay, max_pages=150):
    found, pages_without_match = {}, 0
    for page in range(1, max_pages + 1):
        url = f"{BASE}/reports/category/{category}" + (f"?page={page}" if page > 1 else "")
        items = parse_listing(fetch(session, url, delay).text)
        time.sleep(delay)
        if not items:
            if page == 1:
                raise DownloadError(f"{url} sayfasında rapor bulunamadı; site yapısı değişmiş olabilir")
            break
        unknown = sum(item["year"] is None for item in items)
        if unknown:
            log.warning("%s, sayfa %d: %d raporun yılı okunamadı", category, page, unknown)
        matches = [item for item in items if item["year"] in years]
        for item in matches:
            found.setdefault(item["id"], {**item, "category": category})
        # Liste yeniden eskiye sıralı: hedef yıllar geride kaldıysa dur
        pages_without_match = 0 if matches or unknown else pages_without_match + 1
        if pages_without_match == 3:
            break
    else:
        log.warning("%s: %d sayfa sınırına ulaşıldı, liste eksik olabilir", category, max_pages)
    return list(found.values())


def select_sample(session, years, seed, delay):
    """Bir kategori bile okunamazsa hata verir; eksik listeden seçim örneklemi sessizce bozardı."""
    rng = random.Random(seed)
    sample = []
    for category, quota in CATEGORIES.items():
        items = crawl_category(session, category, years, delay)
        chosen = rng.sample(items, min(quota, len(items)))
        by_year = dict(sorted(Counter(item["year"] for item in items).items()))
        log.info("%s: %d rapor bulundu %s, %d seçildi", category, len(items), by_year, len(chosen))
        sample += chosen
    return [{**item, "file": f"{item['id']}-{item['slug']}.pdf", "status": "bekliyor"} for item in sample]


def read_gold(path):
    """Soru setindeki rapor dosyaları; kimlik dosya adında olduğu için listeyi taramak gerekmez."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        names = {(row.get("gold_doc") or "").strip() for row in csv.DictReader(f)} - {""}
    rows = []
    for name in sorted(names):
        match = GOLD_FILE.fullmatch(name)
        if not match:
            log.warning("Soru setindeki dosya adından rapor kimliği çıkarılamadı: %s", name)
            continue
        rows.append({"category": "soru-seti", "id": match[1], "slug": match[2], "year": "",
                     "file": name, "status": "bekliyor"})
    return rows


def read_manifest(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def is_pdf(path):
    if not path.exists():
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"%PDF"


def download(session, row, out, delay):
    """'var', 'indirildi' veya 'hata: ...' döndürür."""
    target = out / row["file"]
    if is_pdf(target):
        return "var"
    try:
        content = fetch(session, f"{BASE}/reports/download/{row['id']}-{row['slug']}", delay).content
        if not content.startswith(b"%PDF"):
            return "hata: gelen dosya PDF değil"
        partial = target.with_suffix(".part")  # yarım kalan dosya inmiş sayılmasın
        partial.write_bytes(content)
        partial.replace(target)
        return "indirildi"
    except (DownloadError, OSError) as e:
        return f"hata: {e}"
    finally:
        time.sleep(delay)


def setup_logging(out):
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    file = logging.FileHandler(out / "indirme.log", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(console)
    log.addHandler(file)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sayıştay denetim raporlarını indirir")
    parser.add_argument("--klasor", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--yillar", type=int, nargs="+", default=[2023, 2024, 2025])
    parser.add_argument("--tohum", type=int, default=42)
    parser.add_argument("--bekleme", type=float, default=1.5, help="istekler arası saniye")
    parser.add_argument("--gold", type=Path, help="soru seti CSV; içindeki raporlar da indirilir")
    parser.add_argument("--yalniz-gold", action="store_true", help="örneklem seçme, yalnız soru setini indir")
    parser.add_argument("--liste", action="store_true", help="yalnız listeyi yaz, PDF indirme")
    parser.add_argument("--yeniden-sec", action="store_true", help="kayıtlı örneklemi yok say")
    args = parser.parse_args(argv)
    if args.yalniz_gold and not args.gold:
        parser.error("--yalniz-gold için --gold gerekir")

    args.klasor.mkdir(parents=True, exist_ok=True)
    setup_logging(args.klasor)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    manifest = args.klasor / "orneklem.csv"
    saved = read_manifest(manifest)
    sample = [row for row in saved if row["category"] != "soru-seti"]
    gold = [row for row in saved if row["category"] == "soru-seti"]
    try:
        if args.yalniz_gold:
            pass
        elif sample and not args.yeniden_sec:
            log.info("Kayıtlı örneklem kullanılıyor: %d rapor", len(sample))
        else:
            sample = select_sample(session, set(args.yillar), args.tohum, args.bekleme)
    except DownloadError as e:
        log.error("HATA: örneklem seçilemedi. %s", e)
        return 1

    if args.gold:
        gold = read_gold(args.gold)
    in_sample = {row["id"] for row in sample}
    rows = sample + [row for row in gold if row["id"] not in in_sample]
    write_manifest(manifest, rows)
    if args.liste:
        log.info("%d rapor listelendi: %s", len(rows), manifest)
        return 0

    gold_ids = {row["id"] for row in gold}
    todo = [row for row in rows if not args.yalniz_gold or row["id"] in gold_ids]
    for i, row in enumerate(todo, 1):
        row["status"] = download(session, row, args.klasor, args.bekleme)
        log.info("[%d/%d] %s: %s", i, len(todo), row["file"], row["status"])
        write_manifest(manifest, rows)  # yarıda kesilirse durum kaybolmasın

    failed = [row for row in todo if row["status"].startswith("hata")]
    counts = Counter(row["status"] for row in todo)
    log.info("\nÖzet: %d rapor, %d yeni indi, %d zaten vardı, %d başarısız",
             len(todo), counts["indirildi"], counts["var"], len(failed))
    for row in failed:
        log.info("  %s -> %s", row["file"], row["status"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
