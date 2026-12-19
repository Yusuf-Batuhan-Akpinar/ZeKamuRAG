"""
İndeksteki her raporun şeffaflık puanını hesaplar: parçalarının puan ortalaması.

    python seffaflik_raporu.py        # sonuclar/seffaflik_puanlari.csv dosyasını yazar

Önce uygulamada "Sistemi Başlat" ile vectorstore/ oluşturulmalıdır.
"""

import csv
import pickle
from collections import defaultdict
from pathlib import PureWindowsPath
from statistics import mean, median, pstdev

from seffaflik import WEIGHTS, calculate_transparency_score, get_analysis_year

INDEX = "vectorstore/index.pkl"
OUTPUT = "sonuclar/seffaflik_puanlari.csv"


def score_reports(documents, analysis_year):
    """Rapor adı -> ortalama toplam puan ve gösterge puanları."""
    scores = defaultdict(list)
    for doc in documents:
        total, details = calculate_transparency_score(doc.page_content, analysis_year)
        scores[PureWindowsPath(doc.metadata["source"]).name].append({"total": total, **details})
    return [
        {"report": name, "chunks": len(rows),
         **{key: round(mean(row[key] for row in rows), 2) for key in ("total", *WEIGHTS)}}
        for name, rows in sorted(scores.items())
    ]


def main():
    with open(INDEX, "rb") as f:  # uygulamanın kendi oluşturduğu dosya
        docstore, _ = pickle.load(f)
    year = get_analysis_year()
    reports = score_reports(docstore._dict.values(), year)
    with open(OUTPUT, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    print(f"{len(reports)} rapor, analiz yılı {year} -> {OUTPUT}")
    for key in ("total", *WEIGHTS):
        values = [r[key] for r in reports]
        print(f"{key:15s} ortalama {mean(values):5.1f}  medyan {median(values):5.1f}  "
              f"std {pstdev(values):4.1f}  aralık {min(values):.1f}-{max(values):.1f}")


if __name__ == "__main__":
    main()
