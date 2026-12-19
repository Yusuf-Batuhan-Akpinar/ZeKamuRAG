"""
RAG değerlendirmesi: Recall@k, MRR, Exact Match ve F1 (başvuru formu, bölüm 2.5).

Kontrol kümesi CSV sütunları:
    question, answer, gold_doc, gold_pages (1 tabanlı; "16", "16;17" veya "16-18")
    isteğe bağlı: answerable (0/1), verified (0/1), split (dev/test)

Örnek:
    python degerlendirme.py --gold goldset.csv --split test
    python degerlendirme.py --gold goldset.csv --yanit      # EM/F1 için LLM'i de çağırır

Önce uygulamada "Sistemi Başlat" ile vectorstore/ oluşturulmalıdır.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import PureWindowsPath

from seffaflik import display_page, tr_lower


def doc_key(name):
    """Belge adını klasör, .pdf uzantısı ve harf farkından arındırır."""
    base = PureWindowsPath(str(name).strip()).name  # hem / hem \ ayırıcısını tanır
    return re.sub(r"\.pdf$", "", tr_lower(base))


def parse_pages(value):
    """"16", "16;17" ve "16-18" biçimlerini sayfa kümesine çevirir."""
    pages = set()
    for part in re.split(r"[;,\s]+", str(value).strip()):
        if not part:
            continue
        start, _, end = part.partition("-")
        pages.update(range(int(start), int(end or start) + 1))
    return pages


def load_gold(path, split=None):
    """Cevaplanabilir ve (sütun varsa) doğrulanmış soruları okur."""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("answerable") or "1").strip() == "0":
                continue
            if (row.get("verified") or "1").strip() != "1":
                continue
            if split and (row.get("split") or "").strip() != split:
                continue
            rows.append({
                "question": row["question"],
                "answer": row["answer"],
                "doc": doc_key(row["gold_doc"]),
                "pages": parse_pages(row["gold_pages"]),
            })
    return rows


def first_hit_rank(retrieved, gold):
    """Doğru belge ve sayfadan gelen ilk parçanın sırası (1 tabanlı), yoksa None."""
    for rank, doc in enumerate(retrieved, 1):
        if doc_key(doc.metadata.get("source", "")) == gold["doc"] and display_page(doc.metadata) in gold["pages"]:
            return rank
    return None


def recall_at_k(ranks, k):
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks):
    return sum(1 / r for r in ranks if r) / len(ranks)


def normalize_answer(text):
    """Küçük harf, noktalama temizliği ve Türkçe sayı biçimi (1.234,5 -> 1234.5)."""
    text = tr_lower(text)
    text = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"[^\w.\s]", " ", text)
    return " ".join(text.split())


def exact_match(prediction, gold):
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction, gold):
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def evaluate(gold, retrieve, answer=None, ks=(1, 3, 5, 10)):
    """retrieve(soru) -> belge listesi; answer(soru) -> metin (verilmezse EM/F1 hesaplanmaz)."""
    if not gold:
        raise ValueError("Kontrol kümesinde uygun soru yok")
    ranks = [first_hit_rank(retrieve(g["question"])[:max(ks)], g) for g in gold]
    result = {"soru_sayisi": len(gold)}
    result.update({f"recall@{k}": recall_at_k(ranks, k) for k in ks})
    result[f"mrr@{max(ks)}"] = mean_reciprocal_rank(ranks)
    if answer:
        answers = [answer(g["question"]) for g in gold]
        result["em"] = sum(exact_match(a, g["answer"]) for a, g in zip(answers, gold)) / len(gold)
        result["f1"] = sum(f1_score(a, g["answer"]) for a, g in zip(answers, gold)) / len(gold)
    return result


def main():
    parser = argparse.ArgumentParser(description="ZeKamu RAG değerlendirmesi")
    parser.add_argument("--gold", required=True, help="kontrol kümesi CSV dosyası")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--yanit", action="store_true", help="EM/F1 için LLM yanıtı da üret (API kotası harcar)")
    args = parser.parse_args()

    gold = load_gold(args.gold, args.split)
    if not gold:
        raise SystemExit("HATA: kontrol kümesinde uygun soru yok")

    from app import RAGSystem  # ağır bağımlılıklar yalnızca gerçek koşuda yüklenir

    rag = RAGSystem()
    if not rag.load_vectorstore():
        raise SystemExit("HATA: vectorstore/ yok. Önce uygulamada sistemi başlatın.")
    rag.create_qa_chain()

    indexed = {doc_key(d.metadata.get("source", "")) for d in rag.vectorstore.docstore._dict.values()}
    missing = {g["doc"] for g in gold} - indexed
    if missing:
        print(f"UYARI: kontrol kümesindeki {len(missing)} belge indekste yok; bu sorular ıskalanmış sayılır.")

    result = evaluate(
        gold,
        retrieve=lambda q: rag.vectorstore.similarity_search(q, k=10),
        answer=rag.rag_chain.invoke if args.yanit else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
