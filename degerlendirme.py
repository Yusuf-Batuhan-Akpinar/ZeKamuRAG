"""
RAG değerlendirmesi: Recall@k, MRR, Exact Match, F1, "içerir" ve Groundedness (başvuru formu, bölüm 2.5).

Kontrol kümesi CSV sütunları:
    question, answer, gold_doc, gold_pages (1 tabanlı; "16", "16;17" veya "16-18")
    isteğe bağlı: answerable (0/1), verified (0/1), split (dev/test)

Örnek:
    python degerlendirme.py --gold goldset.csv --split test
    python degerlendirme.py --gold goldset.csv --split test --yanit   # LLM ölçütleri de

Üretilen yanıtlar yanitlar.jsonl dosyasında saklanır: API kotası dolarsa aynı komut kaldığı yerden
devam eder. Her yanıt, üretildiği model, indeks ve istemle kaydedilir; başka ayarların yanıtı kullanılmaz.
Belgeler değişirse bu dosya silinmelidir.

Önce uygulamada "Sistemi Başlat" ile vectorstore/ oluşturulmalıdır.
"""

import argparse
import csv
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path, PureWindowsPath

import numpy as np
from langchain_core.embeddings import Embeddings

from istem import PROMPT_VERSION, cited_docs, split_answer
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


def first_hit_rank(retrieved, gold, match_page=True):
    """Doğru belgeden (ve sayfadan) gelen ilk parçanın sırası (1 tabanlı), yoksa None."""
    for rank, doc in enumerate(retrieved, 1):
        if doc_key(doc.metadata.get("source", "")) != gold["doc"]:
            continue
        if not match_page or display_page(doc.metadata) in gold["pages"]:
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


def contains_match(prediction, gold):
    """Doğru cevap yanıtın içinde geçiyor mu? Tam cümleyle verilen doğru yanıtları EM saymaz, bu sayar."""
    return float(f" {normalize_answer(gold)} " in f" {normalize_answer(prediction)} ")


def f1_score(prediction, gold):
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?:;])\s+|\n+", text) if len(s.strip()) > 2]


def groundedness(answer, contexts, embed):
    """Yanıttaki her cümlenin, kaynaklardaki en yakın cümleye kosinüs benzerliğinin ortalaması.

    Anlamca yakınlığı ölçer, doğruluğu kanıtlamaz: yanlış bir sayı içeren cümle de yüksek puan alabilir.
    embed(metinler) birim uzunlukta vektörler döndürmelidir.
    """
    sentences = split_sentences(answer)
    sources = [s for context in contexts for s in split_sentences(context)]
    if not sentences or not sources:
        return 0.0
    vectors = np.asarray(embed(sentences + sources))
    similarity = vectors[:len(sentences)] @ vectors[len(sentences):].T
    return float(similarity.max(axis=1).mean())


class LockedEmbeddings(Embeddings):
    """Gömme modeli aynı anda birden çok iş parçacığından çağrılamaz; çağrıları sıraya koyar."""

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.lock = threading.Lock()

    def embed_documents(self, texts):
        with self.lock:
            return self.embeddings.embed_documents(texts)

    def embed_query(self, text):
        with self.lock:
            return self.embeddings.embed_query(text)


def is_temporary(error):
    """Kota, yoğunluk ve zaman aşımı hataları: bekleyip yeniden denemek anlamlıdır."""
    text = f"{type(error).__name__} {error}".lower()
    return any(x in text for x in ("429", "503", "504", "timeout", "timed out"))


def cached_answers(answer, path, model, wait=60, attempts=6):
    """Yanıtları dosyada saklar; geçici hatalarda bekleyip yeniden dener."""
    path = Path(path)
    lock = threading.Lock()
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["model"] == model:
                cache[row["soru"]] = row["yanit"]

    def ask(question):
        if question in cache:
            return cache[question]
        for attempt in range(1, attempts + 1):
            try:
                cache[question] = answer(question)
                break
            except Exception as e:
                if not is_temporary(e) or "per day" in str(e) or attempt == attempts:  # günlük kota beklemekle açılmaz
                    raise
                time.sleep(wait)
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "soru": question, "yanit": cache[question]}, ensure_ascii=False) + "\n")
        return cache[question]

    return ask


def map_parallel(function, items, workers):
    pool = ThreadPoolExecutor(workers)
    try:
        return list(pool.map(function, items))
    finally:
        pool.shutdown(cancel_futures=True)  # hata olursa kalan istekler gönderilmez


def evaluate(gold, retrieve, answer=None, embed=None, workers=1, ks=(1, 3, 5, 10), context_size=5):
    """retrieve(soru) -> belge listesi; answer(soru) -> metin (verilmezse yalnız erişim ölçülür)."""
    if not gold:
        raise ValueError("Kontrol kümesinde uygun soru yok")
    retrieved = [retrieve(g["question"])[:max(ks)] for g in gold]
    ranks = [first_hit_rank(docs, g) for docs, g in zip(retrieved, gold)]
    document_ranks = [first_hit_rank(docs, g, match_page=False) for docs, g in zip(retrieved, gold)]
    result = {"soru_sayisi": len(gold)}
    result.update({f"recall@{k}": recall_at_k(ranks, k) for k in ks})
    result[f"mrr@{max(ks)}"] = mean_reciprocal_rank(ranks)
    result.update({f"belge_recall@{k}": recall_at_k(document_ranks, k) for k in ks})
    if answer:
        # Kaynak satırı ayrı ölçülür; yanıt ölçütlerine girmez
        parts = [split_answer(a) for a in map_parallel(answer, [g["question"] for g in gold], workers)]
        answers = [body for body, _ in parts]
        result["atif_dogrulugu"] = sum(
            first_hit_rank(cited_docs(numbers, docs[:context_size]), g) is not None
            for (_, numbers), docs, g in zip(parts, retrieved, gold)
        ) / len(gold)
        result["em"] = sum(exact_match(a, g["answer"]) for a, g in zip(answers, gold)) / len(gold)
        result["icerir"] = sum(contains_match(a, g["answer"]) for a, g in zip(answers, gold)) / len(gold)
        result["f1"] = sum(f1_score(a, g["answer"]) for a, g in zip(answers, gold)) / len(gold)
        if embed:
            result["groundedness"] = sum(
                groundedness(a, [d.page_content for d in docs[:context_size]], embed)
                for a, docs in zip(answers, retrieved)
            ) / len(gold)
    return result


def main():
    parser = argparse.ArgumentParser(description="ZeKamu RAG değerlendirmesi")
    parser.add_argument("--gold", required=True, help="kontrol kümesi CSV dosyası")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--yanit", action="store_true", help="LLM yanıtı da üret; EM, F1, Groundedness (API kotası harcar)")
    parser.add_argument("--paralel", type=int, default=3, help="aynı anda gönderilen istek sayısı")
    parser.add_argument("--yanit-dosyasi", default="yanitlar.jsonl")
    args = parser.parse_args()

    gold = load_gold(args.gold, args.split)
    if not gold:
        raise SystemExit("HATA: kontrol kümesinde uygun soru yok")

    from app import INDEX_SETTINGS, RAGSystem  # .env dosyasını da yükler; ağır bağımlılıklar yalnızca gerçek koşuda yüklenir

    from llm import get_model, get_provider

    rag = RAGSystem()
    if not rag.load_vectorstore():
        raise SystemExit("HATA: bu ayarlarla oluşturulmuş bir indeks yok. Önce uygulamada sistemi başlatın.")
    rag.vectorstore.embedding_function = LockedEmbeddings(rag.embeddings)
    rag.create_qa_chain()

    indexed = {doc_key(d.metadata.get("source", "")) for d in rag.vectorstore.docstore._dict.values()}
    missing = {g["doc"] for g in gold} - indexed
    if missing:
        print(f"UYARI: kontrol kümesindeki {len(missing)} belge indekste yok; bu sorular ıskalanmış sayılır.")

    ask = cached_answers(rag.rag_chain.invoke, args.yanit_dosyasi, f"{get_model()} | {INDEX_SETTINGS} | {PROMPT_VERSION}") if args.yanit else None
    try:
        result = evaluate(
            gold,
            retrieve=lambda q: rag.vectorstore.similarity_search(q, k=10),
            answer=ask,
            embed=rag.embeddings.embed_documents,
            workers=args.paralel,
        )
    except Exception as e:
        if not is_temporary(e):
            raise
        raise SystemExit("API kotası doldu veya servis yoğun. Alınan yanıtlar saklandı; aynı komut sonra kaldığı yerden devam eder.")
    result = {
        "tarih": date.today().isoformat(),
        "indeks": INDEX_SETTINGS,
        "yanit_modeli": f"{get_provider()}/{get_model()}" if args.yanit else None,
        "istem": PROMPT_VERSION if args.yanit else None,
        **result,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
