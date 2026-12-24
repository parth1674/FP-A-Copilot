"""Chunking, embeddings and hybrid (keyword + meaning) search."""
import io, logging, math, re
from collections import Counter
from functools import lru_cache
from pypdf import PdfReader

def extract(name, data):
    if name.lower().endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")

def chunk(text, size=120, overlap=30):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w) - overlap, 1), size - overlap) if w]

@lru_cache(maxsize=1)
def model():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")  # downloads once, runs locally, no key

def embed(texts):
    return [[float(x) for x in v] for v in model().embed(list(texts))]

words = lambda t: re.findall(r"[a-z0-9]+", t.lower())

def bm25(query, texts):
    tf = [Counter(words(t)) for t in texts]
    avg = sum(sum(t.values()) for t in tf) / len(tf) or 1
    df = Counter(w for t in tf for w in t)
    return [sum(math.log(1 + (len(tf) - df[w] + .5) / (df[w] + .5)) * t[w] * 2.5 /
                (t[w] + 1.5 * (.25 + .75 * sum(t.values()) / avg)) for w in set(words(query)) if t[w]) for t in tf]

def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / ((math.hypot(*a) * math.hypot(*b)) or 1)

def search(query, chunks, top=3):
    """chunks: dicts with source, text and optionally embedding. Merges both rankings (RRF)."""
    if not chunks:
        return []
    keyword = bm25(query, [c["text"] for c in chunks])
    rankings = [[i for i in sorted(range(len(chunks)), key=lambda i: -keyword[i]) if keyword[i] > 0]]
    try:
        missing = [c for c in chunks if not c.get("embedding")]
        for c, v in zip(missing, embed(c["text"] for c in missing)):
            c["embedding"] = v
        q = embed([query])[0]
        rankings.append(sorted(range(len(chunks)), key=lambda i: -cosine(q, chunks[i]["embedding"])))
    except Exception:
        logging.exception("Embeddings unavailable, using keyword search only")
    score = Counter()
    for ranking in rankings:
        for pos, i in enumerate(ranking[:20]):
            score[i] += 1 / (60 + pos)
    return [{"source": chunks[i]["source"], "text": chunks[i]["text"]} for i, _ in score.most_common(top)]
