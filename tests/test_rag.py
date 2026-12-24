import rag

def test_chunk_overlap():
    parts = rag.chunk(" ".join(str(i) for i in range(300)))
    assert len(parts) == 3 and parts[1].split()[0] == "90"

def test_meaning_search_finds_without_shared_words(monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda texts: [[1, 0] if ("flight" in t.lower() or "airfare" in t.lower()) else [0, 1] for t in texts])
    chunks = [{"source": "a", "text": "Marketing campaigns need review"}, {"source": "b", "text": "Flight bookings need approval"}]
    assert rag.search("airfare", chunks)[0]["source"] == "b"
