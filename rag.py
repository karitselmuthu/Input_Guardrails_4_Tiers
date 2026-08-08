"""TF-IDF retrieval over corpus/*.txt for Tier 2's domain SLM."""
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_DIR = Path(__file__).parent / "corpus"

_docs = [p.read_text() for p in sorted(CORPUS_DIR.glob("*.txt"))]
_vectorizer = TfidfVectorizer().fit(_docs)
_doc_vectors = _vectorizer.transform(_docs)


def retrieve(query: str, k: int = 1) -> str:
    q_vec = _vectorizer.transform([query])
    scores = cosine_similarity(q_vec, _doc_vectors)[0]
    top = scores.argsort()[::-1][:k]
    return "\n\n".join(_docs[i] for i in top if scores[i] > 0)
