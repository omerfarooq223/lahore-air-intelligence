"""Lightweight lexical retrieval (BM25 default, TF-IDF cosine alternative) with metadata-aware ranking.

No external dependencies. Ranking = lexical score x authority weight; superseded documents
are excluded from the results unless explicitly requested.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .documents import Chunk, Corpus
from .textnorm import doc_terms, query_terms, raw_tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float
    lexical: float
    superseded: bool = False


class Retriever:
    def __init__(self, corpus: Corpus, method: str = "bm25", expand: bool = True,
                 k1: float = 1.5, b: float = 0.75, title_weight: int = 3):
        if method not in {"bm25", "tfidf"}:
            raise ValueError(method)
        self.corpus, self.method, self.expand, self.k1, self.b = corpus, method, expand, k1, b
        self.chunks = corpus.chunks
        self.tf = []
        for c in self.chunks:
            # 3x title weighting ensures dedicated domain documents outrank passing cross-references
            terms = doc_terms(c.text) + doc_terms(corpus.docs[c.doc_id].title) * title_weight
            self.tf.append(Counter(terms))
        self.qhead = [set(raw_tokens(c.question)) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def _score(self, i: int, q: Counter) -> float:
        tf, dl = self.tf[i], self.len[i]
        if self.method == "bm25":
            s = 0.0
            for w, qw in q.items():
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg)) * (1 + 0.15 * (qw - 1))
            return s
        dot = sum(self.idf.get(w, 0) ** 2 * qw * tf[w] for w, qw in q.items() if w in tf)
        nd = math.sqrt(sum((self.idf[w] * f) ** 2 for w, f in tf.items())) or 1.0
        nq = math.sqrt(sum((self.idf.get(w, 0) * f) ** 2 for w, f in q.items())) or 1.0
        return dot / (nd * nq)

    def search(self, query: str, k: int = 8, include_superseded: bool = False,
               allow_unofficial: bool = True, as_of=None) -> list[Hit]:
        q = Counter(w for w in query_terms(query, self.expand) if w in self.idf)
        if not q:
            return []
        qraw = set(raw_tokens(query))
        hits: list[Hit] = []
        for i, c in enumerate(self.chunks):
            lex = self._score(i, q)
            if lex <= 0:
                continue
            doc = self.corpus.docs[c.doc_id]
            # Primary domain documents whose title directly matches query terms take precedence
            title_terms = set(doc_terms(doc.title))
            title_overlap = len(set(q.keys()) & title_terms)
            if title_overlap:
                lex *= (1.0 + 1.2 * title_overlap)
            sup = self.corpus.is_superseded(c.doc_id)
            if sup and not include_superseded:
                continue
            if not allow_unofficial and not doc.official:
                continue
            # Packaged challenge documents are available evidence regardless of whether publication date is future relative to real clock
            hits.append(Hit(c, lex * doc.authority_weight, lex, sup))
        hits.sort(key=lambda h: (-h.score, h.chunk.cid))
        return hits[:k]
