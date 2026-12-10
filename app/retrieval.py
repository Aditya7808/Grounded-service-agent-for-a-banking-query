"""Hybrid retrieval (BM25 + Dense Vector + RRF) with policy governance filtering."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import (
    EMBEDDING_MODEL,
    NON_POLICY_DOC_IDS,
    POLICY_CORPUS_DIR,
    SUPERSEDED_DOCS,
)


@dataclass
class PolicyChunk:
    doc_id: str
    title: str
    section: str
    text: str
    is_policy: bool
    superseded_by: Optional[str] = None


@dataclass
class RetrievalResult:
    chunk: PolicyChunk
    rrf_score: float
    bm25_rank: Optional[int]
    dense_rank: Optional[int]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_DOMAIN_EXPANSIONS: list[tuple[str, str]] = [
    (r"\b(withdraw|withdrawal|atm)\b", "cash advance"),
    (r"\b(shop i have never been|never been to|someone used my card|unauthorised|unauthorized)\b", "transaction dispute card-present fraud"),
    (r"\b(singapore|abroad|overseas|international)\b", "foreign currency markup"),
    (r"\b(autopay|auto-pay|standing instruction)\b", "standing instruction payments"),
    (r"\b(lost|stolen|block)\b", "card block replacement"),
    (r"\b(higher limit|limit increase|raise my limit|increase my limit)\b", "credit limit increase mandatory declines 6 months"),
]


def _expand_query(query: str) -> str:
    extra = [exp for pat, exp in _DOMAIN_EXPANSIONS if re.search(pat, query.lower())]
    return f"{query} {' '.join(extra)}".strip() if extra else query


def _local_hash_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic local n-gram + word embedding fallback for offline/test runs."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(tok[i : i + 3])
    for feat in features:
        h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _parse_policy_file(path: Path) -> list[PolicyChunk]:
    raw = path.read_text(encoding="utf-8").strip()
    lines = raw.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem

    doc_id_match = re.search(r"Document ID:\s*(POL-[A-Z]+-\d+)", raw)
    doc_id = doc_id_match.group(1) if doc_id_match else path.stem.split("_")[0]

    is_draft_or_non_policy = (
        doc_id in NON_POLICY_DOC_IDS
        or "DRAFT" in raw[:300]
        or "Not policy." in raw[:400]
    )
    superseded_by = SUPERSEDED_DOCS.get(doc_id)

    # Split by level-2 markdown headings (## ) to keep chunks focused
    sections = re.split(r"(?m)^##\s+", raw)
    chunks: list[PolicyChunk] = []

    if len(sections) <= 1:
        chunks.append(
            PolicyChunk(
                doc_id=doc_id,
                title=title,
                section="Full Document",
                text=raw,
                is_policy=not is_draft_or_non_policy,
                superseded_by=superseded_by,
            )
        )
        return chunks

    header_block = sections[0].strip()
    for sec in sections[1:]:
        sec_lines = sec.splitlines()
        sec_title = sec_lines[0].strip() if sec_lines else "Section"
        sec_body = "\n".join(sec_lines[1:]).strip()
        full_text = f"{header_block}\n\n## {sec_title}\n{sec_body}".strip()
        chunks.append(
            PolicyChunk(
                doc_id=doc_id,
                title=title,
                section=sec_title,
                text=full_text,
                is_policy=not is_draft_or_non_policy,
                superseded_by=superseded_by,
            )
        )
    return chunks


class HybridRetriever:
    """Combines BM25 lexical search and dense vector similarity via RRF."""

    def __init__(
        self,
        corpus_dir: Path = POLICY_CORPUS_DIR,
        use_remote_embeddings: bool = True,
        rrf_k: int = 60,
    ) -> None:
        self.corpus_dir = corpus_dir
        self.rrf_k = rrf_k
        self.chunks: list[PolicyChunk] = []
        for md_file in sorted(corpus_dir.glob("*.md")):
            self.chunks.extend(_parse_policy_file(md_file))

        tokenized_corpus = [_tokenize(f"{c.doc_id} {c.title} {c.section} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

        self._client = None
        self._use_remote_embedder = False
        if use_remote_embeddings and os.getenv("GEMINI_API_KEY"):
            try:
                from google import genai

                self._client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
                self._use_remote_embedder = True
            except Exception:
                self._client = None
                self._use_remote_embedder = False

        self._chunk_embeddings, self._use_remote_embedder = self._build_index_embeddings(
            [c.text for c in self.chunks]
        )

    def _build_index_embeddings(self, texts: list[str]) -> tuple[np.ndarray, bool]:
        if self._use_remote_embedder and self._client is not None:
            try:
                resp = self._client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts,
                )
                vecs = np.array([e.values for e in resp.embeddings], dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                return vecs / norms, True
            except Exception:
                pass

        return np.vstack([_local_hash_embedding(t) for t in texts]), False

    def _embed_query(self, query: str) -> np.ndarray:
        if self._use_remote_embedder and self._client is not None:
            resp = self._client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[query],
            )
            vec = np.array(resp.embeddings[0].values, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 0 else vec
        return _local_hash_embedding(query)

    def search(
        self,
        query: str,
        top_k: int = 5,
        include_non_policy: bool = False,
    ) -> tuple[list[RetrievalResult], list[str]]:
        """Run hybrid retrieval and return (results, governance_notes)."""
        governance_notes: list[str] = []
        expanded_query = _expand_query(query)
        q_tokens = _tokenize(expanded_query)
        bm25_scores = self._bm25.get_scores(q_tokens)
        bm25_order = np.argsort(-bm25_scores)

        q_emb = self._embed_query(expanded_query)
        dense_scores = self._chunk_embeddings @ q_emb
        dense_order = np.argsort(-dense_scores)

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        scored: list[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            if not chunk.is_policy and not include_non_policy:
                if bm25_ranks[idx] <= 5 or dense_ranks[idx] <= 5:
                    governance_notes.append(
                        f"Filtered non-policy draft document {chunk.doc_id} from authoritative results."
                    )
                continue

            # Minimum relevance floor: skip chunks with zero lexical overlap and very weak dense match
            if bm25_scores[idx] <= 0.0 and dense_scores[idx] < 0.20:
                continue

            b_rank = bm25_ranks[idx]
            d_rank = dense_ranks[idx]
            rrf = (1.0 / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + d_rank))
            scored.append(
                RetrievalResult(
                    chunk=chunk,
                    rrf_score=rrf,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                )
            )

        scored.sort(key=lambda r: r.rrf_score, reverse=True)
        top_results = scored[:top_k]

        # Enforce precedence: if POL-CRD-011 is retrieved, ensure POL-CRD-001 s.3 is also present
        top_doc_ids = {r.chunk.doc_id for r in top_results}
        if "POL-CRD-011" in top_doc_ids:
            governance_notes.append(
                "Precedence applied: POL-CRD-001 (6-month bar) prevails over POL-CRD-011 (3 months)."
            )
            if "POL-CRD-001" not in top_doc_ids:
                for idx, chunk in enumerate(self.chunks):
                    if chunk.doc_id == "POL-CRD-001" and "Mandatory declines" in chunk.section:
                        top_results.append(
                            RetrievalResult(
                                chunk=chunk,
                                rrf_score=0.0,
                                bm25_rank=bm25_ranks[idx],
                                dense_rank=dense_ranks[idx],
                            )
                        )
                        break

        # Also check query-relevance floor: if best BM25 score is 0 and dense cosine < 0.15, flag miss
        best_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) else 0.0
        best_dense = float(np.max(dense_scores)) if len(dense_scores) else 0.0
        if best_bm25 == 0.0 and best_dense < 0.15:
            governance_notes.append("Low retrieval confidence: query may be out of corpus.")

        return top_results, governance_notes
