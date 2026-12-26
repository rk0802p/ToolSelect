"""Semantic & lexical tool retrieval, dynamic catalog overlays, and versioned indexes (Phase 10).

Design invariants:
- Pure CPU-first implementation using existing dependencies (NumPy, SciPy, scikit-learn, stdlib).
- Deterministic ordering and tie-breaking everywhere: sort by ``(-score, tool_id)``.
- Zero label leakage: tool documents are derived solely from catalog definitions; query
  inputs contain only natural-language ``text`` (and optional ``context``), never target labels,
  ground-truth tool IDs, or reference annotations.
- Retrieval scores and similarities are NOT calibrated probabilities.
- Dynamic catalog overlays never mutate the canonical ``catalog/tools_v2.json`` file on disk,
  and newly registered tools never receive automatic execution authorization
  (``execution_authorized=False``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from toolselect.catalog import (
    AvailabilityStatus,
    ToolCatalog,
    ToolDefinition,
    _canonical_json_bytes,
)

RETRIEVAL_INDEX_SCHEMA_VERSION: Final[str] = "1.0.0"
DYNAMIC_OVERLAY_SCHEMA_VERSION: Final[str] = "1.0.0"

INDEX_MANIFEST_FILENAME: Final[str] = "index.json"
INDEX_EMBEDDINGS_FILENAME: Final[str] = "tool_embeddings.npy"
INDEX_TFIDF_WORD_FILENAME: Final[str] = "tfidf_word.joblib"
INDEX_TFIDF_CHAR_FILENAME: Final[str] = "tfidf_char.joblib"
INDEX_BM25_FILENAME: Final[str] = "bm25.json"

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
        "will",
        "you",
        "your",
        "can",
        "could",
        "would",
        "should",
        "please",
        "me",
        "my",
        "our",
        "we",
    }
)


class RetrievalError(RuntimeError):
    """Raised when retrieval indexes, overlays, or queries are invalid or incompatible."""


class ToolRepresentationStrategy(StrEnum):
    """Controlled strategies for converting a ``ToolDefinition`` into searchable text."""

    ID_NAME_DESC = "id_name_desc"
    STRUCTURED_CORE = "structured_core"
    FULL_CATALOG = "full_catalog"
    FULL_WITH_EXAMPLES = "full_with_examples"


def tokenize_text(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in _STOPWORDS]
    return tokens


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _format_tool_id_words(tool_id: str) -> str:
    return tool_id.replace(".", " ").replace("_", " ")


def build_tool_document(
    tool: ToolDefinition,
    strategy: ToolRepresentationStrategy | str = ToolRepresentationStrategy.FULL_CATALOG,
) -> str:
    """Build a deterministic searchable text document for one catalog tool.

    ``confused_with`` and ``limitations`` are included only in richer strategies
    (and clearly labelled) so we can ablate their effect honestly rather than
    assuming more text always helps.
    """
    strat = ToolRepresentationStrategy(strategy) if isinstance(strategy, str) else strategy
    parts: list[str] = [
        f"Tool: {_format_tool_id_words(tool.tool_id)} ({tool.name}).",
        f"Domain: {tool.domain}.",
        f"Description: {tool.description}",
    ]

    if strat is ToolRepresentationStrategy.ID_NAME_DESC:
        return " ".join(parts)

    parts.append(f"Operation: {tool.operation.value}.")
    parts.append("Capabilities: " + "; ".join(tool.capabilities) + ".")

    req_set = set(tool.input_schema.required)
    req_parts: list[str] = []
    opt_parts: list[str] = []
    for pname in sorted(tool.input_schema.properties):
        pschema = tool.input_schema.properties[pname]
        desc = pschema.description
        if pschema.enum:
            enum_str = ", ".join(str(v) for v in pschema.enum)
            desc = f"{desc} Allowed values: {enum_str}."
        entry = f"{pname.replace('_', ' ')} ({pschema.type.value}): {desc}"
        if pname in req_set:
            req_parts.append(entry)
        else:
            opt_parts.append(entry)

    if req_parts:
        parts.append("Required arguments: " + "; ".join(req_parts))
    if opt_parts:
        parts.append("Optional arguments: " + "; ".join(opt_parts))

    if strat is ToolRepresentationStrategy.STRUCTURED_CORE:
        return " ".join(parts)

    if tool.limitations:
        parts.append("Limitations: " + "; ".join(tool.limitations) + ".")
    if tool.confused_with:
        confused_words = ", ".join(_format_tool_id_words(cid) for cid in tool.confused_with)
        parts.append(f"Distinct from: {confused_words}.")

    if strat is ToolRepresentationStrategy.FULL_CATALOG:
        return " ".join(parts)

    if tool.positive_examples:
        parts.append("Example requests: " + " | ".join(tool.positive_examples))
    return " ".join(parts)


def build_tool_documents(
    catalog: ToolCatalog,
    strategy: ToolRepresentationStrategy | str = ToolRepresentationStrategy.FULL_CATALOG,
    *,
    active_only: bool = True,
) -> tuple[list[str], list[str]]:
    """Return deterministically sorted ``(tool_ids, documents)`` for a catalog."""
    tools = [
        tool
        for tool in catalog.tools
        if not active_only or tool.availability is AvailabilityStatus.ACTIVE
    ]
    tools_sorted = sorted(tools, key=lambda t: t.tool_id)
    tool_ids = [t.tool_id for t in tools_sorted]
    docs = [build_tool_document(t, strategy) for t in tools_sorted]
    return tool_ids, docs


def _rank_scores(
    tool_ids: Sequence[str],
    scores: Sequence[float] | np.ndarray,
    *,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Sort ``(tool_id, score)`` descending with deterministic ``tool_id`` tie-break."""
    paired = [(str(tid), float(sc)) for tid, sc in zip(tool_ids, scores, strict=True)]
    paired.sort(key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        return paired[:top_k]
    return paired


class BM25Retriever:
    """Pure NumPy/stdlib Okapi BM25 retriever with deterministic tie-breaking."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("BM25 k1 must be >= 0.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("BM25 b must be in [0, 1].")
        self.k1 = float(k1)
        self.b = float(b)
        self.tool_ids: list[str] = []
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}

    def fit(self, tool_ids: Sequence[str], documents: Sequence[str]) -> BM25Retriever:
        if len(tool_ids) != len(documents):
            raise RetrievalError("BM25 tool_ids and documents must have equal length.")
        if not tool_ids:
            raise RetrievalError("BM25 requires at least one tool document.")
        self.tool_ids = list(tool_ids)
        self.doc_freqs = []
        self.doc_lens = []
        df_counter: Counter[str] = Counter()

        for doc in documents:
            toks = tokenize_text(doc, remove_stopwords=True)
            counts = Counter(toks)
            self.doc_freqs.append(dict(counts))
            self.doc_lens.append(len(toks))
            for tok in counts:
                df_counter[tok] += 1

        n_docs = len(self.tool_ids)
        self.avgdl = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0
        self.idf = {
            tok: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for tok, df in sorted(df_counter.items())
        }
        return self

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25 score vector aligned with ``self.tool_ids``."""
        if not self.tool_ids:
            raise RetrievalError("BM25Retriever is not fitted.")
        q_tokens = tokenize_text(query, remove_stopwords=True)
        scores = np.zeros(len(self.tool_ids), dtype=np.float32)
        if not q_tokens:
            return scores
        for idx, (tf_map, dl) in enumerate(zip(self.doc_freqs, self.doc_lens, strict=True)):
            total = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                idf_val = self.idf.get(tok, 0.0)
                total += idf_val * ((tf * (self.k1 + 1.0)) / (tf + norm))
            scores[idx] = total
        return scores

    def search(self, query: str, *, top_k: int = 10) -> list[tuple[str, float]]:
        return _rank_scores(self.tool_ids, self.score_all(query), top_k=top_k)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "tool_ids": self.tool_ids,
            "doc_freqs": self.doc_freqs,
            "doc_lens": self.doc_lens,
            "avgdl": self.avgdl,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BM25Retriever:
        obj = cls(k1=float(data["k1"]), b=float(data["b"]))
        obj.tool_ids = list(data["tool_ids"])
        obj.doc_freqs = [{str(k): int(v) for k, v in d.items()} for d in data["doc_freqs"]]
        obj.doc_lens = [int(x) for x in data["doc_lens"]]
        obj.avgdl = float(data["avgdl"])
        obj.idf = {str(k): float(v) for k, v in data["idf"].items()}
        return obj


class KeywordToolRetriever:
    """Deterministic weighted keyword overlap baseline over catalog fields."""

    def __init__(self, catalog: ToolCatalog, *, active_only: bool = True) -> None:
        tools = [
            tool
            for tool in catalog.tools
            if not active_only or tool.availability is AvailabilityStatus.ACTIVE
        ]
        self._tools = sorted(tools, key=lambda t: t.tool_id)
        self.tool_ids = [t.tool_id for t in self._tools]
        self._field_tokens: list[dict[str, set[str]]] = []
        self._enum_phrases: list[list[str]] = []

        for tool in self._tools:
            id_toks = set(tokenize_text(_format_tool_id_words(tool.tool_id)))
            name_toks = set(tokenize_text(tool.name))
            domain_toks = set(tokenize_text(tool.domain))
            cap_toks = set(tokenize_text(" ".join(tool.capabilities)))
            desc_toks = set(tokenize_text(tool.description))
            param_toks = set(
                tokenize_text(
                    " ".join(
                        f"{p.replace('_', ' ')} {s.description}"
                        for p, s in tool.input_schema.properties.items()
                    )
                )
            )
            enum_list: list[str] = []
            for s in tool.input_schema.properties.values():
                if s.enum:
                    for val in s.enum:
                        enum_list.append(str(val).lower())
            self._field_tokens.append(
                {
                    "id": id_toks,
                    "name": name_toks,
                    "domain": domain_toks,
                    "cap": cap_toks,
                    "desc": desc_toks,
                    "param": param_toks,
                }
            )
            self._enum_phrases.append(enum_list)

    def score_all(self, query: str) -> np.ndarray:
        q_toks = set(tokenize_text(query))
        q_lower = query.lower()
        scores = np.zeros(len(self.tool_ids), dtype=np.float32)
        if not q_toks:
            return scores
        denom = float(len(q_toks))
        for idx, (fields, enums) in enumerate(
            zip(self._field_tokens, self._enum_phrases, strict=True)
        ):
            s = 0.0
            s += 3.0 * (len(q_toks & fields["id"]) / max(len(fields["id"]), 1))
            s += 2.5 * (len(q_toks & fields["name"]) / max(len(fields["name"]), 1))
            s += 1.0 * (len(q_toks & fields["domain"]) / max(len(fields["domain"]), 1))
            s += 1.8 * (len(q_toks & fields["cap"]) / denom)
            s += 1.4 * (len(q_toks & fields["desc"]) / denom)
            s += 1.2 * (len(q_toks & fields["param"]) / denom)
            if any(e and e in q_lower for e in enums):
                s += 0.5
            scores[idx] = s
        return scores

    def search(self, query: str, *, top_k: int = 10) -> list[tuple[str, float]]:
        return _rank_scores(self.tool_ids, self.score_all(query), top_k=top_k)


def _reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[str, float]]],
    tool_ids: Sequence[str],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute Reciprocal Rank Fusion scores aligned with ``tool_ids``."""
    id_to_idx = {tid: idx for idx, tid in enumerate(tool_ids)}
    fused = np.zeros(len(tool_ids), dtype=np.float32)
    ws = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(ws) != len(ranked_lists):
        raise ValueError("RRF weights must match number of ranked lists.")
    for ranked, weight in zip(ranked_lists, ws, strict=True):
        for rank_idx, (tid, _sc) in enumerate(ranked, start=1):
            idx = id_to_idx.get(tid)
            if idx is not None:
                fused[idx] += float(weight) / (float(k) + float(rank_idx))
    return fused


def _minmax_norm(vec: np.ndarray) -> np.ndarray:
    if vec.size == 0:
        return vec
    vmin = float(np.min(vec))
    vmax = float(np.max(vec))
    if vmax - vmin <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return ((vec - vmin) / (vmax - vmin)).astype(np.float32)


@dataclass
class RetrievalIndex:
    """In-memory versioned retrieval index backed by sparse and dense representations."""

    schema_version: str
    catalog_id: str
    catalog_version: str
    catalog_hash: str
    representation_strategy: str
    tool_ids: list[str]
    documents: list[str]
    bm25: BM25Retriever
    tfidf_word: TfidfVectorizer
    tfidf_word_matrix: Any  # scipy csr_matrix
    tfidf_char: TfidfVectorizer
    tfidf_char_matrix: Any  # scipy csr_matrix
    tool_embeddings: np.ndarray | None  # shape (T, D), L2-normalized float32
    encoder_spec_hash: str | None
    encoder_model_id: str | None
    encoder_revision: str | None
    created_at_utc: str
    active_only: bool = True
    is_overlay: bool = False
    base_catalog_hash: str | None = None
    overlay_hash: str | None = None

    def score_method(
        self,
        method: str,
        *,
        query: str,
        query_embedding: np.ndarray | None = None,
        catalog: ToolCatalog | None = None,
        rrf_k: int = 60,
        hybrid_alpha_dense: float = 0.65,
    ) -> np.ndarray:
        """Return raw similarity/fusion score vector aligned with ``self.tool_ids``."""
        m = method.lower()
        if m == "bm25":
            return self.bm25.score_all(query)
        if m == "tfidf_word":
            q_vec = self.tfidf_word.transform([query])
            return np.asarray(
                (self.tfidf_word_matrix @ q_vec.T).toarray(), dtype=np.float32
            ).ravel()
        if m == "tfidf_char":
            q_vec = self.tfidf_char.transform([query])
            return np.asarray(
                (self.tfidf_char_matrix @ q_vec.T).toarray(), dtype=np.float32
            ).ravel()
        if m == "tfidf_wordchar":
            s_w = self.score_method("tfidf_word", query=query)
            s_c = self.score_method("tfidf_char", query=query)
            return (0.55 * s_w + 0.45 * s_c).astype(np.float32)
        if m == "keyword":
            if catalog is None:
                raise RetrievalError("Keyword retrieval requires a ToolCatalog instance.")
            kw = KeywordToolRetriever(catalog, active_only=self.active_only)
            kw_map = dict(zip(kw.tool_ids, kw.score_all(query), strict=True))
            return np.array([kw_map.get(tid, 0.0) for tid in self.tool_ids], dtype=np.float32)
        if m == "minilm_dense":
            if self.tool_embeddings is None or query_embedding is None:
                raise RetrievalError(
                    "Dense retrieval requires both indexed tool_embeddings and query_embedding."
                )
            q = np.asarray(query_embedding, dtype=np.float32).ravel()
            if q.shape[0] != self.tool_embeddings.shape[1]:
                raise RetrievalError(
                    f"Query embedding dim {q.shape[0]} != indexed dim "
                    f"{self.tool_embeddings.shape[1]}."
                )
            norm = float(np.linalg.norm(q))
            if norm > 1e-12:
                q = q / norm
            return (self.tool_embeddings @ q).astype(np.float32)
        if m == "hybrid_linear":
            s_lex = _minmax_norm(
                0.5 * _minmax_norm(self.bm25.score_all(query))
                + 0.5 * _minmax_norm(self.score_method("tfidf_wordchar", query=query))
            )
            s_dense = _minmax_norm(
                self.score_method("minilm_dense", query=query, query_embedding=query_embedding)
            )
            a = float(hybrid_alpha_dense)
            return (a * s_dense + (1.0 - a) * s_lex).astype(np.float32)
        if m == "rrf_lexical_semantic":
            r_bm25 = _rank_scores(self.tool_ids, self.bm25.score_all(query))
            r_tfidf = _rank_scores(self.tool_ids, self.score_method("tfidf_wordchar", query=query))
            r_dense = _rank_scores(
                self.tool_ids,
                self.score_method("minilm_dense", query=query, query_embedding=query_embedding),
            )
            return _reciprocal_rank_fusion(
                [r_bm25, r_tfidf, r_dense],
                self.tool_ids,
                k=rrf_k,
                weights=[0.25, 0.25, 0.50],
            )
        raise RetrievalError(f"Unknown retrieval method: {method!r}.")

    def search(
        self,
        method: str,
        *,
        query: str,
        query_embedding: np.ndarray | None = None,
        catalog: ToolCatalog | None = None,
        top_k: int = 10,
        rrf_k: int = 60,
        hybrid_alpha_dense: float = 0.65,
    ) -> list[dict[str, Any]]:
        """Return deterministically ranked top-k tool candidates with scores."""
        scores = self.score_method(
            method,
            query=query,
            query_embedding=query_embedding,
            catalog=catalog,
            rrf_k=rrf_k,
            hybrid_alpha_dense=hybrid_alpha_dense,
        )
        ranked = _rank_scores(self.tool_ids, scores, top_k=top_k)
        return [
            {
                "rank": idx,
                "tool_id": tid,
                "score": round(float(sc), 6),
                "score_kind": f"retrieval_{method}",
                "is_probability": False,
                "execution_authorized": False,
            }
            for idx, (tid, sc) in enumerate(ranked, start=1)
        ]

    def score_batch(
        self,
        method: str,
        *,
        queries: Sequence[str],
        query_embeddings: np.ndarray | None = None,
        catalog: ToolCatalog | None = None,
        rrf_k: int = 60,
        hybrid_alpha_dense: float = 0.65,
    ) -> np.ndarray:
        """Compute score matrix ``(N, T)`` aligned with ``queries`` and ``self.tool_ids``."""
        m = method.lower()
        n_q = len(queries)
        n_t = len(self.tool_ids)
        if m == "tfidf_word":
            q_mat = self.tfidf_word.transform(queries)
            return np.asarray((q_mat @ self.tfidf_word_matrix.T).toarray(), dtype=np.float32)
        if m == "tfidf_char":
            q_mat = self.tfidf_char.transform(queries)
            return np.asarray((q_mat @ self.tfidf_char_matrix.T).toarray(), dtype=np.float32)
        if m == "tfidf_wordchar":
            s_w = self.score_batch("tfidf_word", queries=queries)
            s_c = self.score_batch("tfidf_char", queries=queries)
            return (0.55 * s_w + 0.45 * s_c).astype(np.float32)
        if m == "minilm_dense":
            if self.tool_embeddings is None or query_embeddings is None:
                raise RetrievalError(
                    "Batch dense retrieval requires tool_embeddings and query_embeddings."
                )
            q_mat = np.asarray(query_embeddings, dtype=np.float32)
            norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            q_norm = q_mat / norms
            return (q_norm @ self.tool_embeddings.T).astype(np.float32)

        out = np.zeros((n_q, n_t), dtype=np.float32)
        if m == "bm25":
            for i, q in enumerate(queries):
                out[i] = self.bm25.score_all(q)
            return out
        if m == "keyword":
            if catalog is None:
                raise RetrievalError("Batch keyword retrieval requires a ToolCatalog instance.")
            kw = KeywordToolRetriever(catalog, active_only=self.active_only)
            idx_map = {tid: j for j, tid in enumerate(kw.tool_ids)}
            col_order = [idx_map.get(tid, -1) for tid in self.tool_ids]
            for i, q in enumerate(queries):
                scores = kw.score_all(q)
                for j, src in enumerate(col_order):
                    if src >= 0:
                        out[i, j] = scores[src]
            return out
        if m == "hybrid_linear":
            bm25_mat = self.score_batch("bm25", queries=queries)
            tfidf_mat = self.score_batch("tfidf_wordchar", queries=queries)
            dense_mat = self.score_batch(
                "minilm_dense", queries=queries, query_embeddings=query_embeddings
            )
            a = float(hybrid_alpha_dense)
            for i in range(n_q):
                s_lex = _minmax_norm(
                    0.5 * _minmax_norm(bm25_mat[i]) + 0.5 * _minmax_norm(tfidf_mat[i])
                )
                s_den = _minmax_norm(dense_mat[i])
                out[i] = a * s_den + (1.0 - a) * s_lex
            return out
        if m == "rrf_lexical_semantic":
            bm25_mat = self.score_batch("bm25", queries=queries)
            tfidf_mat = self.score_batch("tfidf_wordchar", queries=queries)
            dense_mat = self.score_batch(
                "minilm_dense", queries=queries, query_embeddings=query_embeddings
            )
            for i in range(n_q):
                r_bm25 = _rank_scores(self.tool_ids, bm25_mat[i])
                r_tfidf = _rank_scores(self.tool_ids, tfidf_mat[i])
                r_dense = _rank_scores(self.tool_ids, dense_mat[i])
                out[i] = _reciprocal_rank_fusion(
                    [r_bm25, r_tfidf, r_dense],
                    self.tool_ids,
                    k=rrf_k,
                    weights=[0.25, 0.25, 0.50],
                )
            return out
        raise RetrievalError(f"Unknown retrieval method: {method!r}.")


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def build_retrieval_index(
    catalog: ToolCatalog,
    *,
    strategy: ToolRepresentationStrategy | str = ToolRepresentationStrategy.FULL_CATALOG,
    tool_embeddings: np.ndarray | None = None,
    encoder_spec_hash: str | None = None,
    encoder_model_id: str | None = None,
    encoder_revision: str | None = None,
    active_only: bool = True,
    is_overlay: bool = False,
    base_catalog_hash: str | None = None,
    overlay_hash: str | None = None,
) -> RetrievalIndex:
    """Build a deterministic in-memory retrieval index from a ``ToolCatalog``."""
    strat = ToolRepresentationStrategy(strategy) if isinstance(strategy, str) else strategy
    tool_ids, docs = build_tool_documents(catalog, strat, active_only=active_only)
    if not tool_ids:
        raise RetrievalError("Cannot build retrieval index for an empty active catalog.")

    bm25 = BM25Retriever(k1=1.5, b=0.75).fit(tool_ids, docs)

    tfidf_word = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        min_df=1,
    )
    tfidf_word_mat = tfidf_word.fit_transform(docs)

    tfidf_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        lowercase=True,
        min_df=1,
    )
    tfidf_char_mat = tfidf_char.fit_transform(docs)

    emb_norm: np.ndarray | None = None
    if tool_embeddings is not None:
        emb = np.asarray(tool_embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(tool_ids):
            raise RetrievalError(
                f"tool_embeddings shape {emb.shape} does not match {len(tool_ids)} indexed tools."
            )
        if not np.all(np.isfinite(emb)):
            raise RetrievalError("tool_embeddings contain NaN or Inf values.")
        emb_norm = _normalize_rows(emb)

    return RetrievalIndex(
        schema_version=RETRIEVAL_INDEX_SCHEMA_VERSION,
        catalog_id=catalog.catalog_id,
        catalog_version=catalog.catalog_version,
        catalog_hash=catalog.content_hash(),
        representation_strategy=strat.value,
        tool_ids=tool_ids,
        documents=docs,
        bm25=bm25,
        tfidf_word=tfidf_word,
        tfidf_word_matrix=tfidf_word_mat,
        tfidf_char=tfidf_char,
        tfidf_char_matrix=tfidf_char_mat,
        tool_embeddings=emb_norm,
        encoder_spec_hash=encoder_spec_hash,
        encoder_model_id=encoder_model_id,
        encoder_revision=encoder_revision,
        created_at_utc=datetime.now(UTC).isoformat(),
        active_only=active_only,
        is_overlay=is_overlay,
        base_catalog_hash=base_catalog_hash,
        overlay_hash=overlay_hash,
    )


def save_retrieval_index(index: RetrievalIndex, out_dir: str | Path) -> dict[str, Any]:
    """Persist a retrieval index with SHA-256 checksums for every component."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    word_path = target / INDEX_TFIDF_WORD_FILENAME
    char_path = target / INDEX_TFIDF_CHAR_FILENAME
    bm25_path = target / INDEX_BM25_FILENAME
    emb_path = target / INDEX_EMBEDDINGS_FILENAME
    manifest_path = target / INDEX_MANIFEST_FILENAME

    joblib.dump(
        {"vectorizer": index.tfidf_word, "matrix": index.tfidf_word_matrix},
        word_path,
        compress=3,
    )
    joblib.dump(
        {"vectorizer": index.tfidf_char, "matrix": index.tfidf_char_matrix},
        char_path,
        compress=3,
    )
    bm25_path.write_text(json.dumps(index.bm25.to_dict(), sort_keys=True), encoding="utf-8")

    checksums: dict[str, str] = {
        INDEX_TFIDF_WORD_FILENAME: sha256_file(word_path),
        INDEX_TFIDF_CHAR_FILENAME: sha256_file(char_path),
        INDEX_BM25_FILENAME: sha256_file(bm25_path),
    }

    has_embeddings = index.tool_embeddings is not None
    embedding_dim = int(index.tool_embeddings.shape[1]) if has_embeddings else None
    if has_embeddings and index.tool_embeddings is not None:
        np.save(emb_path, np.ascontiguousarray(index.tool_embeddings, dtype=np.float32))
        checksums[INDEX_EMBEDDINGS_FILENAME] = sha256_file(emb_path)
    elif emb_path.exists():
        emb_path.unlink()

    manifest: dict[str, Any] = {
        "schema_version": index.schema_version,
        "catalog_id": index.catalog_id,
        "catalog_version": index.catalog_version,
        "catalog_hash": index.catalog_hash,
        "representation_strategy": index.representation_strategy,
        "tool_count": len(index.tool_ids),
        "tool_ids": list(index.tool_ids),
        "documents": list(index.documents),
        "active_only": index.active_only,
        "has_embeddings": has_embeddings,
        "embedding_dim": embedding_dim,
        "encoder_spec_hash": index.encoder_spec_hash,
        "encoder_model_id": index.encoder_model_id,
        "encoder_revision": index.encoder_revision,
        "is_overlay": index.is_overlay,
        "base_catalog_hash": index.base_catalog_hash,
        "overlay_hash": index.overlay_hash,
        "created_at_utc": index.created_at_utc,
        "checksums": checksums,
        "scores_are_probabilities": False,
        "execution_authorized": False,
    }
    manifest["manifest_checksum"] = canonical_json_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_checksum"}
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_retrieval_index(
    index_dir: str | Path,
    *,
    expected_catalog_hash: str | None = None,
    expected_encoder_spec_hash: str | None = None,
    expected_strategy: str | None = None,
) -> RetrievalIndex:
    """Load and strictly verify a saved retrieval index artifact."""
    target = Path(index_dir)
    manifest_path = target / INDEX_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RetrievalError(f"Retrieval index manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetrievalError(f"Corrupted retrieval index manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise RetrievalError(f"Retrieval index manifest must be a JSON object: {manifest_path}")
    if manifest.get("schema_version") != RETRIEVAL_INDEX_SCHEMA_VERSION:
        raise RetrievalError(
            f"Unsupported retrieval index schema_version {manifest.get('schema_version')!r}; "
            f"expected {RETRIEVAL_INDEX_SCHEMA_VERSION!r}."
        )

    saved_checksum = manifest.get("manifest_checksum")
    computed_checksum = canonical_json_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_checksum"}
    )
    if saved_checksum != computed_checksum:
        raise RetrievalError(
            f"Retrieval index manifest checksum mismatch in {manifest_path}: "
            f"expected {saved_checksum}, got {computed_checksum}."
        )

    if expected_catalog_hash is not None and manifest.get("catalog_hash") != expected_catalog_hash:
        raise RetrievalError(
            f"Catalog hash mismatch in retrieval index {target}: "
            f"expected {expected_catalog_hash}, got {manifest.get('catalog_hash')}."
        )
    if (
        expected_encoder_spec_hash is not None
        and manifest.get("encoder_spec_hash") != expected_encoder_spec_hash
    ):
        raise RetrievalError(
            f"Encoder spec hash mismatch in retrieval index {target}: "
            f"expected {expected_encoder_spec_hash}, got {manifest.get('encoder_spec_hash')}."
        )
    if (
        expected_strategy is not None
        and manifest.get("representation_strategy") != expected_strategy
    ):
        raise RetrievalError(
            f"Representation strategy mismatch in retrieval index {target}: "
            f"expected {expected_strategy!r}, got {manifest.get('representation_strategy')!r}."
        )

    checksums = manifest.get("checksums") or {}
    for fname, expected_sha in checksums.items():
        fpath = target / fname
        if not fpath.is_file():
            raise RetrievalError(f"Missing retrieval index component file: {fpath}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise RetrievalError(
                f"Checksum mismatch for {fpath}: expected {expected_sha}, got {actual_sha}."
            )

    word_payload = joblib.load(target / INDEX_TFIDF_WORD_FILENAME)
    char_payload = joblib.load(target / INDEX_TFIDF_CHAR_FILENAME)
    bm25_data = json.loads((target / INDEX_BM25_FILENAME).read_text(encoding="utf-8"))
    bm25 = BM25Retriever.from_dict(bm25_data)

    emb: np.ndarray | None = None
    if manifest.get("has_embeddings"):
        emb = np.load(target / INDEX_EMBEDDINGS_FILENAME, allow_pickle=False).astype(np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(manifest["tool_ids"]):
            raise RetrievalError(
                f"Indexed embeddings shape {emb.shape} does not match tool count "
                f"{len(manifest['tool_ids'])}."
            )

    return RetrievalIndex(
        schema_version=str(manifest["schema_version"]),
        catalog_id=str(manifest["catalog_id"]),
        catalog_version=str(manifest["catalog_version"]),
        catalog_hash=str(manifest["catalog_hash"]),
        representation_strategy=str(manifest["representation_strategy"]),
        tool_ids=list(manifest["tool_ids"]),
        documents=list(manifest["documents"]),
        bm25=bm25,
        tfidf_word=word_payload["vectorizer"],
        tfidf_word_matrix=word_payload["matrix"],
        tfidf_char=char_payload["vectorizer"],
        tfidf_char_matrix=char_payload["matrix"],
        tool_embeddings=emb,
        encoder_spec_hash=manifest.get("encoder_spec_hash"),
        encoder_model_id=manifest.get("encoder_model_id"),
        encoder_revision=manifest.get("encoder_revision"),
        created_at_utc=str(manifest["created_at_utc"]),
        active_only=bool(manifest.get("active_only", True)),
        is_overlay=bool(manifest.get("is_overlay", False)),
        base_catalog_hash=manifest.get("base_catalog_hash"),
        overlay_hash=manifest.get("overlay_hash"),
    )


def compute_retrieval_metrics(
    score_matrix: np.ndarray,
    tool_ids: Sequence[str],
    target_tools: Sequence[str],
    *,
    domains: Sequence[str] | None = None,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Compute Recall@K, Precision@K, MRR, nDCG@K, Top-1 acc, and failure rates.

    Every query is assumed to have exactly one relevant target tool (single-label
    supported-tool evaluation). Candidate-generation failure rate at K equals
    ``1 - Recall@K``.
    """
    scores = np.asarray(score_matrix, dtype=np.float32)
    n_q = scores.shape[0]
    if n_q != len(target_tools):
        raise RetrievalError(
            f"score_matrix rows ({n_q}) != target_tools length ({len(target_tools)})."
        )
    if scores.shape[1] != len(tool_ids):
        raise RetrievalError(
            f"score_matrix cols ({scores.shape[1]}) != tool_ids length ({len(tool_ids)})."
        )

    ranks: list[int | None] = []
    for i in range(n_q):
        ranked = _rank_scores(tool_ids, scores[i])
        target = target_tools[i]
        found_rank: int | None = None
        for r_idx, (tid, _sc) in enumerate(ranked, start=1):
            if tid == target:
                found_rank = r_idx
                break
        ranks.append(found_rank)

    def _agg(subset_indices: Sequence[int]) -> dict[str, Any]:
        m = len(subset_indices)
        if m == 0:
            return {"n": 0}
        out: dict[str, Any] = {"n": m}
        mrr_sum = 0.0
        for k in ks:
            hits = sum(
                1
                for idx in subset_indices
                if ranks[idx] is not None and ranks[idx] <= k  # type: ignore[operator]
            )
            recall_k = hits / m
            prec_k = hits / (m * float(k))
            ndcg_sum = 0.0
            for idx in subset_indices:
                r = ranks[idx]
                if r is not None and r <= k:
                    ndcg_sum += 1.0 / math.log2(r + 1.0)
            out[f"recall_at_{k}"] = round(recall_k, 6)
            out[f"precision_at_{k}"] = round(prec_k, 6)
            out[f"ndcg_at_{k}"] = round(ndcg_sum / m, 6)
            out[f"failure_rate_at_{k}"] = round(1.0 - recall_k, 6)
        for idx in subset_indices:
            r = ranks[idx]
            if r is not None:
                mrr_sum += 1.0 / float(r)
        out["mrr"] = round(mrr_sum / m, 6)
        top1_hits = sum(1 for idx in subset_indices if ranks[idx] == 1)
        out["top1_accuracy"] = round(top1_hits / m, 6)
        return out

    all_indices = list(range(n_q))
    summary = _agg(all_indices)

    per_tool: dict[str, dict[str, Any]] = {}
    tool_groups: dict[str, list[int]] = {}
    for i, t in enumerate(target_tools):
        tool_groups.setdefault(t, []).append(i)
    for t in sorted(tool_groups):
        per_tool[t] = _agg(tool_groups[t])

    per_domain: dict[str, dict[str, Any]] = {}
    if domains is not None:
        dom_groups: dict[str, list[int]] = {}
        for i, d in enumerate(domains):
            dom_groups.setdefault(d, []).append(i)
        for d in sorted(dom_groups):
            per_domain[d] = _agg(dom_groups[d])

    return {
        "overall": summary,
        "per_domain": per_domain,
        "per_tool": per_tool,
        "missing_target_count": sum(1 for r in ranks if r is None),
    }


class CatalogOverlayState(BaseModel):
    """Serializable, non-mutating experimental overlay over a frozen base catalog."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DYNAMIC_OVERLAY_SCHEMA_VERSION
    base_catalog_id: str
    base_catalog_version: str
    base_catalog_hash: str
    overlay_id: str
    added_tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    updated_tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    disabled_tools: dict[str, str] = Field(default_factory=dict)
    removed_tools: list[str] = Field(default_factory=list)
    updated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    execution_authorized: bool = False


class DynamicCatalogRegistry:
    """Isolated dynamic catalog manager (add/update/disable/remove without mutating base)."""

    def __init__(
        self, base_catalog: ToolCatalog, overlay: CatalogOverlayState | None = None
    ) -> None:
        self.base_catalog = base_catalog
        self.base_hash = base_catalog.content_hash()
        if overlay is not None:
            if overlay.base_catalog_hash != self.base_hash:
                raise RetrievalError(
                    f"Overlay base_catalog_hash mismatch: expected {self.base_hash}, "
                    f"got {overlay.base_catalog_hash}."
                )
            self.overlay = overlay
        else:
            self.overlay = CatalogOverlayState(
                base_catalog_id=base_catalog.catalog_id,
                base_catalog_version=base_catalog.catalog_version,
                base_catalog_hash=self.base_hash,
                overlay_id=f"{base_catalog.catalog_id}__overlay",
            )

    def _touch(self) -> None:
        self.overlay.updated_at_utc = datetime.now(UTC).isoformat()

    def register_tool(self, tool_data: ToolDefinition | dict[str, Any]) -> ToolDefinition:
        """Register a new experimental tool (never grants execution authorization)."""
        tool_def = (
            tool_data
            if isinstance(tool_data, ToolDefinition)
            else ToolDefinition.model_validate(tool_data)
        )
        known_domains = {d.domain_id for d in self.base_catalog.domains}
        if tool_def.domain not in known_domains:
            raise RetrievalError(
                f"Cannot register tool {tool_def.tool_id!r}: unknown domain {tool_def.domain!r} "
                f"(valid: {sorted(known_domains)})."
            )
        if self.base_catalog.find_tool(tool_def.tool_id) is not None:
            raise RetrievalError(
                f"Tool {tool_def.tool_id!r} already exists in base catalog; use update_tool()."
            )
        if tool_def.tool_id in self.overlay.added_tools:
            raise RetrievalError(
                f"Tool {tool_def.tool_id!r} is already registered in overlay; use update_tool()."
            )
        self.overlay.added_tools[tool_def.tool_id] = tool_def.to_canonical_dict()
        self.overlay.disabled_tools.pop(tool_def.tool_id, None)
        if tool_def.tool_id in self.overlay.removed_tools:
            self.overlay.removed_tools.remove(tool_def.tool_id)
        self._touch()
        return tool_def

    def update_tool(self, tool_id: str, updates: dict[str, Any]) -> ToolDefinition:
        """Update metadata/description/schema of a base or overlay tool."""
        if "tool_id" in updates and updates["tool_id"] != tool_id:
            raise RetrievalError("Cannot change tool_id during update_tool().")
        if tool_id in self.overlay.removed_tools:
            raise RetrievalError(f"Tool {tool_id!r} has been removed from overlay.")

        if tool_id in self.overlay.added_tools:
            merged = dict(self.overlay.added_tools[tool_id])
            merged.update(updates)
            tool_def = ToolDefinition.model_validate(merged)
            self.overlay.added_tools[tool_id] = tool_def.to_canonical_dict()
            self._touch()
            return tool_def

        base_tool = self.base_catalog.find_tool(tool_id)
        if base_tool is None:
            raise RetrievalError(f"Unknown tool_id {tool_id!r}: not in base catalog or overlay.")
        current = dict(self.overlay.updated_tools.get(tool_id, base_tool.to_canonical_dict()))
        current.update(updates)
        tool_def = ToolDefinition.model_validate(current)
        self.overlay.updated_tools[tool_id] = tool_def.to_canonical_dict()
        self._touch()
        return tool_def

    def disable_tool(self, tool_id: str, reason: str = "disabled_in_overlay") -> None:
        """Disable a base or overlay tool without deleting it from history."""
        if self.base_catalog.find_tool(tool_id) is None and tool_id not in self.overlay.added_tools:
            raise RetrievalError(f"Unknown tool_id {tool_id!r}: cannot disable.")
        if tool_id in self.overlay.removed_tools:
            raise RetrievalError(f"Tool {tool_id!r} is already removed.")
        self.overlay.disabled_tools[tool_id] = reason.strip() or "disabled_in_overlay"
        self._touch()

    def enable_tool(self, tool_id: str) -> None:
        """Re-enable a previously disabled tool."""
        if self.base_catalog.find_tool(tool_id) is None and tool_id not in self.overlay.added_tools:
            raise RetrievalError(f"Unknown tool_id {tool_id!r}: cannot enable.")
        self.overlay.disabled_tools.pop(tool_id, None)
        self._touch()

    def remove_tool(self, tool_id: str) -> None:
        """Remove an overlay tool or hide a base tool from the materialized catalog."""
        if tool_id in self.overlay.added_tools:
            del self.overlay.added_tools[tool_id]
            self.overlay.disabled_tools.pop(tool_id, None)
            self._touch()
            return
        if self.base_catalog.find_tool(tool_id) is None:
            raise RetrievalError(f"Unknown tool_id {tool_id!r}: cannot remove.")
        if tool_id not in self.overlay.removed_tools:
            self.overlay.removed_tools.append(tool_id)
            self.overlay.removed_tools.sort()
        self.overlay.updated_tools.pop(tool_id, None)
        self.overlay.disabled_tools.pop(tool_id, None)
        self._touch()

    def overlay_hash(self) -> str:
        payload = self.overlay.model_dump(mode="json")
        payload.pop("updated_at_utc", None)
        return canonical_json_sha256(payload)

    def materialize_catalog(self) -> ToolCatalog:
        """Materialize a new immutable ``ToolCatalog`` reflecting all overlay changes."""
        removed = set(self.overlay.removed_tools)
        tool_map: dict[str, ToolDefinition] = {}
        for tool in self.base_catalog.tools:
            if tool.tool_id in removed:
                continue
            if tool.tool_id in self.overlay.updated_tools:
                t_dict = dict(self.overlay.updated_tools[tool.tool_id])
            else:
                t_dict = tool.to_canonical_dict()
            if tool.tool_id in self.overlay.disabled_tools:
                t_dict["availability"] = AvailabilityStatus.DISABLED.value
                t_dict["deprecation_note"] = self.overlay.disabled_tools[tool.tool_id]
            tool_map[tool.tool_id] = ToolDefinition.model_validate(t_dict)

        for tid, raw in self.overlay.added_tools.items():
            t_dict = dict(raw)
            if tid in self.overlay.disabled_tools:
                t_dict["availability"] = AvailabilityStatus.DISABLED.value
                t_dict["deprecation_note"] = self.overlay.disabled_tools[tid]
            tool_map[tid] = ToolDefinition.model_validate(t_dict)

        # Sanitize cross-references if a tool was removed
        remaining_ids = set(tool_map)
        cleaned_tools: list[ToolDefinition] = []
        for tid in sorted(remaining_ids):
            td = tool_map[tid].to_canonical_dict()
            td["confused_with"] = [c for c in td["confused_with"] if c in remaining_ids]
            if td["replacement_tool_id"] not in remaining_ids:
                td["replacement_tool_id"] = None
            for neg in td["negative_examples"]:
                if neg.get("better_tool_id") not in remaining_ids:
                    neg["better_tool_id"] = None
            cleaned_tools.append(ToolDefinition.model_validate(td))

        return ToolCatalog(
            schema_version=self.base_catalog.schema_version,
            catalog_id=f"{self.base_catalog.catalog_id}-overlay",
            catalog_version=self.base_catalog.catalog_version,
            description=f"{self.base_catalog.description} [Experimental dynamic overlay]",
            domains=self.base_catalog.domains,
            tools=tuple(cleaned_tools),
        )

    def incremental_update_index(
        self,
        previous_index: RetrievalIndex,
        *,
        encode_fn: Any | None = None,
        strategy: ToolRepresentationStrategy | str | None = None,
    ) -> tuple[RetrievalIndex, dict[str, Any]]:
        """Update retrieval index reusing unchanged tool embeddings where possible.

        Dense embeddings are computed **only** for newly added or modified tool documents;
        sparse BM25/TF-IDF matrices are rebuilt over the updated active corpus because
        IDF weights depend globally on document frequencies.
        """
        strat = (
            ToolRepresentationStrategy(strategy)
            if strategy is not None
            else ToolRepresentationStrategy(previous_index.representation_strategy)
        )
        new_catalog = self.materialize_catalog()
        new_ids, new_docs = build_tool_documents(
            new_catalog, strat, active_only=previous_index.active_only
        )
        prev_doc_map = dict(zip(previous_index.tool_ids, previous_index.documents, strict=True))
        prev_emb_map: dict[str, np.ndarray] = {}
        if previous_index.tool_embeddings is not None:
            for tid, vec in zip(
                previous_index.tool_ids, previous_index.tool_embeddings, strict=True
            ):
                prev_emb_map[tid] = vec

        reused = 0
        encoded_ids: list[str] = []
        encoded_docs: list[str] = []
        new_emb_matrix: np.ndarray | None = None

        if previous_index.tool_embeddings is not None:
            emb_dim = int(previous_index.tool_embeddings.shape[1])
            for tid, doc in zip(new_ids, new_docs, strict=True):
                if tid in prev_emb_map and prev_doc_map.get(tid) == doc:
                    reused += 1
                else:
                    encoded_ids.append(tid)
                    encoded_docs.append(doc)
            encoded_map: dict[str, np.ndarray] = {}
            if encoded_docs:
                if encode_fn is None:
                    raise RetrievalError(
                        "Incremental update requires encode_fn to embed added/modified tools: "
                        f"{encoded_ids}"
                    )
                fresh = np.asarray(encode_fn(encoded_docs), dtype=np.float32)
                if fresh.ndim != 2 or fresh.shape != (len(encoded_docs), emb_dim):
                    raise RetrievalError(
                        f"encode_fn returned shape {fresh.shape}, expected "
                        f"({len(encoded_docs)}, {emb_dim})."
                    )
                fresh = _normalize_rows(fresh)
                for tid, vec in zip(encoded_ids, fresh, strict=True):
                    encoded_map[tid] = vec

            rows = [
                prev_emb_map[tid]
                if (tid in prev_emb_map and prev_doc_map.get(tid) == doc)
                else encoded_map[tid]
                for tid, doc in zip(new_ids, new_docs, strict=True)
            ]
            new_emb_matrix = np.vstack(rows).astype(np.float32)

        updated_index = build_retrieval_index(
            new_catalog,
            strategy=strat,
            tool_embeddings=new_emb_matrix,
            encoder_spec_hash=previous_index.encoder_spec_hash,
            encoder_model_id=previous_index.encoder_model_id,
            encoder_revision=previous_index.encoder_revision,
            active_only=previous_index.active_only,
            is_overlay=True,
            base_catalog_hash=self.base_hash,
            overlay_hash=self.overlay_hash(),
        )
        stats = {
            "total_active_tools": len(new_ids),
            "reused_embeddings": reused,
            "newly_encoded_tools": encoded_ids,
            "removed_or_disabled_count": len(set(previous_index.tool_ids) - set(new_ids)),
            "overlay_hash": self.overlay_hash(),
            "execution_authorized": False,
        }
        return updated_index, stats

    def save_overlay(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.overlay.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_overlay(cls, base_catalog: ToolCatalog, path: str | Path) -> DynamicCatalogRegistry:
        p = Path(path)
        if not p.is_file():
            raise RetrievalError(f"Overlay file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        overlay = CatalogOverlayState.model_validate(data)
        return cls(base_catalog, overlay=overlay)
