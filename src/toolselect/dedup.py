"""Deterministic text normalization, duplicate, and near-duplicate detection.

Key design principles:
- Pure Python stdlib (no heavy ML dependencies, tiny RAM footprint).
- Explicit normalization preserving meaningful signals (negation and entity IDs).
- Inverted-index candidate generation over character n-gram shingles so we never
  allocate an O(N^2) dense pairwise similarity matrix.
- Review policy distinguishes intentional contrastive pairs (sharing
  ``contrast_group_id`` with different labels) from accidental duplicates.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Final

from toolselect.catalog import ToolCatalog
from toolselect.dataset import DatasetRecord

_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ORD|INV|PAY|TKT|TSK|DOC|SKU|SPR|cust|user|WH)[-_#]?[A-Z0-9-]{2,}\b",
    re.IGNORECASE,
)
_DATE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2}))?\b"
)
_MONEY_RE: Final[re.Pattern[str]] = re.compile(r"[$€£₹]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?")
_CHANNEL_RE: Final[re.Pattern[str]] = re.compile(r"#[a-z][a-z0-9_-]{1,31}", re.IGNORECASE)
_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"\b\d+(?:\.\d+)?\b")
_NON_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[^\w\s<>-]")

# Expand common negation contractions before stripping apostrophes so
# "don't send" and "do not send" normalize identically while staying distinct
# from "send".
_NEGATION_CONTRACTIONS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bcouldn't\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bshouldn't\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bwouldn't\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bhasn't\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhaven't\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
)

_NEGATION_WORDS: Final[frozenset[str]] = frozenset(
    {"no", "not", "never", "without", "avoid", "stop", "skip", "none", "neither", "nor"}
)


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )


def exact_text_key(text: str) -> str:
    """Whitespace-collapsed, NFKC-normalized exact key (case-sensitive)."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).strip())


def normalize_text(text: str, *, preserve_negation: bool = True) -> str:
    """Normalize text deterministically while preserving IDs and negation cues.

    Steps:
    1. Unicode NFKC normalization + curly quote/dash folding.
    2. Lowercase via ``casefold()``.
    3. Expand negation contractions (``don't`` -> ``do not``) when enabled.
    4. Strip decorative punctuation while keeping hyphens/underscores (IDs) and
       alphanumerics.
    5. Collapse repeated whitespace.
    """
    cleaned = _normalize_quotes(unicodedata.normalize("NFKC", text)).casefold()
    if preserve_negation:
        for pattern, replacement in _NEGATION_CONTRACTIONS:
            cleaned = pattern.sub(replacement, cleaned)
    cleaned = cleaned.replace("'", "")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    # Collapse isolated hyphens left after punctuation removal.
    cleaned = re.sub(r"(?<!\w)-+|-+(?!\w)", " ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def template_skeleton(text: str) -> str:
    """Mask concrete entities (emails, IDs, dates, money, numbers) to spot templates."""
    masked = _normalize_quotes(unicodedata.normalize("NFKC", text))
    masked = _EMAIL_RE.sub("<EMAIL>", masked)
    masked = _DATE_RE.sub("<DATE>", masked)
    masked = _MONEY_RE.sub("<MONEY>", masked)
    masked = _CHANNEL_RE.sub("<CHANNEL>", masked)
    masked = _ID_RE.sub("<ID>", masked)
    masked = _NUMBER_RE.sub("<NUM>", masked)
    masked = masked.casefold()
    for pattern, replacement in _NEGATION_CONTRACTIONS:
        masked = pattern.sub(replacement, masked)
    masked = masked.replace("'", "")
    masked = _NON_WORD_RE.sub(" ", masked)
    masked = re.sub(r"(?<!\w)-+|-+(?!\w)", " ", masked)
    return _WS_RE.sub(" ", masked).strip()


def label_signature(record: DatasetRecord) -> str:
    """Canonical label identity used to detect conflicting duplicate labels."""
    if record.target_tool is not None:
        return f"{record.label_type.value}:{record.target_tool}"
    if record.candidate_tools:
        if record.label_type.value == "ambiguous":
            cands = ",".join(sorted(record.candidate_tools))
        else:
            cands = ",".join(record.candidate_tools)
        return f"{record.label_type.value}:[{cands}]"
    return record.label_type.value


def char_ngrams(text: str, n: int = 4) -> frozenset[str]:
    """Return unique character n-grams for normalized text."""
    if len(text) < n:
        return frozenset({text}) if text else frozenset()
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def token_set(text: str) -> frozenset[str]:
    """Return unique whitespace-delimited tokens."""
    return frozenset(text.split())


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Compute Jaccard similarity |A intersect B| / |A union B|."""
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _has_negation_difference(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> bool:
    return (tokens_a & _NEGATION_WORDS) != (tokens_b & _NEGATION_WORDS)


@dataclass(frozen=True)
class DuplicateGroup:
    """Exact or normalized duplicate records sharing the same text key."""

    kind: str  # "exact" | "normalized"
    text_key: str
    example_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    label_signatures: tuple[str, ...]
    conflicting_labels: bool
    cross_group: bool


@dataclass(frozen=True)
class NearDuplicatePair:
    """Flagged near-duplicate pair with review-policy classification."""

    example_id_a: str
    example_id_b: str
    group_id_a: str
    group_id_b: str
    label_a: str
    label_b: str
    char_jaccard: float
    token_jaccard: float
    negation_differs: bool
    classification: str  # policy bucket


@dataclass(frozen=True)
class TemplateCluster:
    """Cluster of examples collapsing to the same entity-masked skeleton."""

    skeleton: str
    example_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    label_signatures: tuple[str, ...]


@dataclass(frozen=True)
class DuplicateAuditReport:
    """Structured outcome of duplicate, near-duplicate, and template auditing."""

    record_count: int
    ngram_size: int
    near_dup_threshold: float
    high_sim_threshold: float
    template_min_size: int
    candidate_pairs_scored: int
    exact_duplicates: tuple[DuplicateGroup, ...]
    normalized_duplicates: tuple[DuplicateGroup, ...]
    near_duplicate_same_group_count: int
    intentional_contrastive_pairs: tuple[NearDuplicatePair, ...]
    review_cross_group_same_label: tuple[NearDuplicatePair, ...]
    review_cross_group_conflicting_label: tuple[NearDuplicatePair, ...]
    template_clusters: tuple[TemplateCluster, ...]

    @property
    def has_blocking_issues(self) -> bool:
        """True when exact or conflicting normalized duplicates exist."""
        if self.exact_duplicates:
            return True
        return any(dup.conflicting_labels for dup in self.normalized_duplicates)

    def to_dict(self) -> dict[str, object]:
        return {
            "record_count": self.record_count,
            "ngram_size": self.ngram_size,
            "near_dup_threshold": self.near_dup_threshold,
            "high_sim_threshold": self.high_sim_threshold,
            "template_min_size": self.template_min_size,
            "candidate_pairs_scored": self.candidate_pairs_scored,
            "has_blocking_issues": self.has_blocking_issues,
            "exact_duplicate_count": len(self.exact_duplicates),
            "normalized_duplicate_count": len(self.normalized_duplicates),
            "conflicting_duplicate_count": sum(
                1 for d in self.exact_duplicates if d.conflicting_labels
            )
            + sum(1 for d in self.normalized_duplicates if d.conflicting_labels),
            "near_duplicate_same_group_count": self.near_duplicate_same_group_count,
            "intentional_contrastive_pair_count": len(self.intentional_contrastive_pairs),
            "review_cross_group_same_label_count": len(self.review_cross_group_same_label),
            "review_cross_group_conflicting_label_count": len(
                self.review_cross_group_conflicting_label
            ),
            "template_cluster_count": len(self.template_clusters),
            "exact_duplicates": [asdict(g) for g in self.exact_duplicates],
            "normalized_duplicates": [asdict(g) for g in self.normalized_duplicates],
            "intentional_contrastive_pairs": [
                asdict(p) for p in self.intentional_contrastive_pairs
            ],
            "review_cross_group_same_label": [
                asdict(p) for p in self.review_cross_group_same_label
            ],
            "review_cross_group_conflicting_label": [
                asdict(p) for p in self.review_cross_group_conflicting_label
            ],
            "template_clusters": [asdict(c) for c in self.template_clusters],
        }


def audit_duplicates(
    records: list[DatasetRecord] | tuple[DatasetRecord, ...],
    *,
    ngram_size: int = 4,
    near_dup_threshold: float = 0.78,
    high_sim_threshold: float = 0.90,
    max_posting_fraction: float = 0.20,
    template_min_size: int = 4,
) -> DuplicateAuditReport:
    """Audit exact, normalized, near-duplicate, and repetitive template patterns."""
    if ngram_size < 2:
        raise ValueError("ngram_size must be >= 2.")
    if not (0.0 < near_dup_threshold <= 1.0):
        raise ValueError("near_dup_threshold must be in (0, 1].")
    if not (near_dup_threshold <= high_sim_threshold <= 1.0):
        raise ValueError("high_sim_threshold must be in [near_dup_threshold, 1].")
    if template_min_size < 2:
        raise ValueError("template_min_size must be >= 2.")

    ordered = sorted(records, key=lambda r: r.example_id)
    n = len(ordered)

    # 1. Exact duplicates
    by_exact: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in ordered:
        by_exact[exact_text_key(rec.text)].append(rec)

    exact_dups: list[DuplicateGroup] = []
    exact_key_sets: set[tuple[str, ...]] = set()
    for key in sorted(by_exact):
        group = by_exact[key]
        if len(group) < 2:
            continue
        eids = tuple(r.example_id for r in group)
        exact_key_sets.add(eids)
        labels = tuple(sorted({label_signature(r) for r in group}))
        gids = tuple(sorted({r.group_id for r in group}))
        exact_dups.append(
            DuplicateGroup(
                kind="exact",
                text_key=key,
                example_ids=eids,
                group_ids=gids,
                label_signatures=labels,
                conflicting_labels=len(labels) > 1,
                cross_group=len(gids) > 1,
            )
        )

    # 2. Normalized duplicates (skipping groups already identical at exact level)
    norm_texts = [normalize_text(rec.text) for rec in ordered]
    by_norm: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec, ntext in zip(ordered, norm_texts, strict=True):
        by_norm[ntext].append(rec)

    norm_dups: list[DuplicateGroup] = []
    exact_norm_pairs: set[tuple[str, str]] = set()
    for key in sorted(by_norm):
        group = by_norm[key]
        if len(group) < 2:
            continue
        eids = tuple(r.example_id for r in group)
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                exact_norm_pairs.add((eids[i], eids[j]))
        if eids in exact_key_sets:
            continue
        labels = tuple(sorted({label_signature(r) for r in group}))
        gids = tuple(sorted({r.group_id for r in group}))
        norm_dups.append(
            DuplicateGroup(
                kind="normalized",
                text_key=key,
                example_ids=eids,
                group_ids=gids,
                label_signatures=labels,
                conflicting_labels=len(labels) > 1,
                cross_group=len(gids) > 1,
            )
        )

    # 3. Near-duplicate detection via inverted index over character n-grams
    ngram_sets = [char_ngrams(ntext, ngram_size) for ntext in norm_texts]
    tok_sets = [token_set(ntext) for ntext in norm_texts]
    labels_list = [label_signature(rec) for rec in ordered]

    posting: dict[str, list[int]] = defaultdict(list)
    for idx, grams in enumerate(ngram_sets):
        for gram in grams:
            posting[gram].append(idx)

    max_posting_len = max(2, int(n * max_posting_fraction))
    candidate_shared: dict[tuple[int, int], int] = defaultdict(int)
    for idxs in posting.values():
        if len(idxs) < 2 or len(idxs) > max_posting_len:
            continue
        for pos_a in range(len(idxs)):
            i = idxs[pos_a]
            for pos_b in range(pos_a + 1, len(idxs)):
                j = idxs[pos_b]
                candidate_shared[(i, j)] += 1

    # Lower bound pruning: |A ∩ B| >= thr * min(|A|, |B|) before computing full Jaccard.
    same_group_near_count = 0
    contrastive_pairs: list[NearDuplicatePair] = []
    review_same_label: list[NearDuplicatePair] = []
    review_conflicting: list[NearDuplicatePair] = []
    pairs_scored = 0

    for (i, j), shared_count in sorted(candidate_shared.items()):
        rec_a, rec_b = ordered[i], ordered[j]
        if (rec_a.example_id, rec_b.example_id) in exact_norm_pairs:
            continue
        min_len = min(len(ngram_sets[i]), len(ngram_sets[j]))
        # Use conservative prefilter to handle skipped ultra-common grams safely.
        if min_len > 0 and (shared_count / max(len(ngram_sets[i]), len(ngram_sets[j]))) < (
            near_dup_threshold * 0.45
        ):
            continue

        pairs_scored += 1
        c_sim = jaccard_similarity(ngram_sets[i], ngram_sets[j])
        if c_sim < near_dup_threshold:
            continue

        t_sim = jaccard_similarity(tok_sets[i], tok_sets[j])
        neg_diff = _has_negation_difference(tok_sets[i], tok_sets[j])
        same_group = rec_a.group_id == rec_b.group_id
        same_label = labels_list[i] == labels_list[j]
        same_contrast = (
            rec_a.contrast_group_id is not None
            and rec_a.contrast_group_id == rec_b.contrast_group_id
        )

        if same_group and same_label:
            same_group_near_count += 1
            continue

        if same_contrast and not same_label:
            classification = "intentional_contrastive_pair"
        elif same_label:
            classification = (
                "high_similarity_cross_group_same_label"
                if c_sim >= high_sim_threshold
                else "near_duplicate_cross_group_same_label"
            )
        else:
            classification = "near_duplicate_cross_group_conflicting_label"

        pair = NearDuplicatePair(
            example_id_a=rec_a.example_id,
            example_id_b=rec_b.example_id,
            group_id_a=rec_a.group_id,
            group_id_b=rec_b.group_id,
            label_a=labels_list[i],
            label_b=labels_list[j],
            char_jaccard=round(c_sim, 4),
            token_jaccard=round(t_sim, 4),
            negation_differs=neg_diff,
            classification=classification,
        )
        if classification == "intentional_contrastive_pair":
            contrastive_pairs.append(pair)
        elif same_label:
            review_same_label.append(pair)
        else:
            review_conflicting.append(pair)

    # 4. Template skeleton clusters
    by_skeleton: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in ordered:
        by_skeleton[template_skeleton(rec.text)].append(rec)

    template_clusters: list[TemplateCluster] = []
    for skel in sorted(by_skeleton):
        group = by_skeleton[skel]
        if len(group) < template_min_size:
            continue
        template_clusters.append(
            TemplateCluster(
                skeleton=skel,
                example_ids=tuple(r.example_id for r in group),
                group_ids=tuple(sorted({r.group_id for r in group})),
                label_signatures=tuple(sorted({label_signature(r) for r in group})),
            )
        )

    return DuplicateAuditReport(
        record_count=n,
        ngram_size=ngram_size,
        near_dup_threshold=near_dup_threshold,
        high_sim_threshold=high_sim_threshold,
        template_min_size=template_min_size,
        candidate_pairs_scored=pairs_scored,
        exact_duplicates=tuple(exact_dups),
        normalized_duplicates=tuple(norm_dups),
        near_duplicate_same_group_count=same_group_near_count,
        intentional_contrastive_pairs=tuple(contrastive_pairs),
        review_cross_group_same_label=tuple(review_same_label),
        review_cross_group_conflicting_label=tuple(review_conflicting),
        template_clusters=tuple(template_clusters),
    )


def build_group_components(
    records: Sequence[DatasetRecord],
    *,
    include_contrast_groups: bool = True,
    include_parent_lineage: bool = True,
    include_template_families: bool = False,
    extra_pair_links: Sequence[tuple[str, str]] | None = None,
) -> dict[str, str]:
    """Build deterministic connected-component IDs via union-find.

    Any records sharing a ``group_id``, ``contrast_group_id`` (when enabled),
    ``parent_example_id`` lineage link (when enabled), ``template_family_id``
    (when enabled), or confirmed paraphrase/near-duplicate pair in
    ``extra_pair_links`` are assigned to the exact same atomic component ID so
    splitting never breaks related families.

    Returns a mapping ``{example_id: component_id}``.
    """
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    ordered = sorted(records, key=lambda r: r.example_id)
    by_id = {r.example_id: r for r in ordered}
    for rec in ordered:
        parent[rec.example_id] = rec.example_id

    by_group: dict[str, str] = {}
    by_contrast: dict[str, str] = {}
    by_template: dict[str, str] = {}
    for rec in ordered:
        first_g = by_group.get(rec.group_id)
        if first_g is None:
            by_group[rec.group_id] = rec.example_id
        else:
            _union(first_g, rec.example_id)

        if include_contrast_groups and rec.contrast_group_id is not None:
            first_c = by_contrast.get(rec.contrast_group_id)
            if first_c is None:
                by_contrast[rec.contrast_group_id] = rec.example_id
            else:
                _union(first_c, rec.example_id)

        if include_template_families and rec.template_family_id is not None:
            first_t = by_template.get(rec.template_family_id)
            if first_t is None:
                by_template[rec.template_family_id] = rec.example_id
            else:
                _union(first_t, rec.example_id)

        if (
            include_parent_lineage
            and rec.parent_example_id is not None
            and rec.parent_example_id in by_id
        ):
            _union(rec.parent_example_id, rec.example_id)

    if extra_pair_links:
        for id_a, id_b in extra_pair_links:
            if id_a in by_id and id_b in by_id:
                _union(id_a, id_b)

    roots: dict[str, list[str]] = defaultdict(list)
    for rec in ordered:
        roots[_find(rec.example_id)].append(rec.example_id)

    component_map: dict[str, str] = {}
    for root in sorted(roots):
        comp_id = f"cmp_{root}"
        for eid in roots[root]:
            component_map[eid] = comp_id
    return component_map


def sweep_near_duplicate_thresholds(
    records: Sequence[DatasetRecord],
    *,
    ngram_size: int = 4,
    thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.78, 0.85, 0.90),
    max_posting_fraction: float = 0.20,
) -> dict[str, object]:
    """Score inverted-index candidates ONCE and report counts across thresholds."""
    ordered = sorted(records, key=lambda r: r.example_id)
    n = len(ordered)
    min_thr = min(thresholds)
    norm_texts = [normalize_text(r.text) for r in ordered]
    ngram_sets = [char_ngrams(nt, ngram_size) for nt in norm_texts]
    labels_list = [label_signature(r) for r in ordered]

    posting: dict[str, list[int]] = defaultdict(list)
    for idx, grams in enumerate(ngram_sets):
        for g in grams:
            posting[g].append(idx)

    max_post = max(2, int(n * max_posting_fraction))
    shared_counts: dict[tuple[int, int], int] = defaultdict(int)
    for idxs in posting.values():
        if len(idxs) < 2 or len(idxs) > max_post:
            continue
        for pa in range(len(idxs)):
            i = idxs[pa]
            for pb in range(pa + 1, len(idxs)):
                shared_counts[(i, idxs[pb])] += 1

    scored: list[tuple[float, bool, bool, bool]] = []
    for (i, j), shared in shared_counts.items():
        if norm_texts[i] == norm_texts[j]:
            continue
        denom = max(len(ngram_sets[i]), len(ngram_sets[j]), 1)
        if shared / denom < min_thr * 0.45:
            continue
        sim = jaccard_similarity(ngram_sets[i], ngram_sets[j])
        if sim < min_thr:
            continue
        rec_a, rec_b = ordered[i], ordered[j]
        same_g = rec_a.group_id == rec_b.group_id
        same_l = labels_list[i] == labels_list[j]
        same_c = (
            rec_a.contrast_group_id is not None
            and rec_a.contrast_group_id == rec_b.contrast_group_id
        )
        scored.append((sim, same_g, same_l, same_c))

    rows: list[dict[str, object]] = []
    for thr in sorted(thresholds):
        same_group_same_label = 0
        contrastive = 0
        cross_same = 0
        cross_diff = 0
        for sim, same_g, same_l, same_c in scored:
            if sim < thr:
                continue
            if same_g and same_l:
                same_group_same_label += 1
            elif same_c and not same_l:
                contrastive += 1
            elif same_l:
                cross_same += 1
            else:
                cross_diff += 1
        rows.append(
            {
                "threshold": thr,
                "same_group_same_label": same_group_same_label,
                "intentional_contrastive": contrastive,
                "cross_group_same_label": cross_same,
                "cross_group_conflicting_label": cross_diff,
                "total_flagged": (same_group_same_label + contrastive + cross_same + cross_diff),
            }
        )
    return {
        "record_count": n,
        "ngram_size": ngram_size,
        "candidate_pairs_scored": len(scored),
        "thresholds": rows,
        "note": (
            "Approximate inverted-index screening with posting-cap pruning; not exhaustive "
            "all-pairs semantic similarity."
        ),
    }


def audit_catalog_overlap(
    records: Sequence[DatasetRecord],
    catalog: ToolCatalog,
    *,
    ngram_size: int = 4,
    char_threshold: float = 0.50,
    token_threshold: float = 0.60,
    id_to_split: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Audit exact normalized and near-overlap against catalog usage examples.

    Handles both ``tool.positive_examples`` (plain ``str``) and
    ``tool.negative_examples`` (``NegativeExample.text``).
    """
    cat_entries: list[tuple[str, str, str, frozenset[str], frozenset[str]]] = []
    cat_exact_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tool in catalog.tools:
        for ex in tool.positive_examples:
            n = normalize_text(ex)
            cat_exact_map[n].append((tool.tool_id, "positive"))
            cat_entries.append(
                (tool.tool_id, "positive", n, char_ngrams(n, ngram_size), token_set(n))
            )
        for nex in tool.negative_examples:
            n = normalize_text(nex.text)
            cat_exact_map[n].append((tool.tool_id, "negative"))
            cat_entries.append(
                (tool.tool_id, "negative", n, char_ngrams(n, ngram_size), token_set(n))
            )

    exact_matches: list[dict[str, object]] = []
    near_matches: list[dict[str, object]] = []
    exact_by_split: dict[str, int] = defaultdict(int)
    near_by_split: dict[str, int] = defaultdict(int)

    for rec in sorted(records, key=lambda r: r.example_id):
        rn = normalize_text(rec.text)
        split_name = id_to_split.get(rec.example_id, "unsplit") if id_to_split else "unsplit"
        if rn in cat_exact_map:
            exact_by_split[split_name] += 1
            exact_matches.append(
                {
                    "example_id": rec.example_id,
                    "split": split_name,
                    "matched_catalog_entries": [
                        {"tool_id": tid, "kind": kind} for tid, kind in cat_exact_map[rn]
                    ],
                }
            )
            continue
        rg = char_ngrams(rn, ngram_size)
        rt = token_set(rn)
        best: tuple[float, float, str, str] | None = None
        for tid, kind, _, cg, ct in cat_entries:
            c_sim = jaccard_similarity(rg, cg)
            t_sim = jaccard_similarity(rt, ct)
            if c_sim >= char_threshold or t_sim >= token_threshold:
                score = max(c_sim, t_sim)
                if best is None or score > max(best[0], best[1]):
                    best = (c_sim, t_sim, tid, kind)
        if best is not None:
            near_by_split[split_name] += 1
            near_matches.append(
                {
                    "example_id": rec.example_id,
                    "split": split_name,
                    "matched_tool_id": best[2],
                    "matched_kind": best[3],
                    "char_jaccard": round(best[0], 4),
                    "token_jaccard": round(best[1], 4),
                }
            )

    return {
        "catalog_example_count": len(cat_entries),
        "char_threshold": char_threshold,
        "token_threshold": token_threshold,
        "exact_match_count": len(exact_matches),
        "near_match_count": len(near_matches),
        "exact_by_split": dict(sorted(exact_by_split.items())),
        "near_by_split": dict(sorted(near_by_split.items())),
        "exact_matches_sample": exact_matches[:25],
        "near_matches_sample": near_matches[:25],
    }


def audit_dataset_overlap(
    reference_records: Sequence[DatasetRecord],
    target_records: Sequence[DatasetRecord],
    *,
    ngram_size: int = 4,
    near_dup_threshold: float = 0.78,
    max_posting_fraction: float = 0.25,
) -> dict[str, object]:
    """Check exact, normalized, and inverted-index near overlap between two datasets.

    Reusable for pilot-to-expanded and challenge-to-development contamination checks.
    """
    ref_exact: dict[str, list[str]] = defaultdict(list)
    ref_norm: dict[str, list[str]] = defaultdict(list)
    ref_entries: list[tuple[str, str, frozenset[str]]] = []
    posting: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(sorted(reference_records, key=lambda r: r.example_id)):
        ek = exact_text_key(rec.text)
        nk = normalize_text(rec.text)
        grams = char_ngrams(nk, ngram_size)
        ref_exact[ek].append(rec.example_id)
        ref_norm[nk].append(rec.example_id)
        ref_entries.append((rec.example_id, nk, grams))
        for g in grams:
            posting[g].append(idx)

    max_post = max(4, int(len(ref_entries) * max_posting_fraction))
    exact_hits: list[dict[str, object]] = []
    norm_hits: list[dict[str, object]] = []
    near_hits: list[dict[str, object]] = []

    for rec in sorted(target_records, key=lambda r: r.example_id):
        ek = exact_text_key(rec.text)
        if ek in ref_exact:
            exact_hits.append({"target_id": rec.example_id, "reference_ids": ref_exact[ek][:5]})
            continue
        nk = normalize_text(rec.text)
        if nk in ref_norm:
            norm_hits.append({"target_id": rec.example_id, "reference_ids": ref_norm[nk][:5]})
            continue
        grams = char_ngrams(nk, ngram_size)
        counts: dict[int, int] = defaultdict(int)
        for g in grams:
            idxs = posting.get(g)
            if idxs and len(idxs) <= max_post:
                for idx in idxs:
                    counts[idx] += 1
        best_match: tuple[float, str] | None = None
        for idx, shared in counts.items():
            ref_id, _, ref_grams = ref_entries[idx]
            if shared / max(len(grams), len(ref_grams), 1) < near_dup_threshold * 0.45:
                continue
            sim = jaccard_similarity(grams, ref_grams)
            if sim >= near_dup_threshold and (best_match is None or sim > best_match[0]):
                best_match = (sim, ref_id)
        if best_match is not None:
            near_hits.append(
                {
                    "target_id": rec.example_id,
                    "reference_id": best_match[1],
                    "char_jaccard": round(best_match[0], 4),
                }
            )

    return {
        "reference_count": len(reference_records),
        "target_count": len(target_records),
        "near_dup_threshold": near_dup_threshold,
        "exact_match_count": len(exact_hits),
        "normalized_match_count": len(norm_hits),
        "near_duplicate_count": len(near_hits),
        "exact_matches_sample": exact_hits[:25],
        "normalized_matches_sample": norm_hits[:25],
        "near_matches_sample": near_hits[:25],
    }
