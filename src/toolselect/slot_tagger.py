"""Weakly-supervised CPU-only trainable token-level BIO slot tagger (Phase 11).

Design rationale:
- Frozen ``dataset-v1.3-draft`` has only 354 ``train`` records with non-empty
  ``expected_arguments`` (and zero gold character-span annotations). That data
  regime cannot credibly support a large neural sequence labeler (e.g., BiLSTM-CRF
  or fine-tuned transformer token classifier) on an 8 GiB CPU-only laptop.
- Instead, we build a defensible **weakly-supervised BIO slot tagger** using
  ``DictVectorizer`` + regularized ``LogisticRegression`` over rich lexical,
  orthographic, context-window, and tool-ID features.
- Weak spans are derived strictly from exact or case-insensitive substring
  alignments inside ``train`` records. ``null`` markers, unaligned paraphrases,
  composite structures, and overlapping spans are explicitly excluded and counted
  in the training metadata.
- Learned slot predictions pass through the SAME strict normalizer and schema
  validator (``validation.py``) and never set ``execution_authorized=True``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from toolselect.catalog import ToolDefinition
from toolselect.dataset import DatasetRecord
from toolselect.extraction import (
    ArgumentStatus,
    ExtractionResult,
    FieldEvidence,
    _generate_clarification_questions,
    _normalize_number_str,
    _parse_explicit_date,
)
from toolselect.validation import schema_to_dict, validate_arguments_against_schema

SLOT_TAGGER_SCHEMA_VERSION: Final[str] = "1.0.0"
TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"|#[A-Za-z][A-Za-z0-9_\-]*"
    r"|\b(?:ORD|INV|PAY|DOC|TSK|TKT|SKU|SPR|WH)-[A-Za-z0-9\-]+\b"
    r"|\b(?:cust|user)_\d+\b"
    r"|\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+\-]\d{2}:\d{2}))?"
    r"|\d+(?:,\d{3})*(?:\.\d+)?"
    r"|[A-Za-z0-9_]+"
    r"|[^\s]"
)


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Return list of (token, char_start, char_end)."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


def _word_shape(tok: str) -> str:
    chars: list[str] = []
    for ch in tok:
        if ch.isupper():
            chars.append("X")
        elif ch.islower():
            chars.append("x")
        elif ch.isdigit():
            chars.append("d")
        else:
            chars.append(ch)
    # Collapse consecutive identical shape characters beyond 3
    collapsed: list[str] = []
    for ch in chars:
        if len(collapsed) >= 3 and collapsed[-1] == ch and collapsed[-2] == ch:
            continue
        collapsed.append(ch)
    return "".join(collapsed[:16])


def _token_features(
    tokens: Sequence[tuple[str, int, int]],
    idx: int,
    tool_id: str,
) -> dict[str, Any]:
    tok = tokens[idx][0]
    low = tok.lower()
    domain = tool_id.split(".", 1)[0] if "." in tool_id else tool_id
    feats: dict[str, Any] = {
        "tool_id": tool_id,
        "domain": domain,
        "tok_lower": low,
        "shape": _word_shape(tok),
        "is_upper": tok.isupper(),
        "is_title": tok.istitle(),
        "is_digit": tok.isdigit(),
        "has_digit": any(c.isdigit() for c in tok),
        "has_at": "@" in tok,
        "has_hash": tok.startswith("#"),
        "has_dash": "-" in tok,
        "prefix3": low[:3],
        "suffix3": low[-3:],
        "tok_len": min(len(tok), 24),
        "is_id_prefix": bool(
            re.match(r"^(?:ord|inv|pay|doc|tsk|tkt|sku|spr|wh|cust|user)[_\-]", low)
        ),
        "is_currency_tok": low in {"usd", "eur", "gbp", "inr", "cad", "$", "€", "£", "₹"},
        "is_iso_date": bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok)),
        "pos_bucket": min(idx // 3, 6),
    }
    if idx > 0:
        ptok = tokens[idx - 1][0].lower()
        feats["prev1"] = ptok
        feats["prev1_shape"] = _word_shape(tokens[idx - 1][0])
    else:
        feats["BOS"] = True
    if idx > 1:
        feats["prev2"] = tokens[idx - 2][0].lower()
    if idx + 1 < len(tokens):
        ntok = tokens[idx + 1][0].lower()
        feats["next1"] = ntok
        feats["next1_shape"] = _word_shape(tokens[idx + 1][0])
    else:
        feats["EOS"] = True
    return feats


def _align_value_to_span(text: str, value: Any) -> tuple[int, int] | None:
    """Conservatively align a single scalar annotation value to a unique character span."""
    if value is None or isinstance(value, (bool, dict)):
        return None
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], str):
            val_str = value[0].strip()
        else:
            return None
    else:
        val_str = str(value).strip()
    if len(val_str) < 2:
        return None

    idx = text.find(val_str)
    if idx != -1:
        return idx, idx + len(val_str)
    low_idx = text.lower().find(val_str.lower())
    if low_idx != -1:
        return low_idx, low_idx + len(val_str)
    return None


def build_weak_bio_dataset(
    records: Sequence[DatasetRecord],
) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, int]]:
    """Derive weakly-supervised BIO token examples from authorized records."""
    features: list[dict[str, Any]] = []
    labels: list[str] = []
    groups: list[str] = []
    stats: Counter[str] = Counter()

    for rec in records:
        if not rec.target_tool or not rec.expected_arguments:
            stats["records_skipped_no_args"] += 1
            continue
        tokens = tokenize_with_offsets(rec.text)
        if not tokens:
            stats["records_skipped_empty_tokens"] += 1
            continue
        tags = ["O"] * len(tokens)
        aligned_any = False
        occupied: list[tuple[int, int]] = []

        # Longest values first to reduce overlap conflicts
        items = sorted(
            rec.expected_arguments.items(),
            key=lambda kv: len(str(kv[1])) if kv[1] is not None else 0,
            reverse=True,
        )
        for field_name, val in items:
            if val is None:
                stats["pairs_excluded_null"] += 1
                continue
            if isinstance(val, (bool, dict)):
                stats["pairs_excluded_non_span_type"] += 1
                continue
            if isinstance(val, list) and len(val) != 1:
                stats["pairs_excluded_multi_item_list"] += 1
                continue
            span = _align_value_to_span(rec.text, val)
            if span is None:
                stats["pairs_excluded_unaligned"] += 1
                continue
            s, e = span
            if any(not (e <= us or s >= ue) for us, ue in occupied):
                stats["pairs_excluded_overlap"] += 1
                continue
            covered = [i for i, (_, ts, te) in enumerate(tokens) if ts < e and te > s]
            if not covered:
                stats["pairs_excluded_no_token_hit"] += 1
                continue
            for pos, tok_i in enumerate(covered):
                tags[tok_i] = f"B-{field_name}" if pos == 0 else f"I-{field_name}"
            occupied.append((s, e))
            stats["pairs_aligned"] += 1
            aligned_any = True

        if not aligned_any:
            stats["records_skipped_zero_aligned"] += 1
            continue

        stats["records_used"] += 1
        grp = rec.template_family_id or rec.group_id
        for idx in range(len(tokens)):
            features.append(_token_features(tokens, idx, rec.target_tool))
            labels.append(tags[idx])
            groups.append(grp)
        stats["total_tokens"] += len(tokens)
        stats["entity_tokens"] += sum(1 for t in tags if t != "O")

    return features, labels, groups, dict(stats)


class WeakSlotTagger:
    """Lightweight CPU-only LogisticRegression BIO slot tagger."""

    def __init__(
        self, vectorizer: DictVectorizer, clf: LogisticRegression, metadata: dict[str, Any]
    ):
        self.vectorizer = vectorizer
        self.clf = clf
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        train_records: Sequence[DatasetRecord],
        *,
        c: float = 2.0,
        n_cv_folds: int = 5,
        seed: int = 42,
    ) -> WeakSlotTagger:
        t0 = time.perf_counter()
        feats, labels, groups, align_stats = build_weak_bio_dataset(train_records)
        if not feats or len(set(labels)) < 2:
            raise RuntimeError("Insufficient weakly-aligned BIO examples to train slot tagger.")

        # 5-fold template-aware group CV (token-level entity micro F1)
        unique_groups = sorted(set(groups))
        rng = random.Random(seed)
        shuffled_groups = list(unique_groups)
        rng.shuffle(shuffled_groups)
        k_folds = max(2, min(n_cv_folds, len(shuffled_groups)))
        fold_map = {grp: i % k_folds for i, grp in enumerate(shuffled_groups)}
        cv_micro_f1s: list[float] = []
        cv_entity_acc: list[float] = []

        vec_all = DictVectorizer(sparse=True)
        x_all = vec_all.fit_transform(feats)
        y_all = np.asarray(labels)
        g_folds = np.asarray([fold_map[g] for g in groups])

        for f_idx in sorted(set(fold_map.values())):
            va_mask = g_folds == f_idx
            tr_mask = ~va_mask
            if tr_mask.sum() == 0 or va_mask.sum() == 0:
                continue
            y_tr = y_all[tr_mask]
            if len(set(y_tr)) < 2:
                continue
            clf_f = LogisticRegression(
                C=c,
                max_iter=600,
                random_state=seed,
                class_weight="balanced",
            )
            clf_f.fit(x_all[tr_mask], y_tr)
            preds = clf_f.predict(x_all[va_mask])
            y_va = y_all[va_mask]
            entity_labels = sorted({lbl for lbl in y_va if lbl != "O"})
            if entity_labels:
                cv_micro_f1s.append(
                    float(
                        f1_score(
                            y_va, preds, labels=entity_labels, average="micro", zero_division=0
                        )
                    )
                )
                ent_mask = y_va != "O"
                cv_entity_acc.append(float((preds[ent_mask] == y_va[ent_mask]).mean()))

        clf_final = LogisticRegression(
            C=c,
            max_iter=600,
            random_state=seed,
            class_weight="balanced",
        )
        clf_final.fit(x_all, y_all)
        fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = {
            "schema_version": SLOT_TAGGER_SCHEMA_VERSION,
            "model_family": "weak_bio_logreg",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "hyperparams": {
                "C": c,
                "n_cv_folds": n_cv_folds,
                "seed": seed,
                "class_weight": "balanced",
            },
            "n_classes": len(clf_final.classes_),
            "n_features": int(x_all.shape[1]),
            "alignment_stats": align_stats,
            "cv_entity_micro_f1_mean": round(float(np.mean(cv_micro_f1s)), 4)
            if cv_micro_f1s
            else None,
            "cv_entity_micro_f1_std": round(float(np.std(cv_micro_f1s)), 4)
            if cv_micro_f1s
            else None,
            "cv_entity_token_acc_mean": round(float(np.mean(cv_entity_acc)), 4)
            if cv_entity_acc
            else None,
            "fit_ms": fit_ms,
            "execution_authorized": False,
        }
        return cls(vectorizer=vec_all, clf=clf_final, metadata=metadata)

    def predict_bio(
        self,
        text: str,
        tool_id: str,
    ) -> list[tuple[str, str, float, int, int]]:
        """Return list of (token, bio_tag, prob, char_start, char_end)."""
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return []
        feats = [_token_features(tokens, i, tool_id) for i in range(len(tokens))]
        x = self.vectorizer.transform(feats)
        probs = self.clf.predict_proba(x)
        classes = self.clf.classes_
        out: list[tuple[str, str, float, int, int]] = []
        for i, (tok, s, e) in enumerate(tokens):
            best = int(np.argmax(probs[i]))
            out.append((tok, str(classes[best]), float(probs[i, best]), s, e))
        return out

    def extract(
        self,
        text: str,
        tool: ToolDefinition,
    ) -> ExtractionResult:
        """Predict BIO spans, keep only schema-valid field names, normalize & validate."""
        props: dict[str, Any] = schema_to_dict(tool).get("properties", {})
        bio = self.predict_bio(text, tool.tool_id)

        spans: list[tuple[str, int, int, float]] = []
        cur_field: str | None = None
        cur_start = 0
        cur_end = 0
        cur_probs: list[float] = []

        def _flush() -> None:
            nonlocal cur_field, cur_probs
            if cur_field is not None:
                spans.append((cur_field, cur_start, cur_end, float(np.mean(cur_probs))))
            cur_field = None
            cur_probs = []

        for _tok, tag, prob, s, e in bio:
            if tag.startswith("B-"):
                _flush()
                cur_field = tag[2:]
                cur_start = s
                cur_end = e
                cur_probs = [prob]
            elif tag.startswith("I-") and cur_field == tag[2:]:
                cur_end = e
                cur_probs.append(prob)
            else:
                _flush()
        _flush()

        raw_args: dict[str, Any] = {}
        norm_args: dict[str, Any] = {}
        evidence: list[FieldEvidence] = []

        for fname, s, e, conf in spans:
            if fname not in props:
                # Never emit unsupported fields not present in the target tool schema
                continue
            if fname in norm_args:
                continue
            src = text[s:e].strip()
            pschema = props[fname]
            ptype = pschema.get("type")
            norm_val: Any = src
            if ptype == "integer":
                try:
                    norm_val = int(_normalize_number_str(src))
                except ValueError:
                    norm_val = src
            elif ptype == "number":
                try:
                    norm_val = round(_normalize_number_str(src), 2)
                except ValueError:
                    norm_val = src
            elif ptype == "string" and pschema.get("format") == "date":
                parsed_d = _parse_explicit_date(src)
                if parsed_d:
                    norm_val = parsed_d[0][3]
            elif ptype == "string" and fname in {
                "order_id",
                "sku",
                "invoice_id",
                "payment_id",
                "document_id",
                "task_id",
                "ticket_id",
                "reference_id",
                "warehouse_id",
                "sprint_id",
            }:
                norm_val = src.upper().lstrip("#")
            elif ptype == "string" and "enum" in pschema:
                low_src = src.lower().replace(" ", "_").replace("-", "_")
                if low_src in pschema["enum"]:
                    norm_val = low_src
                elif src.upper() in pschema["enum"]:
                    norm_val = src.upper()
            elif ptype == "array" and fname in {"to", "cc"}:
                norm_val = [src]

            raw_args[fname] = src
            norm_args[fname] = norm_val
            evidence.append(
                FieldEvidence(
                    field_name=fname,
                    source_text=src,
                    char_start=s,
                    char_end=e,
                    original_value=src,
                    normalized_value=norm_val,
                    method="weak_bio_logreg",
                    confidence=round(conf, 3),
                )
            )

        validation = validate_arguments_against_schema(tool, norm_args)
        if validation.missing_required or validation.missing_any_of:
            status = ArgumentStatus.MISSING_ARGUMENTS
        elif not validation.is_valid:
            status = ArgumentStatus.INVALID_ARGUMENTS
        else:
            status = ArgumentStatus.COMPLETE

        questions = _generate_clarification_questions(
            tool=tool,
            missing_fields=validation.missing_required,
            missing_any_of=validation.missing_any_of,
            conflicts=[],
            unresolved_relative_dates=[],
            validation=validation,
        )
        return ExtractionResult(
            tool_id=tool.tool_id,
            extraction_method="weak_bio_logreg",
            status=status,
            raw_arguments=raw_args,
            normalized_arguments=norm_args,
            evidence=evidence,
            missing_fields=validation.missing_required,
            missing_any_of=validation.missing_any_of,
            clarification_questions=questions,
            validation=validation,
            execution_authorized=False,
        )

    def save(self, out_dir: str | Path) -> dict[str, Any]:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        model_path = target / "slot_tagger.joblib"
        joblib.dump({"vectorizer": self.vectorizer, "clf": self.clf}, model_path)
        sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        meta = dict(self.metadata)
        meta["model_sha256"] = sha
        meta["model_bytes"] = int(model_path.stat().st_size)
        meta_path = target / "slot_tagger.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return meta

    @classmethod
    def load(cls, model_dir: str | Path) -> WeakSlotTagger:
        target = Path(model_dir)
        meta_path = target / "slot_tagger.json"
        model_path = target / "slot_tagger.joblib"
        if not meta_path.is_file() or not model_path.is_file():
            raise RuntimeError(f"Slot tagger artifact incomplete in {target}.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if meta.get("model_sha256") != actual_sha:
            raise RuntimeError(
                f"Slot tagger SHA-256 mismatch in {target}: "
                f"expected {meta.get('model_sha256')}, got {actual_sha}."
            )
        payload = joblib.load(model_path)
        return cls(vectorizer=payload["vectorizer"], clf=payload["clf"], metadata=meta)
