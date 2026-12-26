"""Deterministic unit and integration tests for Phase 10 retrieval, ranking & dynamic catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from toolselect.catalog import ToolCatalog, ToolDefinition, load_catalog
from toolselect.cli import main as cli_main
from toolselect.ranker import (
    DESC_ONLY_FEATURE_NAMES,
    FULL_FEATURE_NAMES,
    build_ranker_estimator,
    build_training_pairs,
    build_unseen_tool_folds,
    load_ranker_artifact,
    precompute_tool_metadata,
    save_ranker_artifact,
    score_queries_with_ranker,
)
from toolselect.retrieval import (
    BM25Retriever,
    DynamicCatalogRegistry,
    KeywordToolRetriever,
    RetrievalError,
    ToolRepresentationStrategy,
    _reciprocal_rank_fusion,
    build_retrieval_index,
    build_tool_document,
    build_tool_documents,
    compute_retrieval_metrics,
    load_retrieval_index,
    save_retrieval_index,
)


def _mini_catalog() -> ToolCatalog:
    """Small deterministic 4-tool / 2-domain catalog fixture."""
    return ToolCatalog.model_validate(
        {
            "schema_version": "1.1.0",
            "catalog_id": "test-mini-catalog",
            "catalog_version": "1.0.0",
            "description": "Mini synthetic catalog for retrieval unit tests.",
            "domains": [
                {
                    "domain_id": "finance",
                    "display_name": "Finance",
                    "description": "Billing invoices and payments.",
                },
                {
                    "domain_id": "support",
                    "display_name": "Support",
                    "description": "Customer support tickets.",
                },
            ],
            "tools": [
                {
                    "tool_id": "finance.search_invoices",
                    "name": "Search Invoices",
                    "domain": "finance",
                    "version": "1.0.0",
                    "description": "Search existing customer invoices by status or vendor.",
                    "operation": "read",
                    "capabilities": [
                        "Find overdue or unpaid invoices",
                        "Filter invoices by vendor",
                    ],
                    "limitations": ["Does not create new invoices", "Does not issue refunds"],
                    "positive_examples": [
                        "Find overdue invoices for Acme Corp.",
                        "List unpaid billing statements.",
                    ],
                    "negative_examples": [
                        {
                            "text": "Create a new invoice for Acme Corp.",
                            "reason": "Creates invoice instead of searching.",
                            "better_tool_id": "finance.create_invoice",
                        },
                        {
                            "text": "Escalate support ticket TKT-100.",
                            "reason": "Support domain.",
                            "better_tool_id": "support.escalate_ticket",
                        },
                    ],
                    "confused_with": ["finance.create_invoice"],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "description": "Invoice status filter.",
                                "enum": ["paid", "overdue", "draft"],
                            }
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                    "risk_level": "low",
                    "required_permissions": ["finance:invoices:read"],
                    "confirmation_policy": "none",
                },
                {
                    "tool_id": "finance.create_invoice",
                    "name": "Create Invoice",
                    "domain": "finance",
                    "version": "1.0.0",
                    "description": "Create a brand new billing invoice for a customer.",
                    "operation": "write",
                    "capabilities": ["Generate a new draft invoice", "Attach billing amount"],
                    "limitations": ["Does not search historical invoices"],
                    "positive_examples": [
                        "Create a new invoice for Acme Corp for $500.",
                        "Generate a draft billing invoice for Beta Inc.",
                    ],
                    "negative_examples": [
                        {
                            "text": "List overdue invoices for Acme Corp.",
                            "reason": "Search action.",
                            "better_tool_id": "finance.search_invoices",
                        },
                        {
                            "text": "Close support ticket TKT-100.",
                            "reason": "Support action.",
                            "better_tool_id": "support.close_ticket",
                        },
                    ],
                    "confused_with": ["finance.search_invoices"],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "customer_name": {
                                "type": "string",
                                "description": "Customer legal name.",
                            },
                            "amount": {
                                "type": "number",
                                "description": "Total invoice amount.",
                                "minimum": 0.01,
                            },
                        },
                        "required": ["customer_name", "amount"],
                        "additionalProperties": False,
                    },
                    "risk_level": "medium",
                    "required_permissions": ["finance:invoices:write"],
                    "confirmation_policy": "optional",
                },
                {
                    "tool_id": "support.escalate_ticket",
                    "name": "Escalate Ticket",
                    "domain": "support",
                    "version": "1.0.0",
                    "description": (
                        "Escalate an open customer support ticket to engineering or security."
                    ),
                    "operation": "write",
                    "capabilities": ["Escalate urgent tickets to tier-3 queues"],
                    "limitations": ["Does not close or resolve tickets"],
                    "positive_examples": [
                        "Escalate ticket TKT-204 to security immediately.",
                        "Move urgent ticket TKT-889 to engineering queue.",
                    ],
                    "negative_examples": [
                        {
                            "text": "Close resolved ticket TKT-204.",
                            "reason": "Closes ticket instead of escalating.",
                            "better_tool_id": "support.close_ticket",
                        },
                        {
                            "text": "Search overdue invoices.",
                            "reason": "Finance domain.",
                            "better_tool_id": "finance.search_invoices",
                        },
                    ],
                    "confused_with": ["support.close_ticket"],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {"type": "string", "description": "Ticket identifier."},
                            "queue": {
                                "type": "string",
                                "description": "Escalation queue.",
                                "enum": ["engineering", "security", "billing"],
                            },
                        },
                        "required": ["ticket_id", "queue"],
                        "additionalProperties": False,
                    },
                    "risk_level": "medium",
                    "required_permissions": ["support:tickets:write"],
                    "confirmation_policy": "optional",
                },
                {
                    "tool_id": "support.close_ticket",
                    "name": "Close Ticket",
                    "domain": "support",
                    "version": "1.0.0",
                    "description": "Close a resolved customer support ticket.",
                    "operation": "write",
                    "capabilities": ["Mark resolved ticket as closed"],
                    "limitations": ["Cannot escalate tickets to security"],
                    "positive_examples": [
                        "Close support ticket TKT-500 as resolved.",
                        "Mark ticket TKT-610 closed.",
                    ],
                    "negative_examples": [
                        {
                            "text": "Escalate ticket TKT-500 to security.",
                            "reason": "Escalation.",
                            "better_tool_id": "support.escalate_ticket",
                        },
                        {
                            "text": "Create invoice for $100.",
                            "reason": "Finance action.",
                            "better_tool_id": "finance.create_invoice",
                        },
                    ],
                    "confused_with": ["support.escalate_ticket"],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {"type": "string", "description": "Ticket identifier."}
                        },
                        "required": ["ticket_id"],
                        "additionalProperties": False,
                    },
                    "risk_level": "low",
                    "required_permissions": ["support:tickets:write"],
                    "confirmation_policy": "none",
                },
            ],
        }
    )


def _new_synthetic_tool() -> dict[str, Any]:
    return {
        "tool_id": "finance.export_ledger_csv",
        "name": "Export Ledger CSV",
        "domain": "finance",
        "version": "1.0.0",
        "description": (
            "Export general ledger accounting entries into a downloadable CSV spreadsheet."
        ),
        "operation": "read",
        "capabilities": ["Export ledger entries as CSV"],
        "limitations": ["Read-only export; does not create invoices"],
        "positive_examples": [
            "Export general ledger entries as CSV.",
            "Download accounting ledger CSV for Q1.",
        ],
        "negative_examples": [
            {
                "text": "Create a new invoice.",
                "reason": "Invoice creation.",
                "better_tool_id": "finance.create_invoice",
            },
            {
                "text": "Close ticket TKT-100.",
                "reason": "Support action.",
                "better_tool_id": "support.close_ticket",
            },
        ],
        "confused_with": ["finance.search_invoices"],
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Start date.", "format": "date"}
            },
            "required": ["start_date"],
            "additionalProperties": False,
        },
        "risk_level": "low",
        "required_permissions": ["finance:ledger:read"],
        "confirmation_policy": "none",
        "availability": "active",
    }


def _unit_embeddings(n: int, dim: int = 8, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def test_tool_representation_strategies_progressive_content() -> None:
    cat = _mini_catalog()
    tool = cat.get_tool("finance.search_invoices")
    d_min = build_tool_document(tool, ToolRepresentationStrategy.ID_NAME_DESC)
    d_core = build_tool_document(tool, ToolRepresentationStrategy.STRUCTURED_CORE)
    d_full = build_tool_document(tool, ToolRepresentationStrategy.FULL_CATALOG)
    d_ex = build_tool_document(tool, ToolRepresentationStrategy.FULL_WITH_EXAMPLES)

    assert len(d_min) < len(d_core) < len(d_full) < len(d_ex)
    assert "overdue" in d_core.lower()
    assert "Distinct from:" in d_full
    assert "Example requests:" not in d_full
    assert "Example requests:" in d_ex


def test_bm25_and_keyword_retrieval_and_deterministic_tie_breaking() -> None:
    cat = _mini_catalog()
    tids, docs = build_tool_documents(cat, "full_catalog")
    bm25 = BM25Retriever().fit(tids, docs)
    top_inv = bm25.search("find overdue invoices for vendor", top_k=2)
    assert top_inv[0][0] == "finance.search_invoices"

    kw = KeywordToolRetriever(cat)
    assert kw.search("escalate ticket security", top_k=1)[0][0] == "support.escalate_ticket"

    # Empty query yields zero scores and deterministic tool_id tie-break order
    tied = bm25.search("zzz_no_match_token", top_k=4)
    assert [tid for tid, _ in tied] == sorted(tids)
    assert all(sc == 0.0 for _, sc in tied)


def test_rrf_fusion_prefers_consensus_candidate() -> None:
    tids = ["a.one", "b.two", "c.three"]
    r1 = [("b.two", 1.0), ("a.one", 0.5), ("c.three", 0.1)]
    r2 = [("b.two", 0.9), ("c.three", 0.4), ("a.one", 0.2)]
    fused = _reciprocal_rank_fusion([r1, r2], tids, k=60)
    assert tids[int(np.argmax(fused))] == "b.two"


def test_retrieval_index_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    cat = _mini_catalog()
    embs = _unit_embeddings(len(cat.tools), dim=8, seed=11)
    idx = build_retrieval_index(
        cat,
        strategy="full_catalog",
        tool_embeddings=embs,
        encoder_spec_hash="a" * 64,
        encoder_model_id="test-encoder",
        encoder_revision="0" * 40,
    )
    out = tmp_path / "idx"
    save_retrieval_index(idx, out)
    loaded = load_retrieval_index(
        out,
        expected_catalog_hash=cat.content_hash(),
        expected_encoder_spec_hash="a" * 64,
        expected_strategy="full_catalog",
    )
    assert loaded.tool_ids == idx.tool_ids
    assert np.allclose(loaded.tool_embeddings, idx.tool_embeddings)  # type: ignore[arg-type]

    # Wrong catalog hash must fail loudly
    with pytest.raises(RetrievalError, match="Catalog hash mismatch"):
        load_retrieval_index(out, expected_catalog_hash="f" * 64)

    # Tampered component file must fail checksum check
    (out / "bm25.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RetrievalError, match="Checksum mismatch"):
        load_retrieval_index(out)


def test_retrieval_metrics_exact_values() -> None:
    tids = ["t1", "t2", "t3"]
    scores = np.array(
        [
            [0.9, 0.2, 0.1],  # target t1 -> rank 1
            [0.8, 0.7, 0.1],  # target t2 -> rank 2
        ],
        dtype=np.float32,
    )
    metrics = compute_retrieval_metrics(scores, tids, ["t1", "t2"], ks=(1, 3))
    ov = metrics["overall"]
    assert ov["n"] == 2
    assert ov["recall_at_1"] == 0.5
    assert ov["recall_at_3"] == 1.0
    assert ov["failure_rate_at_1"] == 0.5
    assert ov["mrr"] == pytest.approx(0.75)
    assert ov["top1_accuracy"] == 0.5


def test_ranker_training_unseen_tool_isolation_and_serialization(tmp_path: Path) -> None:
    cat = _mini_catalog()
    embs = _unit_embeddings(len(cat.tools), dim=8, seed=21)
    idx = build_retrieval_index(cat, strategy="full_catalog", tool_embeddings=embs)
    meta = precompute_tool_metadata(cat, idx.tool_ids)

    queries = [
        "list overdue invoices",
        "create a new draft invoice for acme",
        "escalate ticket to security queue",
        "close resolved support ticket",
    ]
    targets = [
        "finance.search_invoices",
        "finance.create_invoice",
        "support.escalate_ticket",
        "support.close_ticket",
    ]
    groups = ["g1", "g2", "g3", "g4"]
    q_embs = _unit_embeddings(len(queries), dim=8, seed=22)

    bm25_m = idx.score_batch("bm25", queries=queries)
    tw_m = idx.score_batch("tfidf_word", queries=queries)
    tc_m = idx.score_batch("tfidf_char", queries=queries)
    de_m = idx.score_batch("minilm_dense", queries=queries, query_embeddings=q_embs)
    rrf_m = idx.score_batch("rrf_lexical_semantic", queries=queries, query_embeddings=q_embs)

    # Hold out support.close_ticket completely
    held_out = {"support.close_ticket"}
    allowed = set(idx.tool_ids) - held_out
    x, y, _g, keys = build_training_pairs(
        queries=queries,
        target_tools=targets,
        groups=groups,
        index=idx,
        tool_meta=meta,
        bm25_mat=bm25_m,
        tfidf_word_mat=tw_m,
        tfidf_char_mat=tc_m,
        minilm_mat=de_m,
        rrf_mat=rrf_m,
        allowed_tool_ids=allowed,
        max_hard_negatives=2,
        include_clf_features=False,
    )
    assert x.shape[1] == len(DESC_ONLY_FEATURE_NAMES)
    assert not any(tid in held_out for tid, _kind in keys)
    assert len(FULL_FEATURE_NAMES) == len(DESC_ONLY_FEATURE_NAMES) + 3

    est = build_ranker_estimator("rank_lr", seed=42)
    est.fit(x, y)
    sc = score_queries_with_ranker(
        estimator=est,
        queries=queries,
        index=idx,
        tool_meta=meta,
        bm25_mat=bm25_m,
        tfidf_word_mat=tw_m,
        tfidf_char_mat=tc_m,
        minilm_mat=de_m,
        rrf_mat=rrf_m,
        candidate_k=None,
        include_clf_features=False,
    )
    assert sc.shape == (len(queries), len(idx.tool_ids))
    assert np.all(np.isfinite(sc))

    rdir = tmp_path / "ranker"
    save_ranker_artifact(
        est,
        rdir,
        ranker_name="rank_lr_desc_only",
        family="rank_lr",
        feature_names=DESC_ONLY_FEATURE_NAMES,
        include_clf_features=False,
        representation_strategy="full_catalog",
        catalog_hash=cat.content_hash(),
        dataset_hash="b" * 64,
        encoder_spec_hash=None,
        seed=42,
        training_summary={"n_train_pairs": int(x.shape[0])},
    )
    loaded_est, loaded_meta = load_ranker_artifact(
        rdir,
        expected_catalog_hash=cat.content_hash(),
        expected_strategy="full_catalog",
    )
    assert loaded_meta["scores_are_probabilities"] is False
    assert loaded_meta["execution_authorized"] is False
    assert loaded_est is not None

    with pytest.raises(RetrievalError, match="Catalog hash mismatch"):
        load_ranker_artifact(rdir, expected_catalog_hash="c" * 64)


def test_dynamic_catalog_overlay_add_update_disable_remove_and_incremental(tmp_path: Path) -> None:
    base_cat = _mini_catalog()
    base_hash = base_cat.content_hash()
    base_embs = _unit_embeddings(len(base_cat.tools), dim=8, seed=31)
    base_idx = build_retrieval_index(base_cat, strategy="full_catalog", tool_embeddings=base_embs)

    reg = DynamicCatalogRegistry(base_cat)
    new_td = ToolDefinition.model_validate(_new_synthetic_tool())
    reg.register_tool(new_td)
    reg.update_tool(
        "finance.search_invoices",
        {"description": "Search and filter historical customer invoices and statements."},
    )
    reg.disable_tool("support.close_ticket", reason="maintenance")

    # Unknown tool ID must fail explicitly
    with pytest.raises(RetrievalError, match="Unknown tool_id"):
        reg.disable_tool("finance.nonexistent_tool")

    # Incremental update encodes ONLY newly added + modified tools (2 of 4)
    new_vec_map = {"csv": _unit_embeddings(1, dim=8, seed=99)[0]}

    def _fake_encode(docs: list[str]) -> np.ndarray:
        return np.vstack(
            [
                new_vec_map["csv"]
                if "ledger" in d.lower()
                else _unit_embeddings(1, dim=8, seed=44)[0]
                for d in docs
            ]
        )

    upd_idx, stats = reg.incremental_update_index(base_idx, encode_fn=_fake_encode)
    assert base_cat.content_hash() == base_hash  # base untouched
    assert stats["execution_authorized"] is False
    assert stats["reused_embeddings"] == 2
    assert set(stats["newly_encoded_tools"]) == {
        "finance.export_ledger_csv",
        "finance.search_invoices",
    }
    assert "finance.export_ledger_csv" in upd_idx.tool_ids
    assert "support.close_ticket" not in upd_idx.tool_ids

    # Newly added tool should be retrieved cleanly by BM25 without retraining any classifier
    top_new = upd_idx.search("bm25", query="export general ledger CSV", top_k=1)
    assert top_new[0]["tool_id"] == "finance.export_ledger_csv"
    assert top_new[0]["is_probability"] is False
    assert top_new[0]["execution_authorized"] is False

    # Overlay save/load + remove_tool
    ov_path = tmp_path / "overlay.json"
    reg.save_overlay(ov_path)
    reloaded = DynamicCatalogRegistry.load_overlay(base_cat, ov_path)
    reloaded.remove_tool("finance.export_ledger_csv")
    mat = reloaded.materialize_catalog()
    assert mat.find_tool("finance.export_ledger_csv") is None


def test_unseen_tool_folds_cover_all_30_tools_disjointly() -> None:
    cat = load_catalog("catalog/tools_v2.json")
    folds = build_unseen_tool_folds(cat, n_folds=5, seed=42)
    assert len(folds) == 5
    all_seen = [tid for f in folds for tid in f]
    assert len(all_seen) == 30
    assert len(set(all_seen)) == 30
    for f in folds:
        assert len(f) == 6
        domains = {tid.split(".")[0] for tid in f}
        assert len(domains) == 6


def test_cli_retrieval_lexical_only_build_inspect_and_error_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx_dir = tmp_path / "lex_idx"
    rc = cli_main(
        [
            "retrieval-build-index",
            "--catalog",
            "catalog/tools_v2.json",
            "--out-dir",
            str(idx_dir),
            "--lexical-only",
            "--json",
        ]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["tool_count"] == 30
    assert manifest["has_embeddings"] is False
    assert manifest["execution_authorized"] is False

    rc_insp = cli_main(["retrieval-inspect-index", "--index-dir", str(idx_dir), "--json"])
    assert rc_insp == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["tool_count"] == 30

    rc_srch = cli_main(
        [
            "retrieval-search",
            "--index-dir",
            str(idx_dir),
            "--text",
            "find overdue invoices",
            "--method",
            "bm25",
            "--top-k",
            "3",
            "--json",
        ]
    )
    assert rc_srch == 0
    srch = json.loads(capsys.readouterr().out)
    assert len(srch["candidates"]) == 3
    assert srch["scores_are_probabilities"] is False
    assert srch["execution_authorized"] is False

    # Missing index directory must fail cleanly
    rc_bad = cli_main(["retrieval-inspect-index", "--index-dir", str(tmp_path / "missing")])
    assert rc_bad == 1
