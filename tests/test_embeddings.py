"""Unit and integration tests for Phase 6 frozen embeddings and feature cache.

Default `pytest` runs only fast, deterministic fixture/mock tests.
Real pretrained MiniLM integration tests are marked ``embeddings_model`` and run
explicitly via: ``uv run pytest -m embeddings_model``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from toolselect.catalog import load_catalog
from toolselect.cli import main
from toolselect.dataset import (
    DatasetRecord,
    LabelType,
    ProvenanceSource,
    RoutingDecision,
    compute_dataset_hash,
)
from toolselect.embeddings import (
    DEFAULT_EMBEDDING_CONFIG_PATH,
    DEFAULT_MINILM_REVISION,
    EmbeddingConfig,
    EncoderError,
    FrozenMiniLMEncoder,
    compute_illustrative_similarity_checks,
    l2_normalize_embeddings,
    load_embedding_config,
    mean_pool_embeddings,
    validate_embedding_matrix,
)
from toolselect.feature_cache import (
    EMBEDDINGS_FILENAME,
    EXAMPLE_IDS_FILENAME,
    MANIFEST_FILENAME,
    FeatureCacheError,
    extract_and_cache_split_embeddings,
    load_cached_embeddings,
    validate_feature_cache,
)
from toolselect.splits import SplitManifest

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_V2 = load_catalog(REPO_ROOT / "catalog" / "tools_v2.json")


@dataclass
class _FakeEncoding:
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class _FakeTokenizer:
    """Deterministic lightweight tokenizer double for unit tests."""

    def __init__(self, max_len: int = 16) -> None:
        self.max_len = max_len
        self.last_texts: list[str] = []

    def get_vocab_size(self) -> int:
        return 100

    def no_truncation(self) -> None:
        pass

    def no_padding(self) -> None:
        pass

    def enable_truncation(self, max_length: int) -> None:
        self.max_len = max_length

    def enable_padding(self, pad_id: int = 0, pad_token: str = "[PAD]") -> None:
        _ = (pad_id, pad_token)

    def encode_batch(self, texts: list[str]) -> list[_FakeEncoding]:
        self.last_texts.extend(texts)
        encs: list[_FakeEncoding] = []
        raw_tokens = [[(ord(ch) % 90) + 1 for ch in t][: self.max_len] for t in texts]
        width = max(len(x) for x in raw_tokens)
        for toks in raw_tokens:
            pad_n = width - len(toks)
            encs.append(
                _FakeEncoding(
                    ids=toks + [0] * pad_n,
                    attention_mask=[1] * len(toks) + [0] * pad_n,
                    type_ids=[0] * width,
                )
            )
        return encs


class _FakeSession:
    """Deterministic ONNX session double mapping token IDs to 8-dim vectors."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def get_inputs(self) -> list[Any]:
        return [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
            SimpleNamespace(name="token_type_ids"),
        ]

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        ids = feed["input_ids"]
        bsz, seqlen = ids.shape
        out = np.zeros((bsz, seqlen, self.dim), dtype=np.float32)
        for d in range(self.dim):
            out[:, :, d] = np.sin((ids + 1) * (d + 1) * 0.13) + 0.25
        return [out]


def _make_record(eid: str, text: str, *, notes: str | None = None) -> DatasetRecord:
    return DatasetRecord(
        example_id=eid,
        schema_version="1.1.0",
        dataset_version="test-ds-v1",
        catalog_id=CATALOG_V2.catalog_id,
        catalog_version=CATALOG_V2.catalog_version,
        catalog_hash=CATALOG_V2.content_hash(),
        text=text,
        label_type=LabelType.SINGLE_TOOL,
        routing_decision=RoutingDecision.ROUTE,
        target_tool="finance.search_invoices",
        domain="finance",
        group_id=f"grp_{eid}",
        source=ProvenanceSource.PROGRAMMATIC_DETERMINISTIC,
        notes=notes,
    )


def _make_split_manifest(
    records: list[DatasetRecord], split_map: dict[str, list[str]]
) -> SplitManifest:
    ratios = {k: len(v) / len(records) for k, v in split_map.items()}
    by_id = {r.example_id: r for r in records}
    return SplitManifest(
        dataset_version="test-ds-v1",
        dataset_hash=compute_dataset_hash(records),
        catalog_id=CATALOG_V2.catalog_id,
        catalog_version=CATALOG_V2.catalog_version,
        catalog_hash=CATALOG_V2.content_hash(),
        algorithm="unit_test",
        seed=42,
        target_ratios=ratios,
        split_example_ids={k: tuple(sorted(v)) for k, v in split_map.items()},
        split_group_ids={
            k: tuple(sorted({by_id[eid].group_id for eid in v})) for k, v in split_map.items()
        },
        summary={},
    )


def test_embedding_config_load_and_spec_hash() -> None:
    cfg = load_embedding_config(REPO_ROOT / DEFAULT_EMBEDDING_CONFIG_PATH)
    assert cfg.model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.revision == DEFAULT_MINILM_REVISION
    assert cfg.embedding_dim == 384
    assert cfg.max_seq_length == 256
    assert cfg.pooling == "mean"
    assert cfg.normalize_embeddings is True

    # Runtime-only knobs do NOT change semantic spec_hash
    cfg_bs16 = cfg.model_copy(update={"batch_size": 16, "num_threads": 4})
    assert cfg_bs16.spec_hash() == cfg.spec_hash()

    # Semantic knobs DO change spec_hash (invalidates stale caches)
    cfg_len128 = cfg.model_copy(update={"max_seq_length": 128})
    cfg_unnorm = cfg.model_copy(update={"normalize_embeddings": False})
    assert cfg_len128.spec_hash() != cfg.spec_hash()
    assert cfg_unnorm.spec_hash() != cfg.spec_hash()


def test_embedding_config_rejects_unpinned_revision() -> None:
    with pytest.raises(ValueError, match="40-character"):
        EmbeddingConfig(revision="main")


def test_mean_pooling_masks_padding_accurately() -> None:
    tokens = np.array(
        [
            [[2.0, 4.0], [6.0, 8.0], [100.0, -100.0]],
            [[1.0, 3.0], [5.0, 7.0], [9.0, 11.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.int64)
    pooled = mean_pool_embeddings(tokens, mask)
    assert pooled.dtype == np.float32
    np.testing.assert_allclose(pooled[0], [4.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(pooled[1], [5.0, 7.0], rtol=1e-6)


def test_l2_normalize_handles_unit_and_zero_vectors() -> None:
    arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize_embeddings(arr)
    assert normed.dtype == np.float32
    np.testing.assert_allclose(normed[0], [0.6, 0.8], rtol=1e-6)
    np.testing.assert_allclose(normed[1], [0.0, 0.0], atol=1e-6)


def test_validate_embedding_matrix_catches_bad_outputs() -> None:
    good = l2_normalize_embeddings(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    stats = validate_embedding_matrix(good, expected_dim=4, normalized=True)
    assert stats["shape"] == [1, 4]
    assert stats["zero_vector_count"] == 0

    with pytest.raises(EncoderError, match="float32"):
        validate_embedding_matrix(good.astype(np.float64), expected_dim=4, normalized=True)
    with pytest.raises(EncoderError, match="dimension mismatch"):
        validate_embedding_matrix(good, expected_dim=8, normalized=True)
    with pytest.raises(EncoderError, match="non-finite"):
        bad = good.copy()
        bad[0, 0] = np.nan
        validate_embedding_matrix(bad, expected_dim=4, normalized=True)
    with pytest.raises(EncoderError, match="zero vector"):
        validate_embedding_matrix(
            np.zeros((1, 4), dtype=np.float32), expected_dim=4, normalized=False
        )
    with pytest.raises(EncoderError, match="unit L2 norm"):
        validate_embedding_matrix(
            np.ones((1, 4), dtype=np.float32), expected_dim=4, normalized=True
        )


def test_encoder_hygiene_determinism_and_input_validation() -> None:
    cfg = EmbeddingConfig(embedding_dim=8, max_seq_length=32, batch_size=2)
    tok = _FakeTokenizer(max_len=32)
    enc = FrozenMiniLMEncoder(cfg, session=_FakeSession(dim=8), tokenizer=tok)

    # Single vs batch consistency
    texts = ["List overdue invoices", "Check payment PAY-123", "Draft reply email"]
    single = np.vstack([enc.encode_text(t) for t in texts])
    batched = enc.encode_texts(texts, batch_size=2)
    np.testing.assert_allclose(single, batched, atol=1e-5)

    # Input validation
    with pytest.raises(EncoderError, match="empty sequence"):
        enc.encode_texts([])
    with pytest.raises(EncoderError, match="empty or whitespace"):
        enc.encode_texts(["   "])
    with pytest.raises(EncoderError, match="must be a str"):
        enc.encode_texts([123])  # type: ignore[list-item]

    # Strict feature hygiene: notes / target_tool / group_id never reach tokenizer
    sentinel = "SECRET_LABEL_SENTINEL_XYZ"
    r1 = _make_record("ex_b", "Find Acme invoices", notes=sentinel)
    r2 = _make_record("ex_a", "Check payment status", notes=sentinel)
    tok.last_texts.clear()
    ids, mat = enc.encode_records([r1, r2])
    assert ids == ["ex_a", "ex_b"]  # Sorted by example_id deterministically
    assert mat.shape == (2, 8)
    assert all(sentinel not in seen for seen in tok.last_texts)
    assert all("finance.search_invoices" not in seen for seen in tok.last_texts)


def test_feature_cache_round_trip_reuse_corruption_and_split_guards(tmp_path: Path) -> None:
    cfg = EmbeddingConfig(embedding_dim=8, max_seq_length=32, batch_size=2)
    enc = FrozenMiniLMEncoder(
        cfg, session=_FakeSession(dim=8), tokenizer=_FakeTokenizer(max_len=32)
    )

    records = [
        _make_record("ex_001", "List unpaid invoices for Acme"),
        _make_record("ex_002", "Show overdue billing statements"),
        _make_record("ex_003", "Check payment status for PAY-12"),
        _make_record("ex_004", "Sealed test query example"),
    ]
    manifest_split = _make_split_manifest(
        records,
        {"train": ["ex_001", "ex_002"], "dev": ["ex_003"], "test": ["ex_004"]},
    )
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(manifest_split.to_canonical_dict()), encoding="utf-8")

    # Sealed split blocked by default
    with pytest.raises(FeatureCacheError, match="sealed in Phase 6"):
        extract_and_cache_split_embeddings(
            encoder=enc,
            config=cfg,
            records=records,
            catalog=CATALOG_V2,
            split_manifest=manifest_split,
            split_manifest_path=split_file,
            split_name="test",
            cache_dir=tmp_path / "cache_test",
        )

    # First extract writes cache; second call reuses it
    cache_dir = tmp_path / "cache_train"
    m1, reused1 = extract_and_cache_split_embeddings(
        encoder=enc,
        config=cfg,
        records=records,
        catalog=CATALOG_V2,
        split_manifest=manifest_split,
        split_manifest_path=split_file,
        split_name="train",
        cache_dir=cache_dir,
    )
    assert reused1 is False
    assert m1["matrix_shape"] == [2, 8]

    _, reused2 = extract_and_cache_split_embeddings(
        encoder=enc,
        config=cfg,
        records=records,
        catalog=CATALOG_V2,
        split_manifest=manifest_split,
        split_manifest_path=split_file,
        split_name="train",
        cache_dir=cache_dir,
    )
    assert reused2 is True

    ids, mat, loaded_m = load_cached_embeddings(
        cache_dir,
        expected_dataset_hash=compute_dataset_hash(records),
        expected_catalog_hash=CATALOG_V2.content_hash(),
        expected_split_manifest_hash=manifest_split.content_hash(),
        expected_spec_hash=cfg.spec_hash(),
        expected_example_ids=["ex_001", "ex_002"],
    )
    assert ids == ["ex_001", "ex_002"]
    assert mat.dtype == np.float32
    assert loaded_m["split_name"] == "train"

    # Reordered / missing / stale hash detection
    with pytest.raises(FeatureCacheError, match="ordering mismatch"):
        validate_feature_cache(cache_dir, expected_example_ids=["ex_002", "ex_001"])
    with pytest.raises(FeatureCacheError, match="missing=1"):
        validate_feature_cache(cache_dir, expected_example_ids=["ex_001", "ex_002", "ex_999"])
    with pytest.raises(FeatureCacheError, match="Stale encoder spec_hash"):
        validate_feature_cache(cache_dir, expected_spec_hash="0" * 64)
    with pytest.raises(FeatureCacheError, match="Stale dataset_hash"):
        validate_feature_cache(cache_dir, expected_dataset_hash="1" * 64)

    # Partial temp file rejected
    tmp_leftover = cache_dir / f"{EMBEDDINGS_FILENAME}.tmp"
    tmp_leftover.write_bytes(b"partial")
    with pytest.raises(FeatureCacheError, match="Partial/interrupted"):
        validate_feature_cache(cache_dir)
    tmp_leftover.unlink()

    # Checksum mismatch rejected
    ids_path = cache_dir / EXAMPLE_IDS_FILENAME
    orig_ids = ids_path.read_text(encoding="utf-8")
    ids_path.write_text('["ex_001", "ex_001"]\n', encoding="utf-8")
    with pytest.raises(FeatureCacheError, match="Checksum mismatch"):
        validate_feature_cache(cache_dir)
    ids_path.write_text(orig_ids, encoding="utf-8")

    # Manifest corruption rejected
    man_path = cache_dir / MANIFEST_FILENAME
    man_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(FeatureCacheError, match="Corrupted cache manifest"):
        validate_feature_cache(cache_dir)


def test_cli_encoder_info_and_sealed_block(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["encoder-info", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert payload["config"]["revision"] == DEFAULT_MINILM_REVISION

    rc_sealed = main(["--log-level", "ERROR", "extract-embeddings", "--split", "test"])
    assert rc_sealed == 1

    # Cross-version dataset/split mixing must fail before loading encoder
    v1_2_ds = REPO_ROOT / "data" / "v1_2_draft" / "dataset_v1_2_draft.jsonl"
    v1_1_sp = REPO_ROOT / "data" / "v1_1_draft" / "splits" / "dataset_v1_1_draft_5way_seed42.json"
    if v1_2_ds.is_file() and v1_1_sp.is_file():
        rc_mix = main(
            [
                "--log-level",
                "ERROR",
                "extract-embeddings",
                "--dataset",
                str(v1_2_ds),
                "--splits",
                str(v1_1_sp),
            ]
        )
        assert rc_mix == 1


@pytest.mark.embeddings_model
def test_real_minilm_encoder_smoke_and_quality() -> None:
    """Integration test against pinned local/cached MiniLM ONNX model."""
    cfg = load_embedding_config(REPO_ROOT / DEFAULT_EMBEDDING_CONFIG_PATH)
    enc = FrozenMiniLMEncoder(cfg)

    samples = [
        "Find all overdue invoices for Acme Corp.",
        "Café résumé naïve — check ORD-4821 status! 🚀",
        " ".join(["invoice"] * 400),  # Tests truncation at max_seq_length=256
    ]
    mat1 = enc.encode_texts(samples, batch_size=2)
    mat2 = enc.encode_texts(samples, batch_size=2)
    single0 = enc.encode_text(samples[0])

    assert mat1.shape == (3, 384)
    assert mat1.dtype == np.float32
    np.testing.assert_allclose(mat1, mat2, atol=1e-5)
    np.testing.assert_allclose(mat1[0], single0, atol=1e-4)

    tok_stats = enc.count_tokens_and_truncation(samples)
    assert tok_stats["truncated_count"] == 1

    sim_checks = compute_illustrative_similarity_checks(enc)
    assert len(sim_checks) >= 6
    paraphrase = [
        c["cosine_similarity_uncalibrated"] for c in sim_checks if c["category"] == "paraphrase"
    ]
    ood = [
        c["cosine_similarity_uncalibrated"] for c in sim_checks if c["category"] == "unrelated_ood"
    ]
    assert min(paraphrase) > max(ood)
