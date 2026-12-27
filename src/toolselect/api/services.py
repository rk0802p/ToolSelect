"""Persistent, thread-safe model lifecycle & sandbox service layer (Phase 13).

Addresses the per-request CLI artifact-reloading overhead observed in Phase 9 by
loading catalog, classifier, calibrator, OOD detector, reference index, retrieval
index, and optional slot tagger once per service lifetime with checksum verification.
Skips MiniLM encoder initialization whenever the active policy does not require
semantic embeddings.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from toolselect.api.config import ApiSettings
from toolselect.api.schemas import ComponentStatus
from toolselect.calibration import ScoreKind, load_calibrator_artifact, transform_scores
from toolselect.catalog import ToolCatalog, ToolDefinition, load_catalog
from toolselect.dense import DenseSklearnClassifier
from toolselect.execution_types import POLICY_VERSION
from toolselect.experiments import load_model_artifact
from toolselect.ood import (
    LearnedOODBundle,
    ReferenceSimilarityIndex,
    compute_classifier_uncertainty_signals,
)
from toolselect.phase9_experiments import _raw_scores_for_sklearn_pipeline
from toolselect.pipeline import ToolProposal, build_proposal_from_routing
from toolselect.policy import (
    OodFeatureDependencies,
    PolicyThresholds,
    RoutingDecision,
    decide_single,
    load_policy_artifact,
    resolve_ood_dependencies,
)
from toolselect.retrieval import RetrievalIndex, load_retrieval_index
from toolselect.sandbox_db import SandboxDatabase, check_db_integrity
from toolselect.sandbox_executor import SandboxExecutor
from toolselect.slot_tagger import WeakSlotTagger

logger = logging.getLogger("toolselect.api.services")


class ModelLifecycleError(RuntimeError):
    """Raised when required model/catalog artifacts fail to load or verify."""


class ModelRegistry:
    """Thread-safe in-memory holder for persistent ToolSelect ML artifacts."""

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self.catalog: ToolCatalog | None = None
        self.tools_by_id: dict[str, ToolDefinition] = {}

        # Phase 8/9 routing & policy stack
        self.policy_meta: dict[str, Any] | None = None
        self.thresholds: PolicyThresholds | None = None
        self.ood_bundle: LearnedOODBundle | None = None
        self.ref_index: ReferenceSimilarityIndex | None = None
        self.calibrator: Any = None
        self.base_model: Any = None
        self.base_model_kind: str | None = None
        self.base_score_kind: ScoreKind | None = None
        self.classes: list[str] = []
        self.requires_embeddings: bool = False
        self.ood_dependencies: OodFeatureDependencies | None = None
        self.active_runtime: str = "uninitialized"
        self.encoder: Any = None

        # Phase 10 retrieval index
        self.retrieval_index: RetrievalIndex | None = None

        # Phase 11 optional learned slot tagger
        self.slot_tagger: WeakSlotTagger | None = None

        # Optional ONNX artifact path for runtime selection
        self.onnx_classifier_session: Any = None
        if self.settings.inference_runtime not in {
            "auto",
            "native_sklearn",
            "native_pytorch",
            "onnx_runtime",
            "onnx_int8",
        }:
            raise ModelLifecycleError(
                f"Unsupported inference_runtime: {self.settings.inference_runtime!r}"
            )
        # Lifecycle metadata
        self.active_bundle_id: str | None = None
        self.model_version: str | None = None
        self.policy_version: str | None = None
        self.startup_ms: float | None = None
        self.components: dict[str, ComponentStatus] = {
            "catalog": ComponentStatus(status="not_loaded"),
            "policy_classifier": ComponentStatus(status="not_loaded"),
            "embeddings_encoder": ComponentStatus(status="not_loaded"),
            "retrieval_index": ComponentStatus(status="not_loaded"),
            "slot_tagger": ComponentStatus(status="not_loaded"),
        }

    def load_all(self) -> None:
        """Load and verify all configured artifacts into memory once."""
        with self._lock:
            t0 = time.perf_counter()
            self._load_catalog()
            self._load_policy_stack()
            self._load_retrieval_index()
            self._load_slot_tagger()
            self.startup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            logger.info(
                "model_registry_initialized startup_ms=%.3f requires_embeddings=%s",
                self.startup_ms,
                self.requires_embeddings,
            )

    def _load_catalog(self) -> None:
        try:
            catalog = load_catalog(self.settings.catalog_path)
            self.catalog = catalog
            self.tools_by_id = {t.tool_id: t for t in catalog.tools}
            self.components["catalog"] = ComponentStatus(
                status="loaded",
                detail=f"version={catalog.catalog_version}, tools={len(catalog.tools)}",
            )
        except Exception as exc:
            logger.error("catalog_load_failed type=%s", type(exc).__name__)
            self.components["catalog"] = ComponentStatus(
                status="error", detail="Catalog failed to load or validate."
            )

    def _load_policy_stack(self) -> None:
        if self.catalog is None:
            self.components["policy_classifier"] = ComponentStatus(
                status="error", detail="Catalog unavailable; cannot verify policy compatibility."
            )
            return
        try:
            meta, thresholds, ood_bundle, ref_index = load_policy_artifact(
                self.settings.policy_artifact_path,
                expected_catalog_hash=self.catalog.content_hash(),
            )
            calibrator, _cal_labels, _cal_meta = load_calibrator_artifact(
                meta["calibrator_artifact"],
                expected_dataset_hash=meta["dataset_hash"],
                expected_catalog_hash=meta["catalog_hash"],
            )
            classes = list(meta["classes"])
            model_kind = str(meta["model_kind"])
            score_kind = ScoreKind(meta["score_kind"])
            base_dir = Path(meta["base_model_dir"])

            if model_kind == "classical_sklearn":
                model, _m_meta = load_model_artifact(base_dir / "model.joblib")
                if list(model.classes_) != classes:
                    raise ModelLifecycleError("Classifier class ordering mismatch.")
                actual_sk = model.score_kind() if callable(model.score_kind) else model.score_kind
            elif model_kind == "dense_sklearn":
                model = DenseSklearnClassifier.load(base_dir / "model.joblib")
                if list(model.labels) != classes:
                    raise ModelLifecycleError("Dense classifier class ordering mismatch.")
                actual_sk = model.score_kind() if callable(model.score_kind) else model.score_kind
            elif model_kind in {"neural_pytorch", "pytorch_neural"}:
                from toolselect.neural import NeuralToolClassifier

                model = NeuralToolClassifier.load(base_dir / "model")
                if list(model.labels) != classes:
                    raise ModelLifecycleError("Neural classifier class ordering mismatch.")
                actual_sk = score_kind
            else:
                raise ModelLifecycleError(f"Unsupported model_kind: {model_kind!r}")

            if self.settings.prune_unused_ood_features:
                deps = resolve_ood_dependencies(
                    primary_ood_signal=thresholds.primary_ood_signal,
                    requires_embeddings=bool(meta["requires_embeddings"]),
                    has_ref_index_embeddings=bool(ref_index.minilm_train_matrix is not None),
                )
                needs_emb = deps.needs_embeddings
            else:
                needs_emb = bool(ref_index.minilm_train_matrix is not None) or bool(
                    meta["requires_embeddings"]
                )
                deps = OodFeatureDependencies(
                    primary_ood_signal=thresholds.primary_ood_signal,
                    needs_embeddings=needs_emb,
                    needs_ref_index=True,
                    needs_ref_index_embeddings=bool(ref_index.minilm_train_matrix is not None),
                    needs_learned_bundle=True,
                    mode="pruning_disabled_full_ref_index",
                )
            self.policy_meta = meta
            self.thresholds = thresholds
            self.ood_bundle = ood_bundle
            self.ref_index = ref_index
            self.calibrator = calibrator
            self.base_model = model
            self.base_model_kind = model_kind
            self.base_score_kind = actual_sk
            self.classes = classes
            self.requires_embeddings = needs_emb
            self.ood_dependencies = deps
            self.active_runtime = (
                "native_sklearn"
                if model_kind in {"classical_sklearn", "dense_sklearn"}
                else "native_pytorch"
            )
            self.model_version = f"{meta['candidate_id']}+{meta['calibrator_method']}"
            self.policy_version = f"phase9_v1_{meta['artifact_sha256'][:8]}"
            self.active_bundle_id = f"{meta['candidate_id']}__{meta['artifact_sha256'][:8]}"
            self.components["policy_classifier"] = ComponentStatus(
                status="loaded",
                detail=(
                    f"model={self.model_version}, runtime={self.active_runtime}, "
                    f"ood_mode={deps.mode}"
                ),
            )

            if needs_emb:
                self._load_embeddings_encoder()
            else:
                self.encoder = None
                self.components["embeddings_encoder"] = ComponentStatus(
                    status="skipped",
                    detail=(
                        f"Skipped (ood_mode={deps.mode}, signal={thresholds.primary_ood_signal})."
                    ),
                )
        except Exception as exc:
            logger.error("policy_load_failed type=%s", type(exc).__name__)
            self.components["policy_classifier"] = ComponentStatus(
                status="error",
                detail="Policy or classifier artifact failed checksum/compatibility checks.",
            )

    def _load_embeddings_encoder(self) -> None:
        try:
            from toolselect.embeddings import FrozenMiniLMEncoder, load_embedding_config

            emb_cfg = load_embedding_config(self.settings.embeddings_config_path)
            if self.settings.local_files_only:
                emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
            self.encoder = FrozenMiniLMEncoder(emb_cfg)
            self.components["embeddings_encoder"] = ComponentStatus(
                status="loaded",
                detail="Persistent MiniLM ONNX encoder ready.",
            )
        except Exception as exc:
            logger.error("encoder_load_failed type=%s", type(exc).__name__)
            self.encoder = None
            self.components["embeddings_encoder"] = ComponentStatus(
                status="error",
                detail="Semantic embeddings encoder failed to initialize.",
            )

    def _load_retrieval_index(self) -> None:
        idx_dir = self.settings.retrieval_index_dir
        if idx_dir is None or self.catalog is None:
            self.components["retrieval_index"] = ComponentStatus(
                status="skipped", detail="No retrieval index configured."
            )
            return
        if not idx_dir.is_dir():
            self.components["retrieval_index"] = ComponentStatus(
                status="not_loaded", detail="Configured retrieval index directory unavailable."
            )
            return
        try:
            self.retrieval_index = load_retrieval_index(
                idx_dir,
                expected_catalog_hash=self.catalog.content_hash(),
            )
            self.components["retrieval_index"] = ComponentStatus(
                status="loaded",
                detail=(
                    f"strategy={self.retrieval_index.representation_strategy}, "
                    f"tools={len(self.retrieval_index.tool_ids)}"
                ),
            )
        except Exception as exc:
            logger.error("retrieval_load_failed type=%s", type(exc).__name__)
            self.retrieval_index = None
            self.components["retrieval_index"] = ComponentStatus(
                status="error", detail="Retrieval index failed compatibility verification."
            )

    def _load_slot_tagger(self) -> None:
        tagger_dir = self.settings.slot_tagger_dir
        if tagger_dir is None:
            self.components["slot_tagger"] = ComponentStatus(
                status="skipped", detail="Using deterministic schema extractor."
            )
            return
        try:
            self.slot_tagger = WeakSlotTagger.load(tagger_dir)
            self.components["slot_tagger"] = ComponentStatus(
                status="loaded", detail="Learned BIO slot tagger loaded."
            )
        except Exception as exc:
            logger.error("slot_tagger_load_failed type=%s", type(exc).__name__)
            self.slot_tagger = None
            self.components["slot_tagger"] = ComponentStatus(
                status="error", detail="Optional slot tagger failed to load."
            )

    def is_ready_for_inference(self) -> bool:
        if self.catalog is None or self.policy_meta is None or self.base_model is None:
            return False
        return not (self.requires_embeddings and self.encoder is None)

    def _ensure_loaded_for_routing(self) -> None:
        if not self.is_ready_for_inference():
            raise ModelLifecycleError("Inference models are not ready.")

    def _encode_if_needed(self, text: str) -> np.ndarray | None:
        if not self.requires_embeddings:
            return None
        if self.encoder is None:
            raise ModelLifecycleError("Required embeddings encoder is unavailable.")
        return self.encoder.encode_texts([text])

    def classify(self, text: str, *, top_k: int = 3) -> RoutingDecision:
        """Run warm, persistent Phase 8+9 routing inference without reloading artifacts."""
        with self._lock:
            self._ensure_loaded_for_routing()
            assert self.policy_meta is not None
            assert self.thresholds is not None
            assert self.ood_bundle is not None
            assert self.ref_index is not None
            assert self.base_score_kind is not None
            assert self.model_version is not None
            assert self.policy_version is not None

            emb = self._encode_if_needed(text)
            if self.base_model_kind == "classical_sklearn":
                raw = _raw_scores_for_sklearn_pipeline(
                    self.base_model.pipeline, [text], self.base_score_kind
                )
            elif self.base_model_kind == "dense_sklearn":
                assert emb is not None
                out = self.base_model.score_matrix(emb)
                raw = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float64)
            else:
                assert emb is not None
                raw = np.asarray(self.base_model.predict_logits(emb), dtype=np.float64)

            cal_probs = transform_scores(raw, self.calibrator)
            unc, unc_names = compute_classifier_uncertainty_signals(
                raw_scores=raw,
                calibrated_probs=cal_probs,
                score_kind=self.base_score_kind,
                temperature=float(self.calibrator.params.get("temperature", 1.0)),
                energy_compatible=bool(self.policy_meta["energy_compatible"]),
            )
            deps = self.ood_dependencies
            if deps is not None and not deps.needs_ref_index:
                scalar_scores = {name: float(unc[0, idx]) for idx, name in enumerate(unc_names)}
                if deps.needs_learned_bundle and self.ood_bundle is not None:
                    # Bundle only needed for uncertainty-only detectors (e.g. ood_lr_uncertainty)
                    if self.ref_index is not None:
                        pad = np.zeros(
                            (
                                unc.shape[0],
                                max(0, len(self.ood_bundle.feature_names) - unc.shape[1]),
                            ),
                            dtype=np.float64,
                        )
                        feat_u = np.column_stack([unc, pad]) if pad.shape[1] else unc
                    else:
                        feat_u = unc
                    b_scores = self.ood_bundle.score_all(feat_u, minilm_embeddings=None)
                    scalar_scores.update({k: float(v[0]) for k, v in b_scores.items()})
            else:
                sim, _ = self.ref_index.transform(
                    texts=[text], minilm_embeddings=emb, leave_one_group_out=False
                )
                feat = np.column_stack([unc, sim])
                score_map = self.ood_bundle.score_all(feat, minilm_embeddings=emb)
                scalar_scores = {k: float(v[0]) for k, v in score_map.items()}
            return decide_single(
                calibrated_probs=cal_probs[0],
                raw_scores=raw[0],
                score_kind=self.base_score_kind.value,
                classes=self.classes,
                ood_scores=scalar_scores,
                thresholds=self.thresholds,
                model_version=self.model_version,
                policy_version=self.policy_version,
                top_k=top_k,
            )

    def retrieve(
        self, query: str, *, method: str = "tfidf_wordchar", top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Run warm tool retrieval using the persistent Phase 10 index."""
        with self._lock:
            if self.retrieval_index is None or self.catalog is None:
                raise ModelLifecycleError("Retrieval index is not loaded.")
            query_emb = None
            if method in {"minilm_dense", "rrf_lexical_semantic"}:
                if self.encoder is None:
                    self._load_embeddings_encoder()
                if self.encoder is None:
                    raise ModelLifecycleError(
                        f"Retrieval method '{method}' requires semantic embeddings encoder."
                    )
                query_emb = self.encoder.encode_texts([query])[0]
            results = self.retrieval_index.search(
                method,
                query=query,
                query_embedding=query_emb,
                catalog=self.catalog,
                top_k=top_k,
            )
            candidates: list[dict[str, Any]] = []
            for item in results:
                tool_id = str(item["tool_id"])
                tool = self.tools_by_id.get(tool_id)
                candidates.append(
                    {
                        "rank": int(item["rank"]),
                        "tool_id": tool_id,
                        "score": round(float(item["score"]), 6),
                        "domain": tool.domain if tool else None,
                        "summary": tool.description if tool else None,
                        "score_type": "retrieval_similarity_not_probability",
                    }
                )
            return candidates

    def propose(
        self,
        text: str,
        *,
        top_k: int = 3,
        reference_datetime: datetime | None = None,
    ) -> ToolProposal:
        """Run warm unified Phases 9 -> 11 proposal pipeline (read-only)."""
        if self.catalog is None:
            raise ModelLifecycleError("Catalog is not loaded.")
        routing = self.classify(text, top_k=top_k)
        return build_proposal_from_routing(
            text,
            routing,
            self.catalog,
            reference_datetime=reference_datetime,
            slot_tagger=self.slot_tagger,
        )

    def activate_policy_bundle(
        self, policy_artifact_path: Path, *, bundle_id: str | None = None
    ) -> dict[str, Any]:
        """Atomically verify, load, and swap the active policy/classifier bundle.

        Loads all new components BEFORE mutating live attributes under ``self._lock``
        so concurrent requests never observe a partially switched bundle.
        """
        if self.catalog is None:
            raise ModelLifecycleError("Catalog unavailable; cannot activate bundle.")

        meta, thresholds, ood_bundle, ref_index = load_policy_artifact(
            policy_artifact_path,
            expected_catalog_hash=self.catalog.content_hash(),
        )
        calibrator, _cal_labels, _cal_meta = load_calibrator_artifact(
            meta["calibrator_artifact"],
            expected_dataset_hash=meta["dataset_hash"],
            expected_catalog_hash=meta["catalog_hash"],
        )
        classes = list(meta["classes"])
        model_kind = str(meta["model_kind"])
        score_kind = ScoreKind(meta["score_kind"])
        base_dir = Path(meta["base_model_dir"])

        if model_kind == "classical_sklearn":
            new_model, _m_meta = load_model_artifact(base_dir / "model.joblib")
            if list(new_model.classes_) != classes:
                raise ModelLifecycleError("Classifier class ordering mismatch.")
            actual_sk = (
                new_model.score_kind() if callable(new_model.score_kind) else new_model.score_kind
            )
        elif model_kind == "dense_sklearn":
            new_model = DenseSklearnClassifier.load(base_dir / "model.joblib")
            if list(new_model.labels) != classes:
                raise ModelLifecycleError("Dense classifier class ordering mismatch.")
            actual_sk = (
                new_model.score_kind() if callable(new_model.score_kind) else new_model.score_kind
            )
        elif model_kind in {"neural_pytorch", "pytorch_neural"}:
            from toolselect.neural import NeuralToolClassifier

            new_model = NeuralToolClassifier.load(base_dir / "model")
            if list(new_model.labels) != classes:
                raise ModelLifecycleError("Neural classifier class ordering mismatch.")
            actual_sk = score_kind
        else:
            raise ModelLifecycleError(f"Unsupported model_kind: {model_kind!r}")

        if self.settings.prune_unused_ood_features:
            deps = resolve_ood_dependencies(
                primary_ood_signal=thresholds.primary_ood_signal,
                requires_embeddings=bool(meta["requires_embeddings"]),
                has_ref_index_embeddings=bool(ref_index.minilm_train_matrix is not None),
            )
            needs_emb = deps.needs_embeddings
        else:
            needs_emb = bool(ref_index.minilm_train_matrix is not None) or bool(
                meta["requires_embeddings"]
            )
            deps = OodFeatureDependencies(
                primary_ood_signal=thresholds.primary_ood_signal,
                needs_embeddings=needs_emb,
                needs_ref_index=True,
                needs_ref_index_embeddings=bool(ref_index.minilm_train_matrix is not None),
                needs_learned_bundle=True,
                mode="pruning_disabled_full_ref_index",
            )

        new_encoder = self.encoder
        if needs_emb and new_encoder is None:
            from toolselect.embeddings import FrozenMiniLMEncoder, load_embedding_config

            emb_cfg = load_embedding_config(self.settings.embeddings_config_path)
            if self.settings.local_files_only:
                emb_cfg = emb_cfg.model_copy(update={"local_files_only": True})
            new_encoder = FrozenMiniLMEncoder(emb_cfg)

        new_runtime = (
            "native_sklearn"
            if model_kind in {"classical_sklearn", "dense_sklearn"}
            else "native_pytorch"
        )
        new_model_version = f"{meta['candidate_id']}+{meta['calibrator_method']}"
        new_policy_version = f"phase9_v1_{meta['artifact_sha256'][:8]}"
        new_bundle_id = bundle_id or f"{meta['candidate_id']}__{meta['artifact_sha256'][:8]}"

        # Atomic pointer swap under lock
        with self._lock:
            self.policy_meta = meta
            self.thresholds = thresholds
            self.ood_bundle = ood_bundle
            self.ref_index = ref_index
            self.calibrator = calibrator
            self.base_model = new_model
            self.base_model_kind = model_kind
            self.base_score_kind = actual_sk
            self.classes = classes
            self.requires_embeddings = needs_emb
            self.ood_dependencies = deps
            self.active_runtime = new_runtime
            self.model_version = new_model_version
            self.policy_version = new_policy_version
            self.active_bundle_id = new_bundle_id
            if needs_emb:
                self.encoder = new_encoder
                self.components["embeddings_encoder"] = ComponentStatus(
                    status="loaded", detail="Persistent MiniLM ONNX encoder ready."
                )
            else:
                self.encoder = None
                self.components["embeddings_encoder"] = ComponentStatus(
                    status="skipped",
                    detail=(
                        f"Skipped (ood_mode={deps.mode}, signal={thresholds.primary_ood_signal})."
                    ),
                )
            self.components["policy_classifier"] = ComponentStatus(
                status="loaded",
                detail=(f"model={new_model_version}, runtime={new_runtime}, ood_mode={deps.mode}"),
            )

        return {
            "bundle_id": new_bundle_id,
            "model_version": new_model_version,
            "policy_version": new_policy_version,
            "runtime": new_runtime,
        }

    def shutdown(self) -> None:
        with self._lock:
            self.encoder = None
            self.base_model = None
            self.retrieval_index = None
            self.slot_tagger = None


class SandboxService:
    """Lifecycle wrapper around Phase 12 ``SandboxDatabase`` and ``SandboxExecutor``."""

    def __init__(self, settings: ApiSettings, catalog: ToolCatalog | None) -> None:
        self.settings = settings
        self.catalog = catalog
        self.db: SandboxDatabase | None = None
        self.executor: SandboxExecutor | None = None
        self.status = ComponentStatus(status="not_loaded")

    def initialize(self) -> None:
        if self.catalog is None:
            self.status = ComponentStatus(
                status="error", detail="Catalog unavailable; sandbox not initialized."
            )
            return
        try:
            db = SandboxDatabase(self.settings.sandbox_db_path)
            db.migrate()
            if self.settings.seed_sandbox_if_empty:
                with db.read() as conn:
                    row = conn.execute("SELECT COUNT(*) AS cnt FROM sandboxes").fetchone()
                    is_empty = int(row["cnt"]) == 0
                if is_empty:
                    db.seed()
            integrity = check_db_integrity(db)
            if not integrity["integrity_ok"] or not integrity["foreign_keys_ok"]:
                raise RuntimeError("SQLite integrity check failed.")
            self.db = db
            self.executor = SandboxExecutor(
                db,
                self.catalog,
                policy_version=POLICY_VERSION,
                confirmation_ttl_seconds=self.settings.confirmation_ttl_seconds,
                binding_secret=self.settings.confirmation_secret.encode("utf-8"),
            )
            self.status = ComponentStatus(
                status="loaded", detail=f"schema_version={db.schema_version()}"
            )
        except Exception as exc:
            logger.error("sandbox_init_failed type=%s", type(exc).__name__)
            self.db = None
            self.executor = None
            self.status = ComponentStatus(
                status="error", detail="Sandbox database failed to initialize."
            )

    def is_ready(self) -> bool:
        return self.db is not None and self.executor is not None

    def shutdown(self) -> None:
        if self.db is not None:
            self.db.close()
        self.executor = None
        self.db = None
