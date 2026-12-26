"""Inference runtime abstraction, ONNX export, dynamic INT8 quantization & parity checks (Phase 14).

Design invariants:
- Original native models and upstream FP32 MiniLM caches are NEVER overwritten.
- Optimized/quantized artifacts live in separate versioned directories with SHA-256
  checksums, source hashes, label mappings, and parity metadata.
- Unsupported models, corrupted checksums, or missing runtimes fail explicitly without
  silent fallback.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

OPTIMIZED_MANIFEST_FILENAME: Final[str] = "optimized_manifest.json"
MANIFEST_SCHEMA_VERSION: Final[str] = "1.0.0"


class InferenceRuntimeError(RuntimeError):
    """Raised when runtime selection, ONNX export, quantization, or verification fails."""


class InferenceRuntimeType(StrEnum):
    """Explicit inference runtime backends supported by ToolSelect."""

    NATIVE_SKLEARN = "native_sklearn"
    NATIVE_PYTORCH = "native_pytorch"
    ONNX_RUNTIME = "onnx_runtime"
    ONNX_INT8 = "onnx_int8"


class OptimizedArtifactManifest(BaseModel):
    """Versioned provenance and checksum manifest for an exported/quantized ONNX artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = MANIFEST_SCHEMA_VERSION
    artifact_id: str
    source_model_id: str
    source_artifact_hash: str
    export_format: str = "onnx"
    optimization_method: str
    runtime_type: InferenceRuntimeType
    encoder_revision: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    labels: list[str] = Field(default_factory=list)
    score_kind: str = "raw_logit"
    artifact_filename: str
    artifact_sha256: str
    artifact_size_bytes: int
    opset_version: int | None = None
    parity_summary: dict[str, Any] = Field(default_factory=dict)


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_optimized_manifest(manifest: OptimizedArtifactManifest, directory: str | Path) -> Path:
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / OPTIMIZED_MANIFEST_FILENAME
    path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def load_and_verify_manifest(directory: str | Path) -> tuple[OptimizedArtifactManifest, Path]:
    """Load manifest and strictly verify the ONNX binary SHA-256 checksum."""
    target_dir = Path(directory)
    manifest_path = target_dir / OPTIMIZED_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise InferenceRuntimeError(f"Optimized artifact manifest not found: {manifest_path}")
    try:
        manifest = OptimizedArtifactManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise InferenceRuntimeError(f"Invalid manifest {manifest_path}: {exc}") from exc

    onnx_path = target_dir / manifest.artifact_filename
    if not onnx_path.is_file():
        raise InferenceRuntimeError(f"ONNX binary missing: {onnx_path}")
    actual_sha = sha256_file(onnx_path)
    if actual_sha != manifest.artifact_sha256:
        raise InferenceRuntimeError(
            f"ONNX checksum mismatch for {onnx_path}: expected {manifest.artifact_sha256}, "
            f"got {actual_sha}."
        )
    return manifest, onnx_path


def _require_onnx_and_ort() -> tuple[Any, Any]:
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise InferenceRuntimeError(
            "ONNX export/quantization requires the 'optimization' extra "
            "(uv sync --extra optimization)."
        ) from exc
    return onnx, ort


def _build_ort_session(
    onnx_path: str | Path,
    *,
    num_threads: int = 4,
    enable_graph_optimization: bool = True,
) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if enable_graph_optimization
        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def export_pytorch_classifier_to_onnx(
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    source_model_id: str,
    opset_version: int = 17,
) -> OptimizedArtifactManifest:
    """Export a trained ``NeuralToolClassifier`` (linear or MLP) to FP32 ONNX."""
    import torch

    from toolselect.neural import NeuralToolClassifier

    onnx, _ort = _require_onnx_and_ort()
    src_dir = Path(model_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_filename = "model.onnx"
    onnx_path = out_dir / onnx_filename

    clf = NeuralToolClassifier.load(src_dir)
    net = clf.model
    net.eval()
    in_dim = int(clf.config.input_dim)
    dummy = torch.zeros((2, in_dim), dtype=torch.float32)

    # Prefer legacy TorchScript exporter for broad CPU opset stability with dynamic batch axes.
    torch.onnx.export(
        net,
        (dummy,),
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    src_hash = sha256_file(src_dir / "weights.pt")
    artifact_sha = sha256_file(onnx_path)
    manifest = OptimizedArtifactManifest(
        artifact_id=f"{source_model_id}__onnx_fp32",
        source_model_id=source_model_id,
        source_artifact_hash=src_hash,
        optimization_method="torch_onnx_fp32_constant_folding",
        runtime_type=InferenceRuntimeType.ONNX_RUNTIME,
        input_schema={"name": "features", "dtype": "float32", "shape": ["batch_size", in_dim]},
        output_schema={
            "name": "logits",
            "dtype": "float32",
            "shape": ["batch_size", len(clf.labels)],
        },
        labels=list(clf.labels),
        score_kind="raw_logit",
        artifact_filename=onnx_filename,
        artifact_sha256=artifact_sha,
        artifact_size_bytes=onnx_path.stat().st_size,
        opset_version=opset_version,
    )
    save_optimized_manifest(manifest, out_dir)
    return manifest


def export_linear_head_to_onnx(
    *,
    model_joblib_path: str | Path,
    output_dir: str | Path,
    source_model_id: str,
    opset_version: int = 17,
) -> OptimizedArtifactManifest:
    """Export a ``DenseSklearnClassifier`` linear/logistic head as an ONNX ``Gemm`` graph."""
    from toolselect.dense import DenseSklearnClassifier

    onnx, _ort = _require_onnx_and_ort()
    from onnx import TensorProto, helper, numpy_helper

    src_path = Path(model_joblib_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_filename = "model.onnx"
    onnx_path = out_dir / onnx_filename

    clf = DenseSklearnClassifier.load(src_path)
    est = clf._estimator
    # Extract linear weights & intercept from Pipeline (StandardScaler optional) or estimator.
    if hasattr(est, "coef_") and hasattr(est, "intercept_"):
        w = np.asarray(est.coef_, dtype=np.float32)  # (C, D)
        b = np.asarray(est.intercept_, dtype=np.float32)  # (C,)
        mean = None
        scale = None
    elif hasattr(est, "named_steps"):
        steps = est.named_steps
        clf_step = list(steps.values())[-1]
        if not (hasattr(clf_step, "coef_") and hasattr(clf_step, "intercept_")):
            raise InferenceRuntimeError(
                f"Estimator {type(clf_step).__name__} does not expose coef_/intercept_."
            )
        w = np.asarray(clf_step.coef_, dtype=np.float32)
        b = np.asarray(clf_step.intercept_, dtype=np.float32)
        scaler = steps.get("scaler")
        if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
            mean = np.asarray(scaler.mean_, dtype=np.float32)
            scale = np.asarray(scaler.scale_, dtype=np.float32)
        else:
            mean = None
            scale = None
    else:
        raise InferenceRuntimeError(
            f"Unsupported dense estimator for direct ONNX export: {type(est).__name__}"
        )

    # Fold StandardScaler directly into W and b: ((x - mean) / scale) @ W^T + b
    if mean is not None and scale is not None:
        inv_scale = 1.0 / np.where(scale == 0.0, 1.0, scale)
        w_eff = (w * inv_scale[None, :]).astype(np.float32)
        b_eff = (b - w_eff @ mean).astype(np.float32)
    else:
        w_eff = w
        b_eff = b

    score_kind_obj = clf.score_kind() if callable(clf.score_kind) else clf.score_kind
    score_kind_str = (
        score_kind_obj.value if hasattr(score_kind_obj, "value") else str(score_kind_obj)
    )
    n_classes, in_dim = w_eff.shape
    w_init = numpy_helper.from_array(w_eff, name="W")
    b_init = numpy_helper.from_array(b_eff, name="B")
    if score_kind_str in {"probability_uncalibrated", "calibrated_probability"}:
        nodes = [
            helper.make_node("Gemm", inputs=["features", "W", "B"], outputs=["logits"], transB=1),
            helper.make_node("Softmax", inputs=["logits"], outputs=["probabilities"], axis=1),
        ]
        out_name = "probabilities"
    else:
        nodes = [
            helper.make_node("Gemm", inputs=["features", "W", "B"], outputs=["logits"], transB=1),
        ]
        out_name = "logits"
    graph = helper.make_graph(
        nodes,
        name=f"{source_model_id}_linear",
        inputs=[helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, in_dim])],
        outputs=[helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [None, n_classes])],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset_version)])
    model.ir_version = min(int(model.ir_version), 10)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))

    manifest = OptimizedArtifactManifest(
        artifact_id=f"{source_model_id}__onnx_fp32",
        source_model_id=source_model_id,
        source_artifact_hash=sha256_file(src_path),
        optimization_method=(
            "direct_onnx_gemm_softmax_scaler_folded"
            if score_kind_str == "probability"
            else "direct_onnx_gemm_scaler_folded"
        ),
        runtime_type=InferenceRuntimeType.ONNX_RUNTIME,
        input_schema={"name": "features", "dtype": "float32", "shape": ["batch_size", in_dim]},
        output_schema={"name": out_name, "dtype": "float32", "shape": ["batch_size", n_classes]},
        labels=list(clf.labels),
        score_kind=score_kind_str,
        artifact_filename=onnx_filename,
        artifact_sha256=sha256_file(onnx_path),
        artifact_size_bytes=onnx_path.stat().st_size,
        opset_version=opset_version,
    )
    save_optimized_manifest(manifest, out_dir)
    return manifest


def quantize_onnx_model_dynamic_int8(
    *,
    input_onnx_path: str | Path,
    output_dir: str | Path,
    source_model_id: str,
    output_filename: str = "model_int8.onnx",
    labels: list[str] | None = None,
    score_kind: str = "embedding",
    encoder_revision: str | None = None,
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> OptimizedArtifactManifest:
    """Apply dynamic INT8 weight quantization without mutating the source ONNX binary."""
    _onnx, _ort = _require_onnx_and_ort()
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path = Path(input_onnx_path)
    if not src_path.is_file():
        raise InferenceRuntimeError(f"Source ONNX model not found: {src_path}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_path = out_dir / output_filename

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        weight_type=QuantType.QInt8,
    )

    manifest = OptimizedArtifactManifest(
        artifact_id=f"{source_model_id}__onnx_int8_dynamic",
        source_model_id=source_model_id,
        source_artifact_hash=sha256_file(src_path),
        optimization_method="ort_dynamic_quant_qint8",
        runtime_type=InferenceRuntimeType.ONNX_INT8,
        encoder_revision=encoder_revision,
        input_schema=input_schema or {},
        output_schema=output_schema or {},
        labels=list(labels or []),
        score_kind=score_kind,
        artifact_filename=output_filename,
        artifact_sha256=sha256_file(dst_path),
        artifact_size_bytes=dst_path.stat().st_size,
    )
    save_optimized_manifest(manifest, out_dir)
    return manifest


class OnnxClassifierSession:
    """CPU-only ONNX Runtime wrapper for dense/neural classification heads."""

    def __init__(
        self,
        artifact_dir: str | Path,
        *,
        num_threads: int = 4,
        enable_graph_optimization: bool = True,
    ) -> None:
        self.manifest, self.onnx_path = load_and_verify_manifest(artifact_dir)
        self.session = _build_ort_session(
            self.onnx_path,
            num_threads=num_threads,
            enable_graph_optimization=enable_graph_optimization,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.labels = list(self.manifest.labels)

    def predict_scores(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        arr = np.asarray(out, dtype=np.float64)
        if self.labels and arr.shape[1] != len(self.labels):
            raise InferenceRuntimeError(
                f"Output width {arr.shape[1]} does not match {len(self.labels)} labels."
            )
        return arr


class OptimizedMiniLMEncoder:
    """CPU-only ONNX Runtime MiniLM encoder reusing ``FrozenMiniLMEncoder`` tokenization."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        *,
        max_seq_length: int = 256,
        num_threads: int = 4,
        enable_graph_optimization: bool = True,
        normalize_embeddings: bool = True,
    ) -> None:
        from toolselect.embeddings import (
            FrozenMiniLMEncoder,
            ModelArtifactPaths,
            load_embedding_config,
        )

        self.onnx_path = Path(onnx_path)
        self.tokenizer_path = Path(tokenizer_path)
        if not self.onnx_path.is_file():
            raise InferenceRuntimeError(f"MiniLM ONNX model not found: {self.onnx_path}")
        if not self.tokenizer_path.is_file():
            raise InferenceRuntimeError(f"MiniLM tokenizer not found: {self.tokenizer_path}")

        cfg = load_embedding_config("configs/embeddings_minilm_l6_v2.yaml").model_copy(
            update={
                "max_seq_length": int(max_seq_length),
                "num_threads": max(1, int(num_threads)),
                "normalize_embeddings": normalize_embeddings,
                "local_files_only": True,
            }
        )
        artifacts = ModelArtifactPaths(
            model_path=self.onnx_path,
            tokenizer_path=self.tokenizer_path,
            metadata_paths={},
            model_bytes=self.onnx_path.stat().st_size,
            tokenizer_bytes=self.tokenizer_path.stat().st_size,
            model_sha256=sha256_file(self.onnx_path),
            tokenizer_sha256=sha256_file(self.tokenizer_path),
            resolved_revision=cfg.revision,
            source="optimized_local_onnx",
        )
        self.session = _build_ort_session(
            self.onnx_path,
            num_threads=num_threads,
            enable_graph_optimization=enable_graph_optimization,
        )
        # Reuse standard tokenizer wrapper via FrozenMiniLMEncoder with optimized ORT session.
        self._inner = FrozenMiniLMEncoder(cfg, artifacts=artifacts)
        self._inner._session = self.session

    def encode_texts(self, texts: list[str], *, batch_size: int = 8) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.asarray(self._inner.encode_texts(texts, batch_size=batch_size), dtype=np.float32)
