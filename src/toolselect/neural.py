"""CPU-only PyTorch neural classifiers for ToolSelect (Phase 7).

Design principles:
- Lazy ``torch`` imports keep the base ToolSelect CLI and ONNX embedding
  runtime completely lightweight when the ``neural`` optional extra is unused.
- Safe serialization: stores ``state_dict`` tensors + JSON metadata separately
  and loads with ``torch.load(..., weights_only=True, map_location="cpu")``.
- Explicit weight-update verification: records L2 parameter change norm from
  initialization to best epoch so training is demonstrably real.
- Strict group-safe inner validation for early stopping: never leaks outer
  CV validation folds or the external ``dev`` split into early stopping.
- Preserves raw logits (``ScoreKind.RAW_LOGIT``) and uncalibrated softmax
  probabilities (``ScoreKind.PROBABILITY_UNCALIBRATED``) separately for Phase 8.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolselect.evaluation import ScoreKind, ToolPrediction, rank_scores

NEURAL_SCHEMA_VERSION: Final[str] = "1.0.0"

NeuralArch = Literal["linear", "mlp_1layer", "mlp_2layer"]
ActivationName = Literal["relu", "gelu", "tanh"]
ClassWeightMode = Literal["none", "balanced", "sqrt_balanced"]


class NeuralModelConfig(BaseModel):
    """Validated hyperparameter config for CPU-only PyTorch classifiers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    architecture: NeuralArch
    input_dim: int = Field(default=384, ge=1)
    hidden_dim: int = Field(default=64, ge=1)
    hidden_dim_2: int | None = Field(default=None, ge=1)
    activation: ActivationName = "relu"
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    use_layer_norm: bool = False
    optimizer: Literal["adam", "adamw"] = "adam"
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    class_weight: ClassWeightMode = "none"
    batch_size: int = Field(default=32, ge=1)
    max_epochs: int = Field(default=60, ge=1)
    patience: int = Field(default=10, ge=1)
    min_delta: float = Field(default=1e-4, ge=0.0)
    inner_val_fraction: float = Field(default=0.15, gt=0.0, lt=0.5)
    use_early_stopping: bool = True
    seed: int = Field(default=42, ge=0)
    num_threads: int = Field(default=4, ge=1, le=64)


def require_torch() -> Any:
    """Lazily import PyTorch with an actionable installation message."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Install the optional CPU-only neural extra with: "
            "uv sync --extra classical --extra embeddings --extra neural"
        ) from exc
    return torch


def set_deterministic_seed(seed: int, num_threads: int | None = None) -> None:
    """Seed Python, NumPy, and PyTorch CPU RNGs for reproducibility."""
    import numpy as np

    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def compute_exact_parameter_count(
    config: NeuralModelConfig,
    num_classes: int,
) -> dict[str, int]:
    """Analytically compute trainable parameters per layer for verification."""
    d_in = config.input_dim
    d_out = num_classes
    if config.architecture == "linear":
        total = d_in * d_out + d_out
        return {"output_weights": d_in * d_out, "output_bias": d_out, "total": total}

    h1 = config.hidden_dim
    counts: dict[str, int] = {
        "fc1_weights": d_in * h1,
        "fc1_bias": h1,
    }
    if config.use_layer_norm:
        counts["ln1_weight_bias"] = 2 * h1
    if config.architecture == "mlp_1layer":
        counts["out_weights"] = h1 * d_out
        counts["out_bias"] = d_out
    elif config.architecture == "mlp_2layer":
        h2 = config.hidden_dim_2 or max(16, h1 // 2)
        counts["fc2_weights"] = h1 * h2
        counts["fc2_bias"] = h2
        if config.use_layer_norm:
            counts["ln2_weight_bias"] = 2 * h2
        counts["out_weights"] = h2 * d_out
        counts["out_bias"] = d_out
    else:
        raise ValueError(f"Unsupported architecture: {config.architecture!r}")
    counts["total"] = sum(counts.values())
    return counts


def _make_activation(name: ActivationName) -> Any:
    torch = require_torch()
    if name == "relu":
        return torch.nn.ReLU()
    if name == "gelu":
        return torch.nn.GELU()
    if name == "tanh":
        return torch.nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


def build_torch_module(config: NeuralModelConfig, num_classes: int) -> Any:
    """Build the configured PyTorch ``nn.Module`` returning raw logits."""
    torch = require_torch()
    nn = torch.nn

    if config.architecture == "linear":
        return nn.Sequential(nn.Linear(config.input_dim, num_classes))

    layers: list[Any] = [nn.Linear(config.input_dim, config.hidden_dim)]
    if config.use_layer_norm:
        layers.append(nn.LayerNorm(config.hidden_dim))
    layers.append(_make_activation(config.activation))
    if config.dropout > 0.0:
        layers.append(nn.Dropout(p=config.dropout))

    if config.architecture == "mlp_1layer":
        layers.append(nn.Linear(config.hidden_dim, num_classes))
        return nn.Sequential(*layers)

    if config.architecture == "mlp_2layer":
        h2 = config.hidden_dim_2 or max(16, config.hidden_dim // 2)
        layers.append(nn.Linear(config.hidden_dim, h2))
        if config.use_layer_norm:
            layers.append(nn.LayerNorm(h2))
        layers.append(_make_activation(config.activation))
        if config.dropout > 0.0:
            layers.append(nn.Dropout(p=config.dropout))
        layers.append(nn.Linear(h2, num_classes))
        return nn.Sequential(*layers)

    raise ValueError(f"Unsupported architecture: {config.architecture!r}")


def compute_class_weights(
    y_indices: Sequence[int],
    num_classes: int,
    mode: ClassWeightMode,
) -> Any | None:
    """Compute inverse-frequency class weights strictly from training labels."""
    import numpy as np

    if mode == "none":
        return None
    torch = require_torch()
    counts = np.bincount(np.asarray(y_indices, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Cannot compute class weights: missing training class indices {missing}.")
    n_total = float(np.sum(counts))
    raw = n_total / (num_classes * counts)
    if mode == "sqrt_balanced":
        raw = np.sqrt(raw)
        # Re-normalize mean weight to 1.0 for stable gradient scale.
        raw = raw / np.mean(raw)
    return torch.tensor(raw, dtype=torch.float32)


def _flatten_params(model: Any) -> Any:
    torch = require_torch()
    return torch.cat([p.detach().reshape(-1).clone() for p in model.parameters()])


def _compute_macro_f1_np(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    import numpy as np

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


class NeuralToolClassifier:
    """Trainable CPU-only PyTorch tool classifier with reproducible history & artifacts."""

    def __init__(self, config: NeuralModelConfig, labels: Sequence[str]) -> None:
        self.config = config
        self.labels: tuple[str, ...] = tuple(sorted(set(labels)))
        if not self.labels:
            raise ValueError("labels must be non-empty.")
        self._label_to_idx: dict[str, int] = {lbl: idx for idx, lbl in enumerate(self.labels)}
        self.model: Any = None
        self.history: list[dict[str, Any]] = []
        self.best_epoch: int | None = None
        self.best_val_loss: float | None = None
        self.best_val_macro_f1: float | None = None
        self.weight_update_l2_norm: float = 0.0
        self.trainable_param_count: int = 0
        self.fit_duration_s: float = 0.0
        self.stopped_early: bool = False
        self.inner_split_info: dict[str, Any] = {}

    def _validate_inputs(self, x_arr: Any, y_labels: Sequence[str] | None = None) -> Any:
        import numpy as np

        x = np.asarray(x_arr, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {x.shape}.")
        if x.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected input_dim={self.config.input_dim}, got feature dim {x.shape[1]}."
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite values detected in input features.")
        if y_labels is not None:
            if x.shape[0] != len(y_labels):
                raise ValueError(f"Feature rows ({x.shape[0]}) != labels length ({len(y_labels)}).")
            unknown = sorted(set(y_labels) - set(self._label_to_idx))
            if unknown:
                raise ValueError(f"Unknown label(s) not in canonical mapping: {unknown}.")
        return x

    def fit(
        self,
        x_train: Any,
        y_train: Sequence[str],
        *,
        x_val: Any | None = None,
        y_val: Sequence[str] | None = None,
        inner_split_info: dict[str, Any] | None = None,
    ) -> NeuralToolClassifier:
        """Train the neural network with Adam/AdamW, cross-entropy, and early stopping."""
        import numpy as np

        torch = require_torch()
        nn = torch.nn

        cfg = self.config
        set_deterministic_seed(cfg.seed, num_threads=cfg.num_threads)

        x_tr = self._validate_inputs(x_train, y_train)
        y_tr_idx = np.asarray([self._label_to_idx[lbl] for lbl in y_train], dtype=np.int64)

        has_val = x_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            x_va = self._validate_inputs(x_val, y_val)
            y_va_idx = np.asarray([self._label_to_idx[lbl] for lbl in y_val], dtype=np.int64)
        else:
            x_va = None
            y_va_idx = None

        missing_classes = sorted(set(range(len(self.labels))) - set(y_tr_idx.tolist()))
        if missing_classes:
            names = [self.labels[i] for i in missing_classes[:5]]
            raise ValueError(f"Training split is missing class(es): {names}")

        self.inner_split_info = dict(inner_split_info or {})
        self.model = build_torch_module(cfg, len(self.labels))
        self.model.to("cpu")

        actual_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        expected_params = compute_exact_parameter_count(cfg, len(self.labels))["total"]
        if actual_params != expected_params:
            raise RuntimeError(
                f"Parameter count mismatch: actual={actual_params}, analytical={expected_params}"
            )
        self.trainable_param_count = actual_params

        initial_weights = _flatten_params(self.model)

        class_weights = compute_class_weights(y_tr_idx.tolist(), len(self.labels), cfg.class_weight)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=cfg.label_smoothing,
        )
        # Always evaluate validation loss unweighted (pure cross-entropy) for fair comparison.
        val_criterion = nn.CrossEntropyLoss()

        if cfg.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
        else:
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )

        x_tr_t = torch.from_numpy(np.ascontiguousarray(x_tr, dtype=np.float32))
        y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_idx, dtype=np.int64))
        n_train = int(x_tr_t.shape[0])

        x_va_t = torch.from_numpy(np.ascontiguousarray(x_va, dtype=np.float32)) if has_val else None
        y_va_t = (
            torch.from_numpy(np.ascontiguousarray(y_va_idx, dtype=np.int64)) if has_val else None
        )

        generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        best_state: dict[str, Any] | None = None
        best_val_loss = float("inf")
        best_val_f1 = -1.0
        best_epoch = 0
        epochs_without_improve = 0
        stopped_early = False
        history: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        for epoch in range(1, cfg.max_epochs + 1):
            self.model.train()
            perm = torch.randperm(n_train, generator=generator)
            epoch_loss_sum = 0.0
            epoch_correct = 0
            epoch_count = 0

            for start in range(0, n_train, cfg.batch_size):
                batch_idx = perm[start : start + cfg.batch_size]
                xb = x_tr_t[batch_idx]
                yb = y_tr_t[batch_idx]

                optimizer.zero_grad()
                logits = self.model(xb)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Non-finite logits encountered at epoch {epoch}.")
                loss = criterion(logits, yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss encountered at epoch {epoch}.")
                loss.backward()
                optimizer.step()

                bsz = int(xb.shape[0])
                epoch_loss_sum += float(loss.item()) * bsz
                preds = torch.argmax(logits, dim=1)
                epoch_correct += int((preds == yb).sum().item())
                epoch_count += bsz

            train_loss = epoch_loss_sum / max(epoch_count, 1)
            train_acc = epoch_correct / max(epoch_count, 1)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
            }

            if has_val and x_va_t is not None and y_va_t is not None and y_va_idx is not None:
                self.model.eval()
                with torch.no_grad():
                    val_logits = self.model(x_va_t)
                    val_loss = float(val_criterion(val_logits, y_va_t).item())
                    val_preds = torch.argmax(val_logits, dim=1).numpy()
                    val_acc = float(np.mean(val_preds == y_va_idx))
                    val_f1 = _compute_macro_f1_np(y_va_idx, val_preds, len(self.labels))

                rec["val_loss"] = round(val_loss, 6)
                rec["val_acc"] = round(val_acc, 6)
                rec["val_macro_f1"] = round(val_f1, 6)

                if val_loss < best_val_loss - cfg.min_delta:
                    best_val_loss = val_loss
                    best_val_f1 = val_f1
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1

                if cfg.use_early_stopping and epochs_without_improve >= cfg.patience:
                    history.append(rec)
                    stopped_early = True
                    break
            else:
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

            history.append(rec)

        self.fit_duration_s = round(time.perf_counter() - t0, 6)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

        final_weights = _flatten_params(self.model)
        self.weight_update_l2_norm = float(torch.norm(final_weights - initial_weights).item())
        self.history = history
        self.best_epoch = best_epoch
        self.best_val_loss = round(best_val_loss, 6) if has_val else None
        self.best_val_macro_f1 = round(best_val_f1, 6) if has_val else None
        self.stopped_early = stopped_early
        return self

    def predict_logits(self, features: Any) -> Any:
        """Compute raw logits ``(N, C)`` as contiguous float32 NumPy array."""
        import numpy as np

        if self.model is None:
            raise RuntimeError("NeuralToolClassifier must be fit() before prediction.")
        torch = require_torch()
        x = self._validate_inputs(features)
        self.model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            logits = self.model(xt)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits returned during inference.")
            return np.ascontiguousarray(logits.numpy(), dtype=np.float32)

    def predict_proba(self, features: Any) -> Any:
        """Compute uncalibrated softmax probabilities ``(N, C)`` from raw logits."""
        import numpy as np

        logits = self.predict_logits(features).astype(np.float64)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return np.ascontiguousarray(exps / np.sum(exps, axis=1, keepdims=True), dtype=np.float32)

    def predict_features(
        self,
        features: Any,
        example_ids: Sequence[str],
        *,
        top_k: int = 5,
        score_mode: Literal["raw_logit", "probability_uncalibrated"] = "raw_logit",
    ) -> list[ToolPrediction]:
        """Return unified ``ToolPrediction`` records using explicit score semantics."""
        if score_mode == "raw_logit":
            scores = self.predict_logits(features)
            skind = ScoreKind.RAW_LOGIT
        elif score_mode == "probability_uncalibrated":
            scores = self.predict_proba(features)
            skind = ScoreKind.PROBABILITY_UNCALIBRATED
        else:
            raise ValueError(f"Unsupported score_mode: {score_mode!r}")

        if scores.shape[0] != len(example_ids):
            raise ValueError(
                f"Prediction rows ({scores.shape[0]}) != example_ids ({len(example_ids)})."
            )

        preds: list[ToolPrediction] = []
        for idx, eid in enumerate(example_ids):
            ranked = rank_scores(self.labels, scores[idx].tolist(), top_k=top_k)
            preds.append(
                ToolPrediction(
                    example_id=eid,
                    predicted_tool=ranked[0].tool_id if ranked else None,
                    score_kind=skind,
                    candidates=ranked,
                    no_match=not bool(ranked),
                )
            )
        return preds

    def save(self, model_dir: str | Path) -> tuple[Path, Path]:
        """Safely serialize weights (``state_dict``) and JSON metadata separately."""
        torch = require_torch()
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted NeuralToolClassifier.")
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "weights.pt"
        meta_path = out_dir / "model_meta.json"
        torch.save(self.model.state_dict(), weights_path)
        meta = {
            "schema_version": NEURAL_SCHEMA_VERSION,
            "config": self.config.model_dump(mode="json"),
            "labels": list(self.labels),
            "trainable_param_count": self.trainable_param_count,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "best_val_macro_f1": self.best_val_macro_f1,
            "weight_update_l2_norm": round(self.weight_update_l2_norm, 6),
            "fit_duration_s": self.fit_duration_s,
            "stopped_early": self.stopped_early,
            "inner_split_info": self.inner_split_info,
            "history": self.history,
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        return weights_path, meta_path

    @classmethod
    def load(cls, model_dir: str | Path) -> NeuralToolClassifier:
        """Load weights strictly with ``weights_only=True`` on CPU."""
        torch = require_torch()
        mdir = Path(model_dir)
        weights_path = mdir / "weights.pt"
        meta_path = mdir / "model_meta.json"
        if not weights_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Expected weights.pt and model_meta.json in {mdir}.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("schema_version") != NEURAL_SCHEMA_VERSION:
            raise ValueError(f"Unsupported neural schema_version: {meta.get('schema_version')!r}")
        cfg = NeuralModelConfig.model_validate(meta["config"])
        inst = cls(cfg, meta["labels"])
        inst.model = build_torch_module(cfg, len(inst.labels))
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        inst.model.load_state_dict(state)
        inst.model.eval()
        inst.trainable_param_count = int(meta.get("trainable_param_count", 0))
        inst.best_epoch = meta.get("best_epoch")
        inst.best_val_loss = meta.get("best_val_loss")
        inst.best_val_macro_f1 = meta.get("best_val_macro_f1")
        inst.weight_update_l2_norm = float(meta.get("weight_update_l2_norm", 0.0))
        inst.fit_duration_s = float(meta.get("fit_duration_s", 0.0))
        inst.stopped_early = bool(meta.get("stopped_early", False))
        inst.inner_split_info = dict(meta.get("inner_split_info") or {})
        inst.history = list(meta.get("history") or [])
        return inst
