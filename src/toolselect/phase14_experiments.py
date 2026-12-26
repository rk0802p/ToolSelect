"""Phase 14 ONNX export, dynamic INT8 quantization, parity, and benchmark suite.

Strictly uses permitted ``dev`` split records (``test``, ``pilot_test``, and
AI-authored challenge records remain sealed and untouched).
"""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from sklearn.metrics import f1_score

from toolselect.api import ApiSettings, create_app
from toolselect.calibration import load_calibrator_artifact, transform_scores
from toolselect.catalog import load_catalog
from toolselect.dataset import load_and_validate_dataset
from toolselect.dense import DenseSklearnClassifier
from toolselect.embeddings import load_embedding_config
from toolselect.experiments import load_model_artifact
from toolselect.inference_runtime import (
    OnnxClassifierSession,
    OptimizedMiniLMEncoder,
    export_linear_head_to_onnx,
    export_pytorch_classifier_to_onnx,
    quantize_onnx_model_dynamic_int8,
)
from toolselect.neural import NeuralToolClassifier
from toolselect.ood import compute_classifier_uncertainty_signals
from toolselect.policy import load_policy_artifact

PHASE14_OUT_DIR = Path("artifacts/optimization_phase14")
DEV_DATASET_PATH = Path("data/v1_3_draft/dataset_v1_3_draft.jsonl")
SPLIT_MANIFEST_PATH = Path("data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json")
CATALOG_PATH = Path("catalog/tools_v2.json")
EMB_CFG_PATH = Path("configs/embeddings_minilm_l6_v2.yaml")
DEV_EMB_CACHE_DIR = Path("artifacts/embeddings/v1_3_draft/dev")
MINILM_SNAPSHOT = Path(
    "cache/huggingface/models--sentence-transformers--all-MiniLM-L6-v2/"
    "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
MINILM_FP32_ONNX = MINILM_SNAPSHOT / "onnx" / "model.onnx"
MINILM_TOKENIZER = MINILM_SNAPSHOT / "tokenizer.json"

SVM_POLICY = Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")
DENSE_LR_DIR = Path("artifacts/experiments_phase7/phase7_dense__dense_lr_c10_bal")
DENSE_LR_POLICY = Path("artifacts/ood_policy_phase9/dense_lr_c10_bal/policy.json")
PT_MLP_DIR = Path("artifacts/experiments_phase7/phase7_neural__pt_mlp128_adamw_ln__seed202")
PT_MLP_POLICY = Path("artifacts/ood_policy_phase9/pt_mlp128_adamw_ln__seed202/policy.json")
RETRIEVAL_DIR = Path("artifacts/retrieval_phase10/index_v2_full")


def _pct(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 4)


def _time_fn(fn: Any, *, warmup: int = 5, runs: int = 30) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runs": runs,
        "warmup": warmup,
        "p50_ms": _pct(times, 50),
        "p95_ms": _pct(times, 95),
        "p99_ms": _pct(times, 99),
        "mean_ms": round(sum(times) / len(times), 4),
    }


def _score_parity(
    ref_scores: np.ndarray,
    opt_scores: np.ndarray,
    *,
    labels: list[str],
    y_true_supported: list[str] | None = None,
    supported_mask: np.ndarray | None = None,
    calibrator: Any = None,
    ood_threshold: float | None = None,
) -> dict[str, Any]:
    diff = np.abs(ref_scores - opt_scores)
    ref_top1 = np.argmax(ref_scores, axis=1)
    opt_top1 = np.argmax(opt_scores, axis=1)
    top1_agree = float(np.mean(ref_top1 == opt_top1))

    out: dict[str, Any] = {
        "n_samples": int(ref_scores.shape[0]),
        "max_abs_diff": round(float(np.max(diff)), 8),
        "mean_abs_diff": round(float(np.mean(diff)), 8),
        "top1_agreement": round(top1_agree, 6),
    }

    if supported_mask is not None and y_true_supported is not None:
        ref_preds = [labels[int(i)] for i in ref_top1[supported_mask]]
        opt_preds = [labels[int(i)] for i in opt_top1[supported_mask]]
        out["ref_supported_macro_f1"] = round(
            float(f1_score(y_true_supported, ref_preds, average="macro", zero_division=0)), 6
        )
        out["opt_supported_macro_f1"] = round(
            float(f1_score(y_true_supported, opt_preds, average="macro", zero_division=0)), 6
        )

    if calibrator is not None:
        p_ref = transform_scores(ref_scores, calibrator)
        p_opt = transform_scores(opt_scores, calibrator)
        p_diff = np.abs(p_ref - p_opt)
        out["cal_prob_max_abs_diff"] = round(float(np.max(p_diff)), 8)
        out["cal_prob_mean_abs_diff"] = round(float(np.mean(p_diff)), 8)
        if ood_threshold is not None:
            ref_max = np.max(p_ref, axis=1)
            opt_max = np.max(p_opt, axis=1)
            out["max_prob_decision_agreement"] = round(
                float(np.mean((ref_max >= ood_threshold) == (opt_max >= ood_threshold))), 6
            )
    return out


def _find_model_file(base_dir: Path, name: str) -> Path:
    direct = base_dir / name
    if direct.exists():
        return direct
    matches = list(base_dir.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not locate {name} inside {base_dir}")
    return matches[0]


def run_phase14_suite(*, out_dir: Path = PHASE14_OUT_DIR) -> dict[str, Any]:
    """Execute full Phase 14 export, quantization, parity, and benchmarking suite."""
    from fastapi.testclient import TestClient

    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(CATALOG_PATH)
    all_records = load_and_validate_dataset(DEV_DATASET_PATH, catalog)
    split_manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_ids = set(split_manifest["split_example_ids"]["dev"])
    dev_records = [r for r in all_records if r.example_id in dev_ids]
    texts = [r.text for r in dev_records]
    supported_mask = np.array([r.target_tool is not None for r in dev_records], dtype=bool)
    y_true_sup = [str(r.target_tool) for r in dev_records if r.target_tool is not None]

    emb_cfg = load_embedding_config(EMB_CFG_PATH)
    # Try cached dev embeddings first; otherwise compute once with FP32 reference encoder.
    cache_candidates = sorted(Path("artifacts/embeddings").rglob("dev.npy"))
    if cache_candidates:
        dev_emb = np.load(cache_candidates[0]).astype(np.float32)
        if dev_emb.shape[0] != len(texts):
            fp32_tmp = OptimizedMiniLMEncoder(MINILM_FP32_ONNX, MINILM_TOKENIZER, num_threads=4)
            dev_emb = fp32_tmp.encode_texts(texts, batch_size=8)
    else:
        fp32_tmp = OptimizedMiniLMEncoder(MINILM_FP32_ONNX, MINILM_TOKENIZER, num_threads=4)
        dev_emb = fp32_tmp.encode_texts(texts, batch_size=8)

    results: dict[str, Any] = {
        "evaluation_split": "dev",
        "n_dev_samples": len(texts),
        "n_supported": int(np.sum(supported_mask)),
        "artifacts": {},
        "parity": {},
        "benchmarks": {},
    }

    # ------------------------------------------------------------------
    # 1. Export Dense LR head -> ONNX FP32 (scaler-folded Gemm)
    # ------------------------------------------------------------------
    dlr_meta, dlr_th, _dlr_b, _dlr_r = load_policy_artifact(DENSE_LR_POLICY)
    dense_lr_dir_actual = _find_model_file(Path(dlr_meta["base_model_dir"]), "model.joblib")
    dlr_onnx_dir = out_dir / "dense_lr_onnx_fp32"
    dlr_manifest = export_linear_head_to_onnx(
        model_joblib_path=dense_lr_dir_actual,
        output_dir=dlr_onnx_dir,
        source_model_id="dense_lr_c10_bal",
    )
    dlr_native = DenseSklearnClassifier.load(dense_lr_dir_actual)
    dlr_ort = OnnxClassifierSession(dlr_onnx_dir, num_threads=1)
    dlr_cal, _, _ = load_calibrator_artifact(dlr_meta["calibrator_artifact"])
    dlr_ref_out = dlr_native.score_matrix(dev_emb)
    dlr_ref_scores = np.asarray(
        dlr_ref_out[0] if isinstance(dlr_ref_out, tuple) else dlr_ref_out, dtype=np.float64
    )
    dlr_opt_scores = dlr_ort.predict_scores(dev_emb)

    results["artifacts"]["dense_lr_onnx_fp32"] = {
        "native_size_bytes": dense_lr_dir_actual.stat().st_size,
        "onnx_size_bytes": dlr_manifest.artifact_size_bytes,
    }
    results["parity"]["dense_lr_native_vs_onnx_fp32"] = _score_parity(
        dlr_ref_scores,
        dlr_opt_scores,
        labels=list(dlr_native.labels),
        y_true_supported=y_true_sup,
        supported_mask=supported_mask,
        calibrator=dlr_cal,
        ood_threshold=dlr_th.ood_threshold,
    )
    results["benchmarks"]["dense_lr_single"] = {
        "native_sklearn": _time_fn(lambda: dlr_native.score_matrix(dev_emb[:1]), runs=50),
        "onnx_fp32": _time_fn(lambda: dlr_ort.predict_scores(dev_emb[:1]), runs=50),
    }

    # ------------------------------------------------------------------
    # 2. Export PyTorch MLP -> ONNX FP32 + Dynamic INT8
    # ------------------------------------------------------------------
    mlp_meta, mlp_th, _mlp_b, _mlp_r = load_policy_artifact(PT_MLP_POLICY)
    mlp_model_dir = _find_model_file(Path(mlp_meta["base_model_dir"]), "weights.pt").parent
    mlp_fp32_dir = out_dir / "pt_mlp128_onnx_fp32"
    mlp_fp32_manifest = export_pytorch_classifier_to_onnx(
        model_dir=mlp_model_dir,
        output_dir=mlp_fp32_dir,
        source_model_id="pt_mlp128_adamw_ln__seed202",
    )
    mlp_int8_dir = out_dir / "pt_mlp128_onnx_int8"
    mlp_int8_manifest = quantize_onnx_model_dynamic_int8(
        input_onnx_path=mlp_fp32_dir / "model.onnx",
        output_dir=mlp_int8_dir,
        source_model_id="pt_mlp128_adamw_ln__seed202",
        labels=mlp_fp32_manifest.labels,
        score_kind="raw_logit",
        input_schema=mlp_fp32_manifest.input_schema,
        output_schema=mlp_fp32_manifest.output_schema,
    )
    mlp_native = NeuralToolClassifier.load(mlp_model_dir)
    mlp_fp32_ort = OnnxClassifierSession(mlp_fp32_dir, num_threads=1)
    mlp_int8_ort = OnnxClassifierSession(mlp_int8_dir, num_threads=1)
    mlp_cal, _, _ = load_calibrator_artifact(mlp_meta["calibrator_artifact"])
    mlp_ref = np.asarray(mlp_native.predict_logits(dev_emb), dtype=np.float64)
    mlp_fp32_scores = mlp_fp32_ort.predict_scores(dev_emb)
    mlp_int8_scores = mlp_int8_ort.predict_scores(dev_emb)

    results["artifacts"]["pt_mlp128"] = {
        "native_weights_bytes": (mlp_model_dir / "weights.pt").stat().st_size,
        "onnx_fp32_bytes": mlp_fp32_manifest.artifact_size_bytes,
        "onnx_int8_bytes": mlp_int8_manifest.artifact_size_bytes,
    }
    results["parity"]["pt_mlp128_native_vs_onnx_fp32"] = _score_parity(
        mlp_ref,
        mlp_fp32_scores,
        labels=list(mlp_native.labels),
        y_true_supported=y_true_sup,
        supported_mask=supported_mask,
        calibrator=mlp_cal,
        ood_threshold=mlp_th.ood_threshold,
    )
    results["parity"]["pt_mlp128_native_vs_onnx_int8"] = _score_parity(
        mlp_ref,
        mlp_int8_scores,
        labels=list(mlp_native.labels),
        y_true_supported=y_true_sup,
        supported_mask=supported_mask,
        calibrator=mlp_cal,
        ood_threshold=mlp_th.ood_threshold,
    )
    results["benchmarks"]["pt_mlp128_single"] = {
        "native_pytorch": _time_fn(lambda: mlp_native.predict_logits(dev_emb[:1]), runs=50),
        "onnx_fp32": _time_fn(lambda: mlp_fp32_ort.predict_scores(dev_emb[:1]), runs=50),
        "onnx_int8": _time_fn(lambda: mlp_int8_ort.predict_scores(dev_emb[:1]), runs=50),
    }

    # ------------------------------------------------------------------
    # 3. Quantize Frozen MiniLM -> Dynamic INT8 & Measure Parity + Speed
    # ------------------------------------------------------------------
    minilm_int8_dir = out_dir / "minilm_l6_v2_int8_dynamic"
    minilm_int8_manifest = quantize_onnx_model_dynamic_int8(
        input_onnx_path=MINILM_FP32_ONNX,
        output_dir=minilm_int8_dir,
        source_model_id=emb_cfg.model_id,
        encoder_revision=emb_cfg.revision,
        score_kind="embedding",
    )
    minilm_fp32 = OptimizedMiniLMEncoder(MINILM_FP32_ONNX, MINILM_TOKENIZER, num_threads=4)
    minilm_int8 = OptimizedMiniLMEncoder(
        minilm_int8_dir / "model_int8.onnx", MINILM_TOKENIZER, num_threads=4
    )
    emb_sample_texts = texts[:128]
    e_fp32 = minilm_fp32.encode_texts(emb_sample_texts, batch_size=8)
    e_int8 = minilm_int8.encode_texts(emb_sample_texts, batch_size=8)
    cos_sims = np.sum(e_fp32 * e_int8, axis=1)

    results["artifacts"]["minilm_l6_v2"] = {
        "fp32_bytes": MINILM_FP32_ONNX.stat().st_size,
        "int8_dynamic_bytes": minilm_int8_manifest.artifact_size_bytes,
        "size_reduction_pct": round(
            100.0
            * (1.0 - minilm_int8_manifest.artifact_size_bytes / MINILM_FP32_ONNX.stat().st_size),
            2,
        ),
    }
    results["parity"]["minilm_fp32_vs_int8_sample128"] = {
        "mean_cosine_similarity": round(float(np.mean(cos_sims)), 6),
        "min_cosine_similarity": round(float(np.min(cos_sims)), 6),
        "p5_cosine_similarity": round(float(np.percentile(cos_sims, 5)), 6),
        "max_abs_dim_diff": round(float(np.max(np.abs(e_fp32 - e_int8))), 6),
    }
    # Downstream MLP impact using quantized MiniLM embeddings on sample128
    results["parity"]["pt_mlp128_on_minilm_int8_vs_fp32_sample128"] = _score_parity(
        np.asarray(mlp_native.predict_logits(e_fp32), dtype=np.float64),
        np.asarray(mlp_native.predict_logits(e_int8), dtype=np.float64),
        labels=list(mlp_native.labels),
        calibrator=mlp_cal,
    )

    sample_one = [texts[0]]
    results["benchmarks"]["minilm_single_and_threads"] = {
        "fp32_t1_bs1": _time_fn(
            lambda: OptimizedMiniLMEncoder(
                MINILM_FP32_ONNX, MINILM_TOKENIZER, num_threads=1
            ).encode_texts(sample_one, batch_size=1),
            warmup=0,
            runs=1,
        ),
        "fp32_t4_bs1": _time_fn(
            lambda: minilm_fp32.encode_texts(sample_one, batch_size=1), runs=20
        ),
        "int8_t4_bs1": _time_fn(
            lambda: minilm_int8.encode_texts(sample_one, batch_size=1), runs=20
        ),
        "fp32_t4_bs8": _time_fn(lambda: minilm_fp32.encode_texts(texts[:8], batch_size=8), runs=10),
        "int8_t4_bs8": _time_fn(lambda: minilm_int8.encode_texts(texts[:8], batch_size=8), runs=10),
    }

    # ------------------------------------------------------------------
    # 4. Dependency Pruning Parity & FastAPI Before/After Benchmark
    # ------------------------------------------------------------------
    svm_meta, svm_th, svm_bundle, svm_ref = load_policy_artifact(SVM_POLICY)
    svm_model, _ = load_model_artifact(Path(svm_meta["base_model_dir"]) / "model.joblib")
    svm_cal, _, _ = load_calibrator_artifact(svm_meta["calibrator_artifact"])
    raw_svm = np.asarray(svm_model.pipeline.decision_function(texts), dtype=np.float64)
    p_svm = transform_scores(raw_svm, svm_cal)
    unc_svm, unc_names = compute_classifier_uncertainty_signals(
        raw_scores=raw_svm,
        calibrated_probs=p_svm,
        score_kind=svm_model.score_kind()
        if callable(svm_model.score_kind)
        else svm_model.score_kind,
        temperature=float(svm_cal.params.get("temperature", 1.0)),
        energy_compatible=bool(svm_meta["energy_compatible"]),
    )
    neg_ent_idx = unc_names.index("neg_entropy")
    pruned_accept = unc_svm[:, neg_ent_idx] >= svm_th.ood_threshold
    sim_svm, _ = svm_ref.transform(
        texts=texts, minilm_embeddings=dev_emb, leave_one_group_out=False
    )
    full_scores = svm_bundle.score_all(
        np.column_stack([unc_svm, sim_svm]), minilm_embeddings=dev_emb
    )
    full_accept = np.asarray(full_scores["neg_entropy"]) >= svm_th.ood_threshold
    results["parity"]["svm_neg_entropy_pruned_vs_full_dev"] = {
        "n_samples": len(texts),
        "decision_agreement": round(float(np.mean(pruned_accept == full_accept)), 6),
        "mismatches": int(np.sum(pruned_accept != full_accept)),
        "max_score_diff": round(
            float(np.max(np.abs(unc_svm[:, neg_ent_idx] - np.asarray(full_scores["neg_entropy"])))),
            12,
        ),
    }

    # FastAPI HTTP before (pruning=False) vs after (pruning=True)
    proc = psutil.Process()
    for label, prune_flag in [("api_before_no_pruning", False), ("api_after_pruned", True)]:
        with tempfile.TemporaryDirectory() as td:
            rss0 = proc.memory_info().rss / (1024 * 1024)
            t0 = time.perf_counter()
            settings = ApiSettings(
                auth_secret="bench-auth-secret-0123456789abcdef",
                confirmation_secret="bench-conf-secret-fedcba9876543210",
                catalog_path=CATALOG_PATH,
                policy_artifact_path=SVM_POLICY,
                retrieval_index_dir=RETRIEVAL_DIR,
                sandbox_db_path=Path(td) / "bench.sqlite3",
                prune_unused_ood_features=prune_flag,
            )
            with TestClient(create_app(settings)) as client:
                startup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                rss1 = proc.memory_info().rss / (1024 * 1024)
                meta = client.get("/api/v1/meta").json()
                clf_bench = _time_fn(
                    lambda: client.post(
                        "/api/v1/inference/classify",
                        json={"text": "Find overdue invoices for Acme Corp"},
                    ),
                    warmup=5,
                    runs=30,
                )
                prop_bench = _time_fn(
                    lambda: client.post(
                        "/api/v1/inference/propose",
                        json={"text": "Find overdue invoices for Acme Corp"},
                    ),
                    warmup=5,
                    runs=30,
                )
                tc0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [
                        pool.submit(
                            client.post,
                            "/api/v1/inference/propose",
                            json={"text": "Find overdue invoices for Acme Corp"},
                        )
                        for _ in range(40)
                    ]
                    assert all(f.result().status_code == 200 for f in futs)
                tc1 = time.perf_counter()
                results["benchmarks"][label] = {
                    "startup_total_ms": startup_ms,
                    "model_init_ms": meta["startup_ms"],
                    "rss_delta_mb": round(rss1 - rss0, 2),
                    "requires_embeddings": meta["requires_embeddings"],
                    "embeddings_loaded": meta["embeddings_loaded"],
                    "ood_mode": meta["ood_mode"],
                    "classify": clf_bench,
                    "propose": prop_bench,
                    "concurrent_propose_rps": round(40.0 / (tc1 - tc0), 2),
                }

    results_path = out_dir / "phase14_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_phase14_suite()
    print(json.dumps(out, indent=2))
