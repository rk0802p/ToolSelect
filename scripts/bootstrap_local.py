"""Cross-platform local bootstrap checker and minimal artifact preparer for ToolSelect.

Separates minimal application startup (catalog, dataset check, sparse SVM + calibration +
OOD policy + synthetic sandbox DB) from the full research pipeline (MiniLM embeddings,
PyTorch neural training, ONNX export, and sealed/challenge evaluations).

Usage:
    uv run python scripts/bootstrap_local.py            # Check status only
    uv run python scripts/bootstrap_local.py --prepare  # Train missing sparse artifacts & init DB
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_STATIC = (
    "catalog/tools_v2.json",
    "data/v1_3_draft/dataset_v1_3_draft.jsonl",
    "data/v1_3_draft/splits/dataset_v1_3_draft_5way_seed42.json",
    "configs/baselines_v1_3.yaml",
    "configs/bootstrap_calibration_svm_v1_3.yaml",
    "configs/bootstrap_ood_policy_svm_v1_3.yaml",
)

MINIMAL_ARTIFACTS = (
    (
        "baselines",
        Path("artifacts/experiments_v1_3/phase5_4_v1_3_draft__svm_wordchar_c1_hinge/model.joblib"),
    ),
    ("calibration", Path("artifacts/calibration_phase8/svm_wordchar_c1_hinge/calibrator.json")),
    ("ood_policy", Path("artifacts/ood_policy_phase9/svm_wordchar_c1_hinge/policy.json")),
)

OPTIONAL_ARTIFACTS = (
    ("retrieval_index", Path("artifacts/retrieval_phase10/index_v2_full/index.json")),
    ("onnx_exports", Path("artifacts/optimization_phase14/phase14_results.json")),
    ("final_eval", Path("artifacts/final_eval_phase15/final_evaluation_summary.json")),
)


def _run(cmd: list[str]) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _check_status() -> dict[str, bool]:
    print("ToolSelect local bootstrap check")
    print("=" * 40)

    print("\n[Tracked inputs]")
    for rel in REQUIRED_STATIC:
        exists = (REPO_ROOT / rel).is_file()
        print(f"  {'OK  ' if exists else 'MISS'} {rel}")

    print("\n[Minimal runtime artifacts (gitignored)]")
    state: dict[str, bool] = {}
    for name, rel in MINIMAL_ARTIFACTS:
        exists = (REPO_ROOT / rel).is_file()
        state[name] = exists
        print(f"  {'OK  ' if exists else 'MISS'} {name}: {rel.as_posix()}")

    print("\n[Optional research/optimization artifacts (gitignored)]")
    for name, rel in OPTIONAL_ARTIFACTS:
        exists = (REPO_ROOT / rel).is_file()
        print(f"  {'OK  ' if exists else 'SKIP'} {name}: {rel.as_posix()}")
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or prepare minimal local ToolSelect setup.")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help=(
            "Train missing sparse baseline/calibration/policy artifacts and initialize sandbox DB."
        ),
    )
    parser.add_argument(
        "--sandbox-db",
        default="artifacts/sandbox/api_sandbox.sqlite3",
        help="Path for the local SQLite synthetic sandbox database.",
    )
    args = parser.parse_args(argv)

    state = _check_status()
    if not args.prepare:
        missing = [k for k, ok in state.items() if not ok]
        if missing:
            print(
                f"\nMissing minimal artifacts: {', '.join(missing)}.\n"
                "Run: uv run python scripts/bootstrap_local.py --prepare"
            )
            return 1
        print("\nAll minimal runtime artifacts are present.")
        return 0

    py = sys.executable
    if not state["baselines"]:
        _run(
            [
                py,
                "-m",
                "toolselect",
                "train-baselines",
                "--config",
                "configs/baselines_v1_3.yaml",
                "--model",
                "svm_wordchar_c1_hinge",
                "--skip-benchmark",
            ]
        )
    if not state["calibration"]:
        _run(
            [
                py,
                "-m",
                "toolselect",
                "calibrate-fit",
                "--config",
                "configs/bootstrap_calibration_svm_v1_3.yaml",
                "--allow-calibration",
                "--authorization-reason",
                "Minimal local sparse-SVM bootstrap calibration (test/policy sealed).",
            ]
        )
    if not state["ood_policy"]:
        _run(
            [
                py,
                "-m",
                "toolselect",
                "ood-fit",
                "--config",
                "configs/bootstrap_ood_policy_svm_v1_3.yaml",
                "--allow-policy",
                "--authorization-reason",
                "Minimal local sparse-SVM bootstrap OOD policy (test/pilot_test sealed).",
            ]
        )

    print(
        "\nMinimal local runtime artifacts are ready. "
        "The synthetic sandbox DB initializes automatically on API startup."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
