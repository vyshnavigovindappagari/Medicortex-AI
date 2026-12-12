"""End-to-end runner for Phase 6 Branch A (Multimodal Risk Prediction & Calibration).

Executes dependencies, input validation, LightGBM OOF baseline, Bio_ClinicalBERT
note encoding/fine-tuning, Late-Fusion MLP, validation-only probability calibration,
and full evaluation in strict dependency order, stopping immediately on failure.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Literal

from ml.branch_a_risk.calibration import calibrate_endpoint_predictions
from ml.branch_a_risk.clinical_bert_model import (
    PretrainedModelUnavailableError,
    train_and_extract_clinical_bert,
)
from ml.branch_a_risk.config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_A_VERSION,
    BranchAConfig,
    CalibrationConfig,
    ENDPOINTS,
    EVALUATIONS_DIR,
    GOVERNANCE_AUDIT_PATH,
    PREPROCESSING_ARTIFACTS_DIR,
    PROCESSED_DIR,
)
from ml.branch_a_risk.data_loader import EndpointDataset, load_endpoint_dataset
from ml.branch_a_risk.late_fusion_mlp import train_late_fusion_mlp
from ml.branch_a_risk.lightgbm_model import train_lightgbm_for_endpoint
from ml.evaluation.evaluate_risk import evaluate_all_endpoints


REQUIRED_PACKAGES = (
    "numpy",
    "pandas",
    "sklearn",
    "lightgbm",
    "torch",
    "transformers",
    "joblib",
    "yaml",
)


def validate_branch_a_dependencies() -> dict[str, str]:
    """Verify required Branch A packages are importable and return their versions."""
    versions: dict[str, str] = {}
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(
            "Missing required Branch A dependencies: " + ", ".join(missing)
        )
    return versions


def _resolve_target_output_root(
    output_root: Path,
    tasks: tuple[str, ...],
    *,
    run_id: str,
    overwrite_active: bool,
) -> Path:
    """Protect existing model checkpoints by routing re-runs to a versioned run folder."""
    has_existing_checkpoint = any(
        (output_root / task / "lightgbm" / "lightgbm_model.joblib").exists()
        or (output_root / task / "late_fusion" / "late_fusion_mlp.pt").exists()
        for task in tasks
    )
    if has_existing_checkpoint and not overwrite_active:
        return output_root / "runs" / run_id
    return output_root


def _write_endpoint_metadata(
    task_dir: Path,
    dataset: EndpointDataset,
    pkg_versions: dict[str, str],
    stages: dict[str, Any],
    *,
    smoke_test: bool,
) -> Path:
    """Write consolidated per-endpoint Branch A metadata.json."""
    limitations = [
        f"Dataset source={dataset.data_source} (is_synthetic={dataset.is_synthetic}); not real clinical validation."
        if dataset.is_synthetic
        else "Dataset derived from governed MIMIC-IV pipeline.",
    ]
    if len(dataset.train.y) < 100:
        limitations.append(
            f"Small cohort size (train={len(dataset.train.y)}, val={len(dataset.val.y)}, test={len(dataset.test.y)})."
        )
    if smoke_test:
        limitations.append(
            "SMOKE_TEST_ONLY: Bio_ClinicalBERT stage executed in smoke-test mode; not genuine pretrained weights."
        )

    payload = {
        "model_name": f"branch_a_{dataset.task_name}_multimodal_pipeline",
        "model_version": BRANCH_A_VERSION,
        "endpoint": dataset.task_name,
        "data_source": dataset.data_source,
        "is_synthetic": dataset.is_synthetic,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "feature_schema_hash": dataset.feature_schema_hash,
        "genuine_bio_clinicalbert_trained": (not smoke_test)
        and stages.get("clinical_bert", {}).get("status") == "completed",
        "is_smoke_test": smoke_test,
        "sample_counts": {
            "train": int(len(dataset.train.y)),
            "val": int(len(dataset.val.y)),
            "test": int(len(dataset.test.y)),
        },
        "package_versions": pkg_versions,
        "stages": stages,
        "limitations": limitations,
    }
    task_dir.mkdir(parents=True, exist_ok=True)
    meta_path = task_dir / "metadata.json"
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return meta_path


def _render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise human-readable Markdown summary for a Branch A run."""
    lines = [
        f"# MediCortex AI — Phase 6 Branch A Run Report (`{report['run_id']}`)",
        "",
        f"- **Status:** `{report['overall_status']}`",
        f"- **Execution Mode:** `{report['execution_mode']}`",
        f"- **Timestamp (UTC):** `{report['started_at_utc']}`",
        f"- **Artifact Root:** `{report['artifact_output_root']}`",
        f"- **Evaluation Root:** `{report['evaluation_output_root']}`",
        "",
        "## Endpoint Summary",
    ]
    for task_name, info in report["endpoints"].items():
        lines.append(f"### `{task_name}` (`{info['status']}`)")
        if "error" in info:
            lines.append(f"- **Blocker / Error:** {info['error']}")
        for stage_name, st in info.get("stages", {}).items():
            lines.append(f"- **{stage_name}:** `{st.get('status')}`")
        lines.append("")
    if report.get("blockers"):
        lines.append("## Blockers")
        for b in report["blockers"]:
            lines.append(f"- {b}")
    return "\n".join(lines) + "\n"


def run_branch_a(
    tasks: tuple[str, ...] = ENDPOINTS,
    *,
    processed_dir: Path = PROCESSED_DIR,
    preproc_artifacts_dir: Path = PREPROCESSING_ARTIFACTS_DIR,
    governance_audit_path: Path = GOVERNANCE_AUDIT_PATH,
    output_root: Path = BRANCH_A_ARTIFACTS_DIR,
    eval_dir: Path = EVALUATIONS_DIR,
    calibration_method: Literal["platt", "isotonic"] = "platt",
    local_files_only: bool = False,
    smoke_test: bool = False,
    overwrite_active: bool = False,
    cfg: BranchAConfig | None = None,
    custom_tokenizer_and_encoder: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Execute Branch A pipeline end-to-end in strict dependency order."""
    run_cfg = cfg or BranchAConfig()
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    started_at = datetime.now(timezone.utc).isoformat()
    pkg_versions = validate_branch_a_dependencies()

    target_root = _resolve_target_output_root(
        output_root, tasks, run_id=run_id, overwrite_active=overwrite_active
    )
    target_eval_dir = (
        eval_dir
        if target_root == output_root
        else eval_dir / "runs" / run_id
    )

    endpoints_report: dict[str, Any] = {}
    blockers: list[str] = []
    overall_status = "completed_genuine" if not smoke_test else "completed_smoke_test_only"

    for task_name in tasks:
        stages: dict[str, Any] = {}
        try:
            dataset = load_endpoint_dataset(
                task_name,
                processed_dir=processed_dir,
                artifacts_dir=preproc_artifacts_dir,
                governance_audit_path=governance_audit_path,
            )
            stages["data_loading"] = {
                "status": "completed",
                "data_source": dataset.data_source,
                "is_synthetic": dataset.is_synthetic,
                "feature_schema_hash": dataset.feature_schema_hash,
                "feature_count": len(dataset.feature_columns),
            }

            lgb_res = train_lightgbm_for_endpoint(
                dataset, cfg=run_cfg.lightgbm, output_root=target_root
            )
            stages["lightgbm"] = {
                "status": "completed",
                "effective_folds": lgb_res["metadata"]["oof_config"]["effective_folds"],
                "checkpoint": lgb_res["metadata"]["artifacts"]["model_joblib"],
            }

            bert_res = train_and_extract_clinical_bert(
                dataset,
                cfg=run_cfg.clinical_bert,
                output_root=target_root,
                local_files_only=local_files_only,
                custom_tokenizer_and_encoder=custom_tokenizer_and_encoder,
                smoke_test=smoke_test,
            )
            stages["clinical_bert"] = {
                "status": "completed" if not smoke_test else "smoke_test_only",
                "genuine_bio_clinicalbert_trained": bert_res["metadata"][
                    "genuine_bio_clinicalbert_trained"
                ],
                "hidden_size": bert_res["metadata"]["hidden_size"],
                "chunk_counts": bert_res["metadata"]["chunk_counts"],
                "checkpoint": bert_res["metadata"]["artifacts"]["checkpoint_pt"],
            }

            mlp_res = train_late_fusion_mlp(
                dataset,
                p_gbm_by_split={
                    "train": lgb_res["oof_probs"],
                    "val": lgb_res["val_probs"],
                    "test": lgb_res["test_probs"],
                },
                z_t_by_split={
                    "train": bert_res["z_train"],
                    "val": bert_res["z_val"],
                    "test": bert_res["z_test"],
                },
                cfg=run_cfg.late_fusion,
                output_root=target_root,
            )
            stages["late_fusion_mlp"] = {
                "status": "completed" if not smoke_test else "smoke_test_only",
                "total_fusion_dim": mlp_res["metadata"]["dimensions"]["total_fusion_dim"],
                "checkpoint": mlp_res["metadata"]["artifacts"]["checkpoint_pt"],
            }

            cal_cfg = CalibrationConfig(
                method=calibration_method,
                min_samples_per_class=run_cfg.calibration.min_samples_per_class,
            )
            cal_res = calibrate_endpoint_predictions(
                task_name,
                method=calibration_method,
                cfg=cal_cfg,
                output_root=target_root,
            )
            stages["calibration"] = {
                "status": "completed",
                "calibration_status": cal_res["metadata"]["status"],
                "method": cal_res["metadata"]["method"],
                "val_samples": cal_res["metadata"]["val_samples"],
            }

            meta_path = _write_endpoint_metadata(
                target_root / task_name,
                dataset,
                pkg_versions,
                stages,
                smoke_test=smoke_test,
            )
            endpoints_report[task_name] = {
                "status": "completed" if not smoke_test else "smoke_test_only",
                "metadata_path": str(meta_path),
                "stages": stages,
            }
        except PretrainedModelUnavailableError as exc:
            blocker_msg = f"[{task_name}] clinical_bert blocked: {exc}"
            blockers.append(blocker_msg)
            stages["clinical_bert"] = {
                "status": "blocked",
                "genuine_bio_clinicalbert_trained": False,
                "error": str(exc),
            }
            overall_status = "incomplete_blocked"
            endpoints_report[task_name] = {
                "status": "incomplete_blocked",
                "error": str(exc),
                "stages": stages,
            }
        except Exception as exc:
            blocker_msg = f"[{task_name}] failed: {exc}"
            blockers.append(blocker_msg)
            overall_status = "failed"
            endpoints_report[task_name] = {
                "status": "failed",
                "error": str(exc),
                "stages": stages,
            }

    completed_tasks = tuple(
        t for t, info in endpoints_report.items() if info["status"].startswith(("completed", "smoke_test"))
    )
    eval_summary: dict[str, Any] | None = None
    if completed_tasks:
        eval_summary = evaluate_all_endpoints(
            completed_tasks,
            processed_dir=processed_dir,
            preproc_artifacts_dir=preproc_artifacts_dir,
            branch_a_dir=target_root,
            eval_dir=target_eval_dir,
        )

    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "branch_a_version": BRANCH_A_VERSION,
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "execution_mode": "smoke_test_only" if smoke_test else "genuine_training",
        "python_version": platform.python_version(),
        "package_versions": pkg_versions,
        "artifact_output_root": str(target_root),
        "evaluation_output_root": str(target_eval_dir),
        "endpoints": endpoints_report,
        "evaluation_summary": eval_summary,
        "blockers": blockers,
    }
    json_path = run_dir / "branch_a_run_report.json"
    md_path = run_dir / "branch_a_run_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    report["report_json_path"] = str(json_path)
    report["report_md_path"] = str(md_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 Branch A Risk Prediction Pipeline.")
    parser.add_argument("--task", default="all", choices=["all", *ENDPOINTS])
    parser.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--preproc-artifacts-dir", type=Path, default=PREPROCESSING_ARTIFACTS_DIR)
    parser.add_argument("--governance-audit-path", type=Path, default=GOVERNANCE_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=BRANCH_A_ARTIFACTS_DIR)
    parser.add_argument("--eval-dir", type=Path, default=EVALUATIONS_DIR)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run code-path smoke test only (explicitly flagged; not genuine Bio_ClinicalBERT).",
    )
    parser.add_argument(
        "--overwrite-active",
        action="store_true",
        help="Overwrite active ml_artifacts/branch_a/<task>/ directory instead of versioned runs/ dir.",
    )
    args = parser.parse_args(argv)

    tasks = ENDPOINTS if args.task == "all" else (args.task,)
    report = run_branch_a(
        tasks=tasks,
        processed_dir=args.processed_dir,
        preproc_artifacts_dir=args.preproc_artifacts_dir,
        governance_audit_path=args.governance_audit_path,
        output_root=args.output_dir,
        eval_dir=args.eval_dir,
        calibration_method=args.method,
        local_files_only=args.local_files_only,
        smoke_test=args.smoke_test,
        overwrite_active=args.overwrite_active,
    )
    print(
        f"[BranchA:{report['overall_status']}] mode={report['execution_mode']} | "
        f"report={report['report_json_path']}"
    )
    if report["overall_status"] in {"failed", "incomplete_blocked"}:
        for blocker in report["blockers"]:
            print(f"[BLOCKER] {blocker}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
