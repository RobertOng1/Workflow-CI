"""Parameterized Hotel Reservations cancellation model trainer for MLflow Projects CI.

Defaults mirror the best tuned hyperparameters found in Kriteria 2:
  n_estimators=200, max_depth=None, min_samples_split=5, class_weight="balanced".

Behavior:
- Works seamlessly under `mlflow run` (respecting pre-created MLFLOW_RUN_ID) and
  standalone (`python modelling.py`).
- Defaults to local MLflow file tracking (`./mlruns`) unless MLFLOW_TRACKING_URI
  is explicitly configured — no hardcoded localhost or remote credentials.
- Logs the MLflow scikit-learn model (with signature and input_example), parameters,
  metrics, tags, and evaluation artifacts, plus `run_metadata.json` for deterministic
  CI run_id extraction.
"""

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils import estimator_html_repr

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = "hotelreservations_preprocessing"
DEFAULT_EXPERIMENT_NAME = "Hotel Reservations Cancellation CI"
RUN_NAME = "ci_random_forest"
TARGET_COL = "booking_status"
CLASS_LABELS = ["Not_Canceled", "Canceled"]
RANDOM_STATE = 42


def parse_optional_int(value: str) -> Optional[int]:
    """Parse an MLflow string parameter into None or a positive integer."""
    normalized = value.strip().lower()
    if normalized in {"none", "null", ""}:
        return None
    parsed = int(normalized)
    if parsed <= 0:
        raise ValueError(f"Expected positive integer or 'None', got {value!r}.")
    return parsed


def parse_class_weight(value: str) -> Optional[str]:
    """Parse class_weight string parameter into None or valid sklearn string."""
    normalized = value.strip()
    if normalized.lower() in {"none", "null", ""}:
        return None
    if normalized not in {"balanced", "balanced_subsample"}:
        raise ValueError(
            f"Unsupported class_weight {value!r}. Expected 'None', 'balanced', or 'balanced_subsample'."
        )
    return normalized


def resolve_data_dir(raw_path: str) -> Path:
    """Resolve data directory relative to MLProject/ when given as a relative path."""
    path = Path(raw_path)
    return path if path.is_absolute() else BASE_DIR / path


def load_datasets(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]
    return X_train, X_test, y_train, y_test


def compute_split_metrics(
    model: RandomForestClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    prefix: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute metrics aligned with MLflow 2.19.0 sklearn conventions."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    metrics = {
        f"{prefix}score": float(model.score(X, y)),
        f"{prefix}accuracy_score": float(accuracy_score(y, y_pred, normalize=True)),
        f"{prefix}precision_score": float(
            precision_score(y, y_pred, average="weighted")
        ),
        f"{prefix}recall_score": float(recall_score(y, y_pred, average="weighted")),
        f"{prefix}f1_score": float(f1_score(y, y_pred, average="weighted")),
        f"{prefix}log_loss": float(log_loss(y, y_proba)),
        f"{prefix}roc_auc": float(
            roc_auc_score(y, y_proba[:, 1], average="weighted", multi_class="ovo")
        ),
    }
    return metrics, y_pred, y_proba


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=CLASS_LABELS,
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roc_curve(
    y_train: pd.Series,
    y_train_proba: np.ndarray,
    y_test: pd.Series,
    y_test_proba: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(
        y_train, y_train_proba[:, 1], name="Train", ax=ax
    )
    RocCurveDisplay.from_predictions(
        y_test, y_test_proba[:, 1], name="Test", ax=ax
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance")
    ax.set_title("ROC Curve — RandomForestClassifier (CI)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_precision_recall_curve(
    y_train: pd.Series,
    y_train_proba: np.ndarray,
    y_test: pd.Series,
    y_test_proba: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(
        y_train, y_train_proba[:, 1], name="Train", ax=ax
    )
    PrecisionRecallDisplay.from_predictions(
        y_test, y_test_proba[:, 1], name="Test", ax=ax
    )
    ax.set_title("Precision-Recall Curve — Canceled (Class 1)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance(
    model: RandomForestClassifier,
    feature_names: list[str],
    output_path: Path,
    top_n: int = 15,
) -> None:
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    top_features.plot(kind="barh", color="#2c7fb8", ax=ax)
    ax.set_title(f"Top {top_n} Feature Importances (Gini)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Hotel Reservations cancellation model via MLflow Project."
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=str, default="None")
    parser.add_argument("--min-samples-split", type=int, default=5)
    parser.add_argument("--class-weight", type=str, default="balanced")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_depth = parse_optional_int(args.max_depth)
    class_weight = parse_class_weight(args.class_weight)
    data_dir = resolve_data_dir(args.data_dir)

    if args.n_estimators <= 0:
        raise ValueError(f"n_estimators must be positive, got {args.n_estimators}.")
    if args.min_samples_split < 2:
        raise ValueError(
            f"min_samples_split must be >= 2, got {args.min_samples_split}."
        )

    X_train, X_test, y_train, y_test = load_datasets(data_dir)

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=max_depth,
        min_samples_split=args.min_samples_split,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    train_metrics, y_train_pred, y_train_proba = compute_split_metrics(
        model, X_train, y_train, prefix="training_"
    )
    test_metrics, y_test_pred, y_test_proba = compute_split_metrics(
        model, X_test, y_test, prefix="test_"
    )
    test_metrics.update(
        {
            "test_precision_canceled": float(
                precision_score(y_test, y_test_pred, pos_label=1, average="binary")
            ),
            "test_recall_canceled": float(
                recall_score(y_test, y_test_pred, pos_label=1, average="binary")
            ),
            "test_f1_canceled": float(
                f1_score(y_test, y_test_pred, pos_label=1, average="binary")
            ),
            "test_average_precision": float(
                average_precision_score(y_test, y_test_proba[:, 1])
            ),
            "test_matthews_corrcoef": float(matthews_corrcoef(y_test, y_test_pred)),
            "accuracy_gap_train_test": float(
                train_metrics["training_accuracy_score"]
                - test_metrics["test_accuracy_score"]
            ),
        }
    )
    all_metrics = {**train_metrics, **test_metrics}

    signature = infer_signature(X_train, y_train_pred)
    input_example = X_train.iloc[:5]

    active_run_id = os.environ.get("MLFLOW_RUN_ID")
    if active_run_id:
        run_ctx = mlflow.start_run(run_id=active_run_id)
    else:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        experiment_name = os.environ.get(
            "MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME
        )
        mlflow.set_experiment(experiment_name)
        run_ctx = mlflow.start_run(run_name=RUN_NAME)

    git_sha = os.environ.get("GITHUB_SHA", "")

    with run_ctx as run:
        tags = {
            "model_family": "RandomForestClassifier",
            "dataset": "hotel_reservations",
            "target_column": TARGET_COL,
            "pipeline_stage": "ci",
            "logging_mode": "manual",
            "train_rows": str(len(X_train)),
            "test_rows": str(len(X_test)),
            "n_features": str(X_train.shape[1]),
        }
        if git_sha:
            tags["git_sha"] = git_sha
        mlflow.set_tags(tags)

        params = {k: str(v) for k, v in model.get_params(deep=True).items()}
        mlflow.log_params(params)
        mlflow.log_metrics(all_metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

        run_metadata = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "artifact_uri": run.info.artifact_uri,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha or None,
            "params": {
                "n_estimators": args.n_estimators,
                "max_depth": max_depth,
                "min_samples_split": args.min_samples_split,
                "class_weight": class_weight,
                "random_state": RANDOM_STATE,
            },
            "metrics": all_metrics,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            estimator_html_path = tmp_path / "estimator.html"
            estimator_html_path.write_text(
                estimator_html_repr(model), encoding="utf-8"
            )

            test_cm_path = tmp_path / "test_confusion_matrix.png"
            save_confusion_matrix(
                y_test,
                y_test_pred,
                "Test Confusion Matrix — RandomForestClassifier (CI)",
                test_cm_path,
            )

            roc_path = tmp_path / "roc_curve.png"
            save_roc_curve(y_train, y_train_proba, y_test, y_test_proba, roc_path)

            pr_path = tmp_path / "precision_recall_curve.png"
            save_precision_recall_curve(
                y_train, y_train_proba, y_test, y_test_proba, pr_path
            )

            fi_path = tmp_path / "feature_importance.png"
            save_feature_importance(model, list(X_train.columns), fi_path)

            report_payload = {
                "params": run_metadata["params"],
                "train_report": classification_report(
                    y_train, y_train_pred, target_names=CLASS_LABELS, output_dict=True
                ),
                "test_report": classification_report(
                    y_test, y_test_pred, target_names=CLASS_LABELS, output_dict=True
                ),
            }
            report_path = tmp_path / "classification_report.json"
            report_path.write_text(
                json.dumps(report_payload, indent=2), encoding="utf-8"
            )

            meta_path = tmp_path / "run_metadata.json"
            meta_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

            for artifact_file in [
                estimator_html_path,
                test_cm_path,
                roc_path,
                pr_path,
                fi_path,
                report_path,
                meta_path,
            ]:
                mlflow.log_artifact(str(artifact_file))

        ci_meta_output = os.environ.get("CI_RUN_META_PATH")
        if ci_meta_output:
            out_path = Path(ci_meta_output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    print(f"Tracking URI : {mlflow.get_tracking_uri()}")
    print(f"Experiment ID: {run.info.experiment_id}")
    print(f"Run ID       : {run.info.run_id}")
    print(f"Model URI    : runs:/{run.info.run_id}/model")
    print(
        f"Test Metrics : accuracy={test_metrics['test_accuracy_score']:.4f}, "
        f"f1_weighted={test_metrics['test_f1_score']:.4f}, "
        f"f1_canceled={test_metrics['test_f1_canceled']:.4f}, "
        f"roc_auc={test_metrics['test_roc_auc']:.4f}, "
        f"pr_auc={test_metrics['test_average_precision']:.4f}, "
        f"mcc={test_metrics['test_matthews_corrcoef']:.4f}"
    )


if __name__ == "__main__":
    main()
