#!/usr/bin/env python3
"""
train_poison_by_fraction.py

Robust, end-to-end script to:
- load iris.csv (assumed 150 rows)
- split train/test (80/20)
- poison N% of TOTAL rows (rounded)
- poison only the TRAIN set by replacing numeric features with random numbers
- train a RandomForestClassifier
- evaluate on CLEAN test set
- log params, metrics, artifacts, and model to a remote MLflow server

Usage examples:
# using fraction as decimal
python train_poison_by_fraction.py --data-path ./iris.csv --poison-fraction 0.05 \
    --mlflow-uri http://136.119.197.157:8100 --experiment-name iris_poison_experiment

# using fraction as percent (5 means 5%)
python train_poison_by_fraction.py --data-path ./iris.csv --poison-fraction 5 \
    --mlflow-uri http://136.119.197.157:8100 --experiment-name iris_poison_experiment
"""

import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

# ---------------------------
# Helpers
# ---------------------------

def load_csv(path):
    return pd.read_csv(path)

def split_train_test(df, label_col="species", test_size=0.2, random_state=42):
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[label_col])
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

def poison_train_df(train_df, poison_count, random_state=42):
    """Poison exactly poison_count rows in train_df (replace numeric features)."""
    np.random.seed(random_state)
    df = train_df.copy().reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric columns found to poison.")
    n_rows = len(df)
    poison_count = min(poison_count, n_rows)
    poison_indices = np.random.choice(df.index, size=poison_count, replace=False)
    for col in numeric_cols:
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        low = col_min - 1.0
        high = col_max + 1.0
        df.loc[poison_indices, col] = np.random.uniform(low=low, high=high, size=poison_count)
    return df, list(map(int, poison_indices))

def plot_confusion(y_true, y_pred, labels, outpath):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, interpolation='nearest', aspect='auto')
    ax.set_title("Confusion matrix")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)

# ---------------------------
# Main
# ---------------------------

def ensure_active_experiment(client: MlflowClient, experiment_name: str):
    """
    Ensure an active experiment exists on the remote MLflow server.
    - If missing -> create
    - If exists and deleted -> try to restore; if restore fails create new with timestamp suffix.
    Returns: experiment_id (string)
    """
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(experiment_name)
        print(f"[INFO] Experiment '{experiment_name}' not found. Created new experiment id={exp_id}")
        return exp_id

    exp_id = exp.experiment_id
    lifecycle = getattr(exp, "lifecycle_stage", None)
    print(f"[INFO] Found experiment '{experiment_name}' id={exp_id}, lifecycle_stage={lifecycle}")
    if lifecycle == "active":
        return exp_id

    # lifecycle is deleted or unknown: attempt restore
    try:
        client.restore_experiment(exp_id)
        print(f"[INFO] Restored deleted experiment id={exp_id} back to active.")
        return exp_id
    except Exception as e:
        # fallback: create new experiment with timestamp suffix
        ts = time.strftime("%Y%m%d-%H%M%S")
        new_name = f"{experiment_name}_recreated_{ts}"
        new_id = client.create_experiment(new_name)
        print(f"[WARN] Could not restore experiment '{experiment_name}': {e}")
        print(f"[INFO] Created new experiment '{new_name}' id={new_id} instead.")
        return new_id

def main(args):
    # Accept either decimal 0.05 or percent 5
    pf = args.poison_fraction
    if pf > 1.0:
        poison_fraction = pf / 100.0
    else:
        poison_fraction = pf

    # 1) Set tracking URI first (CRITICAL)
    mlflow.set_tracking_uri(args.mlflow_uri)
    print(f"[INFO] MLflow tracking URI set to: {args.mlflow_uri}")

    # 2) Create MlflowClient pointed to the same server
    client = MlflowClient(tracking_uri=args.mlflow_uri)

    # 3) Ensure experiment exists and is active; get experiment_id
    exp_id = ensure_active_experiment(client, args.experiment_name)
    print(f"[INFO] Using experiment id={exp_id}")

    # 4) Load data
    df = load_csv(args.data_path)
    n_total = len(df)
    print(f"[INFO] Loaded data '{args.data_path}' rows={n_total} cols={df.shape[1]}")

    # 5) Compute poison_count based on TOTAL rows (rounded)
    poison_count = int(round(poison_fraction * n_total))
    print(f"[INFO] Poison fraction (total rows): {poison_fraction:.4f} => poison_count = {poison_count}")

    # 6) Split train/test (test kept clean)
    train_df, test_df = split_train_test(df, label_col=args.label_col, test_size=args.test_size, random_state=args.random_seed)
    print(f"[INFO] Train rows={len(train_df)} Test rows={len(test_df)} (test is clean)")

    # 7) Poison the training set only
    poisoned_train_df, poisoned_indices = poison_train_df(train_df, poison_count, random_state=args.random_seed)
    print(f"[INFO] Poisoned {len(poisoned_indices)} rows in training set; sample indices: {poisoned_indices[:10]}")

    # 8) Prepare features & labels
    X_train = poisoned_train_df.drop(columns=[args.label_col])
    y_train_raw = poisoned_train_df[args.label_col].astype(str)
    X_test = test_df.drop(columns=[args.label_col])
    y_test_raw = test_df[args.label_col].astype(str)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)
    class_names = le.classes_.tolist()

    # 9) Train pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=args.random_seed))
    ])
    pipeline.fit(X_train, y_train)

    # 10) Evaluate on clean test set
    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report_text = classification_report(y_test, y_pred, target_names=class_names)
    print(f"[RESULT] Accuracy on CLEAN test: {acc:.4f}")
    print(report_text)

    # 11) Save artifacts and log to MLflow under experiment_id
    run_name = f"poison_{int(round(poison_fraction*100))}pct"
    with tempfile.TemporaryDirectory() as td:
        poisoned_csv = os.path.join(td, f"poisoned_train_{int(round(poison_fraction*100))}pct.csv")
        poisoned_train_df.to_csv(poisoned_csv, index=False)

        report_path = os.path.join(td, "report.txt")
        with open(report_path, "w") as fh:
            fh.write("Iris poisoning experiment\n")
            fh.write(f"Total rows: {n_total}\n")
            fh.write(f"Poison fraction (total): {poison_fraction}\n")
            fh.write(f"Poison count (rounded): {poison_count}\n")
            fh.write(f"Train rows: {len(train_df)}\n")
            fh.write(f"Poisoned training indices (relative to train split): {poisoned_indices}\n\n")
            fh.write("Evaluation on CLEAN test set:\n")
            fh.write(f"Accuracy: {acc:.4f}\n\n")
            fh.write(report_text)

        cm_path = os.path.join(td, "confusion.png")
        plot_confusion(y_test, y_pred, class_names, cm_path)

        # Start run explicitly under remote experiment_id; include poison fraction in run name
        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            mlflow.log_param("poison_fraction_total", poison_fraction)
            mlflow.log_param("poison_count_total", poison_count)
            mlflow.log_param("train_rows", len(train_df))
            mlflow.log_param("test_rows", len(test_df))
            mlflow.log_param("model_type", "RandomForest")
            mlflow.log_metric("accuracy", acc)

            # per-class metrics
            rdict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
            for cls in class_names:
                if cls in rdict:
                    mlflow.log_metric(f"{cls}_precision", float(rdict[cls]["precision"]))
                    mlflow.log_metric(f"{cls}_recall", float(rdict[cls]["recall"]))
                    mlflow.log_metric(f"{cls}_f1", float(rdict[cls]["f1-score"]))

            # artifacts
            mlflow.log_artifact(poisoned_csv, artifact_path="poisoned_datasets")
            mlflow.log_artifact(report_path, artifact_path="reports")
            mlflow.log_artifact(cm_path, artifact_path="confusion_matrices")

            # log the model (use a simple artifact path with no forbidden chars)
            mlflow.sklearn.log_model(pipeline, artifact_path="random_forest")

            run_id = run.info.run_id
            print(f"[INFO] Logged run '{run_name}' (id={run_id}) to experiment id {exp_id}")
            print(f"🏃 View run at: {args.mlflow_uri}/#/experiments/{exp_id}/runs/{run_id}")

    print("[DONE] Experiment finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="./iris.csv", help="Path to iris CSV")
    parser.add_argument("--label-col", type=str, default="species", help="Label column")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set fraction")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed")
    parser.add_argument("--experiment-name", type=str, default="iris_poison_experiment", help="MLflow experiment name")
    parser.add_argument("--mlflow-uri", type=str, default="http://136.119.197.157:8100", help="MLflow tracking server URI")
    parser.add_argument("--poison-fraction", type=float, default=0.05,
                        help="Fraction of TOTAL rows to poison. Accepts decimal (0.05) or percent (5).")
    args = parser.parse_args()

    main(args)
