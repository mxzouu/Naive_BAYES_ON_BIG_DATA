"""
Main experiment driver: for every one of the 5 UCI datasets, and for BOTH the
RDD and the DataFrame Naive Bayes implementation, reproduce the paper's
validation protocol (section 3.3.2 / 3.4.3):

  1. split the data 70% train / 30% "unknown" test (holdout)
  2. discretize continuous attributes using boundaries learned on the
     training split only
  3. split the training split into 6 folds and run 6-fold cross validation,
     keeping the fold whose held-out accuracy is highest
  4. report accuracy / precision / recall / F1 / confusion matrix of that
     winning model on the untouched 30% test split

Results are written to results/<dataset>_<backend>.json and a summary table
is printed and saved to results/summary.csv.
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import rdd_pipeline, df_pipeline, naive_bayes_rdd, naive_bayes_df, evaluation
from src.schemas import ALL_DATASETS
from src.spark_utils import get_spark

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

K_FOLDS = 6
TEST_FRACTION = 0.3
SEED = 42


def run_rdd_experiment(sc, spec):
    t_start = time.time()
    raw = rdd_pipeline.load_rdd(sc, spec)
    train_all, test_all = rdd_pipeline.train_test_split(raw, TEST_FRACTION, SEED)
    train_all.persist()

    boundaries = rdd_pipeline.fit_discretizer(train_all, spec)
    train_all = rdd_pipeline.apply_discretizer(train_all, spec, boundaries)
    test_all = rdd_pipeline.apply_discretizer(test_all, spec, boundaries)
    train_all.persist()
    test_all.persist()

    folds = rdd_pipeline.make_folds(train_all, K_FOLDS, SEED)
    folds = [f.persist() for f in folds]

    fold_accuracies = []
    for i in range(K_FOLDS):
        fold_train, fold_test = rdd_pipeline.fold_train_test(folds, i)
        model = naive_bayes_rdd.train(fold_train, spec)
        preds = naive_bayes_rdd.predict(sc, model, fold_test, spec)
        counts = evaluation.confusion_counts_from_rdd(preds)
        acc = evaluation.metrics_from_confusion(counts, model.classes)["accuracy"]
        fold_accuracies.append(acc)

    best_fold = max(range(K_FOLDS), key=lambda i: fold_accuracies[i])
    best_train, _ = rdd_pipeline.fold_train_test(folds, best_fold)
    final_model = naive_bayes_rdd.train(best_train, spec)
    preds = naive_bayes_rdd.predict(sc, final_model, test_all, spec)
    counts = evaluation.confusion_counts_from_rdd(preds)
    metrics = evaluation.metrics_from_confusion(counts, final_model.classes)
    metrics["cv_fold_accuracies"] = fold_accuracies
    metrics["best_fold"] = best_fold
    metrics["wall_time_seconds"] = time.time() - t_start
    return metrics


def run_df_experiment(spark, spec):
    t_start = time.time()
    raw = df_pipeline.load_df(spark, spec)
    train_all, test_all = df_pipeline.train_test_split(raw, TEST_FRACTION, SEED)
    train_all.persist()

    boundaries = df_pipeline.fit_discretizer(train_all, spec)
    train_all = df_pipeline.apply_discretizer(train_all, spec, boundaries)
    test_all = df_pipeline.apply_discretizer(test_all, spec, boundaries)
    train_all.persist()
    test_all.persist()

    folds = df_pipeline.make_folds(train_all, K_FOLDS, SEED)
    folds = [f.persist() for f in folds]

    fold_accuracies = []
    for i in range(K_FOLDS):
        fold_train, fold_test = df_pipeline.fold_train_test(folds, i)
        model = naive_bayes_df.train(fold_train, spec)
        preds = naive_bayes_df.predict(spark, model, fold_test, spec)
        counts = evaluation.confusion_counts_from_df(preds)
        acc = evaluation.metrics_from_confusion(counts, model.classes)["accuracy"]
        fold_accuracies.append(acc)

    best_fold = max(range(K_FOLDS), key=lambda i: fold_accuracies[i])
    best_train, _ = df_pipeline.fold_train_test(folds, best_fold)
    final_model = naive_bayes_df.train(best_train, spec)
    preds = naive_bayes_df.predict(spark, final_model, test_all, spec)
    counts = evaluation.confusion_counts_from_df(preds)
    metrics = evaluation.metrics_from_confusion(counts, final_model.classes)
    metrics["cv_fold_accuracies"] = fold_accuracies
    metrics["best_fold"] = best_fold
    metrics["wall_time_seconds"] = time.time() - t_start
    return metrics


def main():
    summary_rows = []
    for name, spec in ALL_DATASETS.items():
        print(f"\n=== {name} ===")

        spark = get_spark(app_name=f"nb-{name}-rdd")
        rdd_metrics = run_rdd_experiment(spark.sparkContext, spec)
        spark.stop()
        print(f"RDD backend      : accuracy={rdd_metrics['accuracy']:.4f}  "
              f"({rdd_metrics['wall_time_seconds']:.1f}s)")

        # These datasets are small (<50k rows); Spark's 200-partition shuffle default
        # would badly over-partition them, so we tie shuffle partitions to core count.
        spark = get_spark(app_name=f"nb-{name}-df", shuffle_partitions=os.cpu_count() or 8)
        df_metrics = run_df_experiment(spark, spec)
        spark.stop()
        print(f"DataFrame backend: accuracy={df_metrics['accuracy']:.4f}  "
              f"({df_metrics['wall_time_seconds']:.1f}s)")

        for backend, metrics in [("rdd", rdd_metrics), ("df", df_metrics)]:
            out = dict(metrics)
            out["confusion"] = {f"{t}|{p}": c for (t, p), c in metrics["confusion"].items()}
            with open(RESULTS_DIR / f"{name}_{backend}.json", "w") as f:
                json.dump(out, f, indent=2)
            summary_rows.append({
                "dataset": name,
                "backend": backend,
                "accuracy": metrics["accuracy"],
                "precision": metrics.get("precision", ""),
                "recall": metrics.get("recall", ""),
                "f1": metrics.get("f1", ""),
                "wall_time_seconds": metrics["wall_time_seconds"],
            })

    with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved detailed results + results/summary.csv in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
