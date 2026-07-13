"""
Metrics shared by both the RDD and the DataFrame Naive Bayes pipelines.

Both pipelines end up producing "prediction pairs" (true_label, predicted_label);
we compute the confusion matrix as a distributed aggregation (reduceByKey /
groupBy) rather than collecting every individual prediction to the driver, so
this stays cheap even if the test set is large.
"""

from operator import add


def confusion_counts_from_rdd(pair_rdd):
    """pair_rdd: RDD[(true_label, predicted_label)] -> dict[(true,pred)] = count"""
    return pair_rdd.map(lambda tp: (tp, 1)).reduceByKey(add).collectAsMap()


def confusion_counts_from_df(pred_df):
    """pred_df: DataFrame with columns true_label, predicted_label"""
    rows = pred_df.groupBy("true_label", "predicted_label").count().collect()
    return {(r["true_label"], r["predicted_label"]): r["count"] for r in rows}


def metrics_from_confusion(counts, classes, positive_class=None):
    """Turn a confusion-count dict into accuracy (+ precision/recall/F1 if binary)."""
    total = sum(counts.values())
    correct = sum(c for (t, p), c in counts.items() if t == p)
    accuracy = correct / total if total else 0.0
    result = {"accuracy": accuracy, "error_rate": 1 - accuracy, "confusion": counts, "classes": classes}

    if len(classes) == 2:
        pos = positive_class or classes[0]
        tp = counts.get((pos, pos), 0)
        fn = sum(c for (t, p), c in counts.items() if t == pos and p != pos)
        fp = sum(c for (t, p), c in counts.items() if t != pos and p == pos)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        result.update({"precision": precision, "recall": recall, "f1": f1, "positive_class": pos})

    return result


def confusion_matrix_table(counts, classes):
    """Pretty dict-of-dicts confusion matrix: table[true][predicted] = count."""
    return {t: {p: counts.get((t, p), 0) for p in classes} for t in classes}
