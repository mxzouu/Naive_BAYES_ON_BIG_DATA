"""
Naive Bayes classifier trained with the Spark DataFrame API.

Same statistical model as naive_bayes_rdd.py (and the same NaiveBayesModel
dataclass, so evaluation.py doesn't care which backend produced it), but the
counting step is expressed with groupBy/agg instead of map/reduceByKey -- the
DataFrame-idiomatic equivalent of the paper's MapReduce job.
"""

import math

from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from .naive_bayes_rdd import NaiveBayesModel


def train(train_df, spec):
    n_total = train_df.count()

    class_counts = {
        r[spec.class_col]: r["count"]
        for r in train_df.groupBy(spec.class_col).count().collect()
    }
    classes = sorted(class_counts.keys())
    class_log_prior = {c: math.log(class_counts[c] / n_total) for c in classes}

    # DataFrame equivalent of the map+reduceByKey counting job: group by
    # (attribute value, class) independently for each attribute, then stack
    # the per-attribute results into one long (attr, value, class, count) table.
    per_attr_counts = []
    for name in spec.feature_cols:
        part = (
            train_df.groupBy(name, spec.class_col)
            .count()
            .select(
                F.lit(name).alias("attr"),
                F.col(name).alias("value"),
                F.col(spec.class_col).alias("cls"),
                F.col("count"),
            )
        )
        per_attr_counts.append(part)

    counts_df = per_attr_counts[0]
    for part in per_attr_counts[1:]:
        counts_df = counts_df.unionByName(part)
    counts_map = {(r["attr"], r["value"], r["cls"]): r["count"] for r in counts_df.collect()}

    # distinct values per attribute, needed for the Laplace smoothing denominator
    per_attr_values = [
        train_df.select(F.lit(name).alias("attr"), F.col(name).alias("value")).distinct()
        for name in spec.feature_cols
    ]
    distinct_all = per_attr_values[0]
    for part in per_attr_values[1:]:
        distinct_all = distinct_all.unionByName(part)
    distinct_counts = {
        r["attr"]: r["count"] for r in distinct_all.groupBy("attr").count().collect()
    }

    feature_log_prob = {}
    for (attr, value, cls), n_i in counts_map.items():
        V = distinct_counts[attr]
        Nj = class_counts[cls]
        feature_log_prob[(attr, value, cls)] = math.log((n_i + 1) / (Nj + V))

    return NaiveBayesModel(
        class_col=spec.class_col,
        feature_cols=spec.feature_cols,
        classes=classes,
        class_counts=class_counts,
        n_total=n_total,
        class_log_prior=class_log_prior,
        feature_log_prob=feature_log_prob,
        distinct_counts=distinct_counts,
    )


def predict(spark, model, test_df, spec):
    """Classify every row of test_df with a broadcast-model UDF, returning a
    DataFrame with (true_label, predicted_label) columns.
    """
    bc_model = spark.sparkContext.broadcast(model)
    feature_cols = spec.feature_cols

    def classify(*values):
        m = bc_model.value
        best_cls, best_score = None, float("-inf")
        for cls in m.classes:
            score = m.class_log_prior[cls]
            for name, value in zip(feature_cols, values):
                key = (name, value, cls)
                prob = m.feature_log_prob.get(key)
                score += prob if prob is not None else m.unseen_log_prob(name, cls)
            if score > best_score:
                best_score, best_cls = score, cls
        return best_cls

    classify_udf = F.udf(classify, StringType())
    pred_df = test_df.withColumn("predicted_label", classify_udf(*[F.col(c) for c in feature_cols]))
    return pred_df.select(
        F.col(spec.class_col).alias("true_label"),
        F.col("predicted_label"),
    )
