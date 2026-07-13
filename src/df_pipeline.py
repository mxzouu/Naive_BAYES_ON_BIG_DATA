"""
DataFrame-based data wrangling: same job as rdd_pipeline.py (load, clean,
discretize, split) but expressed with Spark SQL / DataFrame operations
instead of RDD transformations.
"""

from pyspark.sql import functions as F
from pyspark.sql import types as T

from .rdd_pipeline import make_boundaries


def load_df(spark, spec):
    schema = T.StructType([T.StructField(c, T.StringType(), True) for c in spec.columns])
    df = None
    for f in spec.files:
        part = spark.read.csv(str(f), schema=schema, header=False)
        df = part if df is None else df.unionByName(part)

    for c in spec.columns:
        df = df.withColumn(c, F.trim(F.col(c)))

    if spec.strip_trailing_dot:
        df = df.withColumn(spec.class_col, F.regexp_replace(F.col(spec.class_col), r"\.$", ""))

    # a malformed/blank/header line ends up with nulls or empty strings somewhere
    condition = F.lit(True)
    for c in spec.columns:
        condition = condition & F.col(c).isNotNull() & (F.col(c) != "")
    return df.filter(condition)


def fit_discretizer(train_df, spec):
    """Learn bin boundaries for every continuous attribute from the training data only."""
    boundaries = {}
    for cont in spec.continuous:
        lo, hi = (
            train_df.select(F.col(cont.name).cast("double").alias("v"))
            .agg(F.min("v"), F.max("v"))
            .first()
        )
        boundaries[cont.name] = make_boundaries(lo, hi, cont.n_bins)
    return boundaries


def apply_discretizer(df, spec, boundaries):
    """Same binning rule as rdd_pipeline.bin_label, built as nested WHEN/OTHERWISE."""
    for cont in spec.continuous:
        bounds = boundaries[cont.name]
        v = F.col(cont.name).cast("double")
        expr = F.lit(f"bin{len(bounds)}")  # value above the last boundary
        for i in reversed(range(len(bounds))):
            expr = F.when(v <= F.lit(bounds[i]), F.lit(f"bin{i}")).otherwise(expr)
        df = df.withColumn(cont.name, expr)
    return df


def train_test_split(df, test_fraction=0.3, seed=42):
    return df.randomSplit([1 - test_fraction, test_fraction], seed=seed)


def make_folds(df, k=6, seed=42):
    weights = [1.0 / k] * k
    return df.randomSplit(weights, seed=seed)


def fold_train_test(folds, i):
    test_fold = folds[i]
    train_fold = None
    for j, f in enumerate(folds):
        if j == i:
            continue
        train_fold = f if train_fold is None else train_fold.unionByName(f)
    return train_fold, test_fold
